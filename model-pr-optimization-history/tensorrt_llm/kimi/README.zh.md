# TensorRT-LLM Kimi K2/K2.5/K3/Linear/VL 模型 PR 优化历史

## 2026-12-12 · K3.1 草稿缓存中哪些页面允许缺失

[PR #23679](https://github.com/NVIDIA/TensorRT-LLM/pull/23679) 于 2026-12-09 21:43:40 UTC 合入。
完整阅读了 `89eee566cd1d7f34abb63f795fdfff27f9d91a45` 的 64 行 diff，2 个文件，+29/−6。

[DFlash2 根据种子的位置和有效长度构造草稿历史](https://github.com/NVIDIA/TensorRT-LLM/blob/5ca4b6f8579528218bab3286deb1a70df9c33de8/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dflash2_draft_pages.py#L368-L373)。
读取结果尚未返回时，已发布的位置可能比已提交的缓存落后几个 token。按旧位置计算的某一页，缓存池可能已经释放。

[unified_draft_cache.py](https://github.com/NVIDIA/TensorRT-LLM/blob/5ca4b6f8579528218bab3286deb1a70df9c33de8/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py#L932-L973)（+5/−5）先用
`history_start = max(0, cache.history_length - self.draft_window_size)` 确定下界。
有历史记录时，再与 `position - valid_length` 取较大值。用考虑了 Helix 上下文并行度的逻辑块宽度作整除，从该块起一直检查到临时工作区末尾。

[单元测试](https://github.com/NVIDIA/TensorRT-LLM/blob/89eee566cd1d7f34abb63f795fdfff27f9d91a45/tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py)（+24/−1）补齐了 `history_length` 初始化，并给出一个跨页例子。CP=1，每块 64 个 token。已发布历史从 254 − 128 = 126 开始，位于第 1 块。已提交窗口从 258 − 128 = 130 开始，位于第 2 块。第 0、1 块可以缺失，第 2 块仍必须存在。返回的页表保留原来的列位置。

**本地检查。** 在 CPU 上提取校验方法，传入六页的测试数据。前两页已释放时通过，继续移除第 2 块会触发缺页异常。未覆盖缓存分配、并发回读和分布式页号转换。

## 2026-08-23 源码 head 刷新

已复核 TensorRT-LLM 上游 main：
`NVIDIA/TensorRT-LLM@da38c1d2e0dffd073b7dfb6d69e15ee7b45d84a9`。
针对上一记录 head `1b4ffc0291d75a21ad20118e8f44de6e3831f786`
之后的 7 个提交执行了 `git log --name-only`，并逐文件读完本地完整源码 diff。

结果：PR #16805 修复 Kimi 类 PD 流程使用的 disaggregated speculative
draft-token 与 sequence-length 记账，提升为完整审计卡；PR #16763 作为跨模型
启动显存卡保留。其余 4 个提交只修改 CI、fake、Slurm 清理或 Docker 拷贝，不包装成
模型优化证据；第 7 个提交 PR #16677 是 VisualGen/Wan 的 Attention2D + TP，
同样不属于 Kimi LLM 范围。PR #14848 继续保留为上一轮高信号 Kimi runtime 合并。

## 2026-06-27 PR 补漏复核

本文的逐 PR diff 审计卡基于 TensorRT-LLM 上游
`HEAD@4164b932c6c8a14d1be85d0fd62e44b7d0171980` 生成；根目录 TensorRT-LLM
history index 已跟踪 2026-06-27 runtime refresh
`aaffa2f9fef3025e0f698d978385a73460344e0b`。本文覆盖 Kimi K2 Thinking /
Kimi K2.5 相关 merged PR，并采用 SGLang 风格的模型实现覆盖、时间线和逐 PR
diff 审计卡。

本轮筛选规则：标题/文件命中 `Kimi`、`kimi_k25`、`KimiK25`、`K2.5`、`K2 Thinking`、`NVFP4`、`multimodal`、`tool_parser`、`reasoning_parser`、`guided decoding`、`spec dec`、`rejection sampling`、`NIXL` 的 merged PR；过滤纯格式化和不影响 Kimi runtime/serve/eval lane 的基础设施 PR。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `cpp/tensorrt_llm/kernels/kimiK3AttnRes/CMakeLists.txt` | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225), [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182) |
| `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225), [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182), [#19829](https://github.com/NVIDIA/TensorRT-LLM/pull/19829) |
| `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h` | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225), [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182), [#21011](https://github.com/NVIDIA/TensorRT-LLM/pull/21011) |
| `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` | [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182), [#19829](https://github.com/NVIDIA/TensorRT-LLM/pull/19829), [#21011](https://github.com/NVIDIA/TensorRT-LLM/pull/21011), [#21399](https://github.com/NVIDIA/TensorRT-LLM/pull/21399) |
| `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` | [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182), [#21011](https://github.com/NVIDIA/TensorRT-LLM/pull/21011), [#21399](https://github.com/NVIDIA/TensorRT-LLM/pull/21399) |
| `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md` | [#9711](https://github.com/NVIDIA/TensorRT-LLM/pull/9711), [#11645](https://github.com/NVIDIA/TensorRT-LLM/pull/11645) |
| `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050), [#17327](https://github.com/NVIDIA/TensorRT-LLM/pull/17327), [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#17845](https://github.com/NVIDIA/TensorRT-LLM/pull/17845), [#18164](https://github.com/NVIDIA/TensorRT-LLM/pull/18164), [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179), [#19191](https://github.com/NVIDIA/TensorRT-LLM/pull/19191), [#20888](https://github.com/NVIDIA/TensorRT-LLM/pull/20888), [#21391](https://github.com/NVIDIA/TensorRT-LLM/pull/21391), [#21489](https://github.com/NVIDIA/TensorRT-LLM/pull/21489), [#21959](https://github.com/NVIDIA/TensorRT-LLM/pull/21959), [#23781](https://github.com/NVIDIA/TensorRT-LLM/pull/23781) |
| `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23237](https://github.com/NVIDIA/TensorRT-LLM/pull/23237), [#23751](https://github.com/NVIDIA/TensorRT-LLM/pull/23751), [#23781](https://github.com/NVIDIA/TensorRT-LLM/pull/23781), [#24181](https://github.com/NVIDIA/TensorRT-LLM/pull/24181) |
| `examples/configs/curated/kimi-k2-thinking.yaml` | [#11645](https://github.com/NVIDIA/TensorRT-LLM/pull/11645) |
| `examples/configs/curated/kimi-k3.1-pro-dep16-dflash2.yaml` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `examples/kimi_k3/README.md` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050), [#17327](https://github.com/NVIDIA/TensorRT-LLM/pull/17327), [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334), [#17455](https://github.com/NVIDIA/TensorRT-LLM/pull/17455), [#17456](https://github.com/NVIDIA/TensorRT-LLM/pull/17456), [#17939](https://github.com/NVIDIA/TensorRT-LLM/pull/17939), [#18164](https://github.com/NVIDIA/TensorRT-LLM/pull/18164), [#19784](https://github.com/NVIDIA/TensorRT-LLM/pull/19784), [#22400](https://github.com/NVIDIA/TensorRT-LLM/pull/22400) |
| `examples/kimi_k3/disagg/README.md` | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334), [#17479](https://github.com/NVIDIA/TensorRT-LLM/pull/17479), [#17483](https://github.com/NVIDIA/TensorRT-LLM/pull/17483), [#17939](https://github.com/NVIDIA/TensorRT-LLM/pull/17939) |
| `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334), [#17479](https://github.com/NVIDIA/TensorRT-LLM/pull/17479) |
| `examples/kimi_k3/disagg/ctx_config.yaml` | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334), [#17483](https://github.com/NVIDIA/TensorRT-LLM/pull/17483) |
| `examples/kimi_k3/disagg/disagg_proxy_config.yaml` | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334) |
| `examples/kimi_k3/disagg/gen_config.yaml` | [#17939](https://github.com/NVIDIA/TensorRT-LLM/pull/17939) |
| `examples/kimi_k3/disagg/gen_config_no_sa.yaml` | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334) |
| `examples/kimi_k3/dspark_confidence_tep8.yaml` | [#22400](https://github.com/NVIDIA/TensorRT-LLM/pull/22400) |
| `examples/kimi_k3/eval_extra_llm_options.yaml` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#17624](https://github.com/NVIDIA/TensorRT-LLM/pull/17624) |
| `examples/kimi_k3/eval_extra_llm_options_dflash.yaml` | [#17846](https://github.com/NVIDIA/TensorRT-LLM/pull/17846) |
| `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml` | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865), [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179) |
| `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_gpqa.yaml` | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865) |
| `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe.yaml` | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865) |
| `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml` | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865) |
| `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep8.yaml` | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865) |
| `examples/kimi_k3/eval_extra_llm_options_reuse.yaml` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) |
| `examples/kimi_k3/eval_extra_llm_options_sa.yaml` | [#17455](https://github.com/NVIDIA/TensorRT-LLM/pull/17455) |
| `examples/kimi_k3/make_synthetic_dflash_drafter.py` | [#17846](https://github.com/NVIDIA/TensorRT-LLM/pull/17846) |
| `examples/kimi_k3/measure_dspark_acceptance.py` | [#17846](https://github.com/NVIDIA/TensorRT-LLM/pull/17846) |
| `examples/kimi_k3/perf_sweep/acc_sweep.sbatch` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050), [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179) |
| `examples/kimi_k3/perf_sweep/perf_sweep.sbatch` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179) |
| `examples/kimi_k3/perf_sweep/submit_acc_sweep.sh` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) |
| `examples/kimi_k3/perf_sweep/submit_perf_sweep.sh` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) |
| `examples/kimi_k3/quick_start_kimi_k3.py` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) |
| `examples/kimi_k3/quick_start_kimi_k3.sbatch` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333), [#20576](https://github.com/NVIDIA/TensorRT-LLM/pull/20576) |
| `examples/kimi_k3/run_dspark_acceptance.sbatch` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050), [#17846](https://github.com/NVIDIA/TensorRT-LLM/pull/17846) |
| `examples/kimi_k3/run_eval_kimi_k3.sbatch` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050), [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865), [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179), [#20576](https://github.com/NVIDIA/TensorRT-LLM/pull/20576), [#21959](https://github.com/NVIDIA/TensorRT-LLM/pull/21959) |
| `examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch` | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) |
| `examples/models/core/kimi_k2/README.md` | 未匹配到收录的 PR |
| `examples/models/core/kimi_k2/kimi_k2_tool_calling_example.py` | 未匹配到收录的 PR |
| `examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml` | [#11645](https://github.com/NVIDIA/TensorRT-LLM/pull/11645) |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/__init__.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/fused_prefill_conv.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_chunked_bt16.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_chunked_bt16_small_bh.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py` | [#20941](https://github.com/NVIDIA/TensorRT-LLM/pull/20941) |
| `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py` | [#20941](https://github.com/NVIDIA/TensorRT-LLM/pull/20941) |
| `tensorrt_llm/_torch/configs/kimi_k3.py` | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050) |
| `tensorrt_llm/_torch/configs/kimi_k31.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23623](https://github.com/NVIDIA/TensorRT-LLM/pull/23623) |
| `tensorrt_llm/_torch/configs/kimi_linear.py` | [#17269](https://github.com/NVIDIA/TensorRT-LLM/pull/17269) |
| `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225), [#19885](https://github.com/NVIDIA/TensorRT-LLM/pull/19885), [#19988](https://github.com/NVIDIA/TensorRT-LLM/pull/19988), [#20888](https://github.com/NVIDIA/TensorRT-LLM/pull/20888), [#20941](https://github.com/NVIDIA/TensorRT-LLM/pull/20941) |
| `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_commit.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225), [#18294](https://github.com/NVIDIA/TensorRT-LLM/pull/18294), [#19040](https://github.com/NVIDIA/TensorRT-LLM/pull/19040), [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182), [#19960](https://github.com/NVIDIA/TensorRT-LLM/pull/19960), [#19988](https://github.com/NVIDIA/TensorRT-LLM/pull/19988), [#20941](https://github.com/NVIDIA/TensorRT-LLM/pull/20941) |
| `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_replay.py` | 未匹配到收录的 PR |
| `tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py` | [#21399](https://github.com/NVIDIA/TensorRT-LLM/pull/21399) |
| `tensorrt_llm/_torch/kimi_k3_cache_policy.py` | [#20888](https://github.com/NVIDIA/TensorRT-LLM/pull/20888) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/__init__.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/config.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23084](https://github.com/NVIDIA/TensorRT-LLM/pull/23084), [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/__init__.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/activation/__init__.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/activation/sigmoid_gate_mul.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/activation/situ_and_mul.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/activation/situ_and_mul_mxfp8.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/__init__.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/_tvm_ffi_build.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/decode_copy_prologue.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/decode_offsets.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dep_mla_ctx_q_fp8.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_fp4_decode_prologue.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_fp8_decode_prologue.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_index_key_norm.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_key_shard.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_key_shard_prune.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_topk_order_remap.py` | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660), [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_topk_sorted_remap.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/early_fp8_score_on_key_shard.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp4_paged_mqa_logits.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp8_indexer_slot_mapping.py` | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) |
| ... | 1822 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 143
- 原文档显式引用补充 PR 数: 13
- 当前文档总 PR 数: 156
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-12-05 | [#9711](https://github.com/NVIDIA/TensorRT-LLM/pull/9711) | merged | Deployment Guide for Kimi K2 Thinking on TensorRT LLM - Blackwell | deployment guide |
| 2025-12-12 | [#9830](https://github.com/NVIDIA/TensorRT-LLM/pull/9830) | merged | Support tool parser for Kimi K2 | OpenAI server/tool parser |
| 2026-02-24 | [#11645](https://github.com/NVIDIA/TensorRT-LLM/pull/11645) | merged | [None][chore] Moving kimi-k2-thinking deployment guide configs to config files. | `examples/configs/curated/kimi-k2-thinking.yaml`, `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md`, `examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml` |
| 2026-03-04 | [#11777](https://github.com/NVIDIA/TensorRT-LLM/pull/11777) | merged | Add Kimi-K2.5 text model support (NVFP4) | `modeling_deepseekv3.py`, accuracy tests |
| 2026-03-05 | [#11780](https://github.com/NVIDIA/TensorRT-LLM/pull/11780) | merged | AutoDeploy onboarding agent + Kimi K2.5 AD modeling code | AutoDeploy Kimi model/config/tests |
| 2026-05-11 | [#13801](https://github.com/NVIDIA/TensorRT-LLM/pull/13801) | merged | Add reasoning parser for kimi-k2.5 and enable auto flow | command/reasoning parser |
| 2026-05-14 | [#12788](https://github.com/NVIDIA/TensorRT-LLM/pull/12788) | merged | Add Kimi K2.5 multimodal vision support | `modeling_kimi_k25.py`, multimodal eval/tests |
| 2026-05-22 | [#14379](https://github.com/NVIDIA/TensorRT-LLM/pull/14379) | merged | Fix Kimi_k25 with spec dec | `modeling_kimi_k25.py` |
| 2026-05-25 | [#14392](https://github.com/NVIDIA/TensorRT-LLM/pull/14392) | merged | [https://nvbugs/6182617][fix] Restore K2.5 multimodal dep8 accuracy test on transformers 5.5.x | `tensorrt_llm/_torch/models/modeling_kimi_k25.py` |
| 2026-06-09 | [#14741](https://github.com/NVIDIA/TensorRT-LLM/pull/14741) | merged | [https://nvbugs/6227203][fix] Remove redundant TikTokenTokenizer shim from KimiK25InputProcessor | `tensorrt_llm/_torch/models/modeling_kimi_k25.py` |
| 2026-06-11 | [#14960](https://github.com/NVIDIA/TensorRT-LLM/pull/14960) | merged | [None][test] Update K2.5 andGLM-5 into CI Perf Test | `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` |
| 2026-06-17 | [#15233](https://github.com/NVIDIA/TensorRT-LLM/pull/15233) | merged | Fix embedding vocab mask for rejection sampling in Kimi-K2.5 | `embedding.py` |
| 2026-06-23 | [#15443](https://github.com/NVIDIA/TensorRT-LLM/pull/15443) | merged | Un-waive K2.5 Thinking FP4 disagg-NIXL tests | waives and perf-sanity YAML |
| 2026-06-25 | [#15180](https://github.com/NVIDIA/TensorRT-LLM/pull/15180) | merged | Add necessary methods for guided decoding in Kimi K2.5 | `modeling_kimi_k25.py` |
| 2026-07-15 | [#14848](https://github.com/NVIDIA/TensorRT-LLM/pull/14848) | merged | [TRTLLM-12373][feat] RMSNorm nvfp4 quant fusion for DS V3.2 / Kimi-K2.5 | `tensorrt_llm/_torch/models/modeling_deepseekv3.py`, `tensorrt_llm/_torch/models/modeling_nemotron_h.py`, `tests/unittest/_torch/modules/test_fused_rmsnorm_fp4_quantize.py` |
| 2026-07-16 | [#15966](https://github.com/NVIDIA/TensorRT-LLM/pull/15966) | merged | [TRTLLM-13639][perf] Migrate Kimi perf-sanity tests to Transceiver v2 | `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` |
| 2026-07-21 | [#16482](https://github.com/NVIDIA/TensorRT-LLM/pull/16482) | merged | [TRTLLM-13639][test] Migrate Kimi dis-agg tests to Transceiver v2 and trim tests | `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` |
| 2026-07-27 | [#16763](https://github.com/NVIDIA/TensorRT-LLM/pull/16763) | merged | [https://nvbugs/6198785][fix] Unify phase-1 CUDA graph cleanup | `tensorrt_llm/_torch/pyexecutor/py_executor_creator.py`, `tests/integration/test_lists/waives.txt` |
| 2026-07-27 | [#16805](https://github.com/NVIDIA/TensorRT-LLM/pull/16805) | merged | [None][fix] Fix disaggregated draft token accounting | `tests/unittest/bindings/test_bindings_ut.py`, `tests/unittest/_torch/executor/test_request_utils.py`, `cpp/include/tensorrt_llm/batch_manager/llmRequest.h` |
| 2026-08-05 | [#17225](https://github.com/NVIDIA/TensorRT-LLM/pull/17225) | merged | [None][feat] Add Kimi K3 KDA prefill/MTP decode CuTe DSL kernels and fused attention-residual kernel | `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k123.py`, `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k1234.py`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` |
| 2026-08-06 | [#17269](https://github.com/NVIDIA/TensorRT-LLM/pull/17269) | merged | [TRTLLM-14813][feat] Add Kimi K3 (KimiLinear) model | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/configs/kimi_linear.py`, `tensorrt_llm/_torch/configs/__init__.py` |
| 2026-08-07 | [#17125](https://github.com/NVIDIA/TensorRT-LLM/pull/17125) | merged | [None][feat] Default Kimi K2.5 to KV cache manager V2 | `tensorrt_llm/_torch/models/modeling_kimi_k25.py` |
| 2026-08-07 | [#17332](https://github.com/NVIDIA/TensorRT-LLM/pull/17332) | merged | [TRTLLM-14813][test] Port Kimi K3 unit tests and wire GB300 L0 stages | `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` |
| 2026-08-08 | [#17327](https://github.com/NVIDIA/TensorRT-LLM/pull/17327) | merged | [TRTLLM-14814][feat] Kimi K3 serving parsers, chat template, and speculative decoding (suffix automaton + DFlash scaffold) | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` |
| 2026-08-08 | [#17333](https://github.com/NVIDIA/TensorRT-LLM/pull/17333) | merged | [TRTLLM-14813][doc] Add Kimi K3 examples and deployment guide | `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/perf_sweep/perf_sweep.sbatch`, `examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch` |
| 2026-08-08 | [#17334](https://github.com/NVIDIA/TensorRT-LLM/pull/17334) | merged | [TRTLLM-14815][feat] Enable disaggregated serving for Kimi K3 | `tests/integration/defs/kimi_k3_disagg_parity.py`, `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` |
| 2026-08-10 | [#17413](https://github.com/NVIDIA/TensorRT-LLM/pull/17413) | merged | [TRTLLM-15177][chore] Kimi K3 post-merge cleanup: config/import/test hygiene + L0 wiring | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-10 | [#17421](https://github.com/NVIDIA/TensorRT-LLM/pull/17421) | merged | [None][fix] Kimi K3: eager CUDA-graph buffer allocation and prebuilt fused-verify constants | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-10 | [#17445](https://github.com/NVIDIA/TensorRT-LLM/pull/17445) | merged | [None][fix] Kimi K3 MLA: pass attn_output to MLA.forward_impl | `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-08-10 | [#17446](https://github.com/NVIDIA/TensorRT-LLM/pull/17446) | merged | [TRTLLM-15215][fix] Kimi K3: make the FP8 weight-read master switch opt-in | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-10 | [#17456](https://github.com/NVIDIA/TensorRT-LLM/pull/17456) | merged | [None][doc] Note runtime-dependency requirement for the kimi_k3 Slurm container image | `examples/kimi_k3/README.md` |
| 2026-08-11 | [#17455](https://github.com/NVIDIA/TensorRT-LLM/pull/17455) | merged | [TRTLLM-14814][chore] Add SA speculative-decoding eval config for Kimi K3 | `examples/kimi_k3/eval_extra_llm_options_sa.yaml`, `examples/kimi_k3/README.md` |
| 2026-08-11 | [#17479](https://github.com/NVIDIA/TensorRT-LLM/pull/17479) | merged | [TRTLLM-15264][doc] Kimi K3 disagg: stop recommending a UCX_TLS pin by default | `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` |
| 2026-08-13 | [#17050](https://github.com/NVIDIA/TensorRT-LLM/pull/17050) | merged | [TRTLLM-14704][feat] Support multi-modal part of K3 | `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tensorrt_llm/_torch/configs/kimi_k3.py`, `tensorrt_llm/_torch/models/modeling_kimi_k25.py` |
| 2026-08-14 | [#17311](https://github.com/NVIDIA/TensorRT-LLM/pull/17311) | merged | [None][perf] Fuse Kimi K3 KDA projections | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-15 | [#17624](https://github.com/NVIDIA/TensorRT-LLM/pull/17624) | merged | [TRTLLM-15284][feat] add Kimi K3 SiTU MegaMoE support | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `examples/kimi_k3/eval_extra_llm_options.yaml` |
| 2026-08-17 | [#17480](https://github.com/NVIDIA/TensorRT-LLM/pull/17480) | merged | [TRTLLM-15264][fix] Reject non-Python transceiver routes for Kimi K3 disaggregated serving | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-18 | [#17053](https://github.com/NVIDIA/TensorRT-LLM/pull/17053) | merged | [None][perf] Preallocate Kimi attention residual snapshots | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-18 | [#17312](https://github.com/NVIDIA/TensorRT-LLM/pull/17312) | merged | [None][refactor] Refactor Kimi K3 MLP | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-18 | [#17802](https://github.com/NVIDIA/TensorRT-LLM/pull/17802) | merged | [None][test] Add kimi k3 cases for multi-node disagg | `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` |
| 2026-08-18 | [#17861](https://github.com/NVIDIA/TensorRT-LLM/pull/17861) | merged | [None][test] Add back kimi k25 and deepseek v32 cases from qa side | `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` |
| 2026-08-19 | [#17684](https://github.com/NVIDIA/TensorRT-LLM/pull/17684) | merged | [None][feat] Remove padding in Kimi K3 MLA module | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-08-19 | [#17939](https://github.com/NVIDIA/TensorRT-LLM/pull/17939) | merged | [TRTLLM-15465][feat] Support SA speculative decoding under disaggregated serving for Kimi K3 | `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/gen_config.yaml`, `examples/kimi_k3/README.md` |
| 2026-08-20 | [#17804](https://github.com/NVIDIA/TensorRT-LLM/pull/17804) | merged | [None][feat] Add Kimi K3 to layer-wise benchmarks | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-21 | [#17846](https://github.com/NVIDIA/TensorRT-LLM/pull/17846) | merged | [TRTLLM-14818][test] Port Kimi K3 DFlash/DSpark eval helpers and KDA FP8 prefill test to main | `examples/kimi_k3/make_synthetic_dflash_drafter.py`, `examples/kimi_k3/measure_dspark_acceptance.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` |
| 2026-08-21 | [#17865](https://github.com/NVIDIA/TensorRT-LLM/pull/17865) | merged | [None][feat] bring up Kimi K3 NVFP4 with CUTLASS and cuteDSL MegaMoE SiTU | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml` |
| 2026-08-22 | [#17483](https://github.com/NVIDIA/TensorRT-LLM/pull/17483) | merged | [TRTLLM-15264][test] Kimi K3 disagg review fixups: KDA test geometry, gate docs, example cleanup | `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/ctx_config.yaml`, `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` |
| 2026-08-22 | [#17800](https://github.com/NVIDIA/TensorRT-LLM/pull/17800) | merged | [TRTLLM-15033][feat] Upstream Kimi K3 MLA decode backend selection to main | `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-08-22 | [#17999](https://github.com/NVIDIA/TensorRT-LLM/pull/17999) | merged | [None][fix] release Kimi K3 checkpoint mappings after loading | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-23 | [#17822](https://github.com/NVIDIA/TensorRT-LLM/pull/17822) | merged | [TRTLLM-15498][refactor] consolidate Kimi KDA production frontend | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modules/kimi_kda/kimi_kda_test_utils.py` |
| 2026-08-25 | [#17796](https://github.com/NVIDIA/TensorRT-LLM/pull/17796) | merged | [None][feat] Kimi K3: KDA-TP + MLA-DCP (helix) wiring | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-08-25 | [#17980](https://github.com/NVIDIA/TensorRT-LLM/pull/17980) | merged | [TRTLLM-15176][fix] Harden Kimi K3 tool-call parsing | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` |
| 2026-08-25 | [#18059](https://github.com/NVIDIA/TensorRT-LLM/pull/18059) | merged | [None][fix] Kimi K3: bound MegaMoE expert-weight memory at EP8; drop the MoE TP/EP env overrides | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-08-27 | [#17741](https://github.com/NVIDIA/TensorRT-LLM/pull/17741) | merged | [None][feat] k3 weight pipeline opt | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` |
| 2026-08-28 | [#17845](https://github.com/NVIDIA/TensorRT-LLM/pull/17845) | merged | [TRTLLM-14764][feat] trtllm-serve: Kimi K3 API compliance for the Kimi Vendor Verifier (KVV) | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` |
| 2026-08-28 | [#17870](https://github.com/NVIDIA/TensorRT-LLM/pull/17870) | merged | [TRTLLM-15498][perf] optimize Kimi KDA prefill convolution data flow | `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` |
| 2026-08-28 | [#18226](https://github.com/NVIDIA/TensorRT-LLM/pull/18226) | merged | [None][fix] Keep CuTe-DSL MLA decode for Kimi K3 H=96 speculative-verify batches | `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-08-31 | [#18164](https://github.com/NVIDIA/TensorRT-LLM/pull/18164) | merged | [TRTLLM-14705][fix] Kimi K3 B200 enablement: MLA decode dispatch fix, L0 wiring, docs | `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `examples/kimi_k3/README.md` |
| 2026-09-01 | [#17921](https://github.com/NVIDIA/TensorRT-LLM/pull/17921) | merged | [TRTLLM-15035][test] Wire Kimi K3 spec-dec and suffix-automaton tests into L0 CI | `tests/integration/defs/test_kimi_k3_specdec.py`, `tests/integration/defs/kimi_k3_disagg_parity.py` |
| 2026-09-02 | [#18064](https://github.com/NVIDIA/TensorRT-LLM/pull/18064) | merged | [TRTLLM-15498][perf] prepare Kimi K3 prefill metadata | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` |
| 2026-09-02 | [#18251](https://github.com/NVIDIA/TensorRT-LLM/pull/18251) | merged | [TRTLLM-15498][perf] optimize Kimi KDA decode data flow | `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/thop/parallel/test_kda_decode.py` |
| 2026-09-02 | [#18491](https://github.com/NVIDIA/TensorRT-LLM/pull/18491) | merged | [None][test] Add coverage for KimiLinearForCausalLM._setup_helix_mappings and related paths | `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` |
| 2026-09-04 | [#17816](https://github.com/NVIDIA/TensorRT-LLM/pull/17816) | merged | [None][feat] Kimi k3 Support bcg | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` |
| 2026-09-04 | [#18643](https://github.com/NVIDIA/TensorRT-LLM/pull/18643) | merged | [None][perf] Give the K3 KDA prefill conv input its layout without a repack | `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` |
| 2026-09-05 | [#18682](https://github.com/NVIDIA/TensorRT-LLM/pull/18682) | merged | [https://nvbugs/6707518][fix] Fix Kimi K3 spec dec test | `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/integration/defs/test_kimi_k3_specdec.py` |
| 2026-09-07 | [#18294](https://github.com/NVIDIA/TensorRT-LLM/pull/18294) | merged | [None][feat] support Kimi K3 KDA replay with KV cache manager V2 | `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` |
| 2026-09-07 | [#18699](https://github.com/NVIDIA/TensorRT-LLM/pull/18699) | merged | [None][test] add Kimi K3 feature matrix coverage | `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-09-09 | [#18709](https://github.com/NVIDIA/TensorRT-LLM/pull/18709) | merged | [None][fix] Kimi K3: admit every trtllm-gen SiTu quant format, not just MXFP4 | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` |
| 2026-09-09 | [#18728](https://github.com/NVIDIA/TensorRT-LLM/pull/18728) | merged | [None][fix] share Kimi auxiliary streams | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`, `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` |
| 2026-09-13 | [#19088](https://github.com/NVIDIA/TensorRT-LLM/pull/19088) | merged | [None][test] Supply auxiliary streams in Kimi K3 NVFP4 regression | `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` |
| 2026-09-15 | [#18461](https://github.com/NVIDIA/TensorRT-LLM/pull/18461) | merged | [TRTLLM-16020][test] Add Kimi K3 GSM8K accuracy tests to GB300 multi-node post-merge CI | `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-09-16 | [#19084](https://github.com/NVIDIA/TensorRT-LLM/pull/19084) | merged | [https://nvbugs/6656598][tests] Deprecate K2 E2E test for K3 | `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-09-16 | [#19191](https://github.com/NVIDIA/TensorRT-LLM/pull/19191) | merged | [TRTLLM-16188][test] Add Kimi K3 short-context perf cases and fix stale disagg note | `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` |
| 2026-09-18 | [#19277](https://github.com/NVIDIA/TensorRT-LLM/pull/19277) | merged | [None][fix] Make MoonViT replication helix-aware | `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` |
| 2026-09-19 | [#19179](https://github.com/NVIDIA/TensorRT-LLM/pull/19179) | merged | [None][refactor] Clean up Kimi checkpoint FP8 attention loading | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/modeling/kimi_k3_mla_reference.py` |
| 2026-09-19 | [#19182](https://github.com/NVIDIA/TensorRT-LLM/pull/19182) | merged | [None][feat] Kimi K3 attention-residual RMSNorm fusion + KDA beta-cache alignment | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` |
| 2026-09-21 | [#19003](https://github.com/NVIDIA/TensorRT-LLM/pull/19003) | merged | [None][feat] Kimi K3: unlock the CUTEDSL MoE backend for NVFP4 SiTU | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` |
| 2026-09-21 | [#19040](https://github.com/NVIDIA/TensorRT-LLM/pull/19040) | merged | [TRTLLM-16564][feat] MLA-backboned standalone DSpark drafter (Inferact/Kimi-K3-DSpark) | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` |
| 2026-10-02 | [#19784](https://github.com/NVIDIA/TensorRT-LLM/pull/19784) | merged | [https://nvbugs/6783973][doc] Stop listing supported SA speculation as a Kimi K3 limitation | `examples/kimi_k3/README.md` |
| 2026-10-07 | [#19758](https://github.com/NVIDIA/TensorRT-LLM/pull/19758) | merged | [#19756][fix] Parse hyphenated function names in the Kimi K2 tool parser | `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` |
| 2026-10-08 | [#19885](https://github.com/NVIDIA/TensorRT-LLM/pull/19885) | merged | [None][fix] Kimi K3 KDA prefill: cap the scratch caches at 2 entries | `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` |
| 2026-10-08 | [#19829](https://github.com/NVIDIA/TensorRT-LLM/pull/19829) | merged | [None][fix] Kimi K3 attn_res kernels: order the ws_stats reads and fence the slot releases | `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` |
| 2026-10-14 | [#19988](https://github.com/NVIDIA/TensorRT-LLM/pull/19988) | merged | [None][fix] Kimi K3 / KDA / MNNVL / DFlash: fixes for defects on main | `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` |
| 2026-10-15 | [#19387](https://github.com/NVIDIA/TensorRT-LLM/pull/19387) | merged | [None][test] Validate Kimi default KVCM V2 accuracy and disaggregated transfer | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-10-17 | [#19960](https://github.com/NVIDIA/TensorRT-LLM/pull/19960) | merged | [None][feat] Kimi K3 optimizations on Rubin | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` |
| 2026-10-18 | [#20163](https://github.com/NVIDIA/TensorRT-LLM/pull/20163) | merged | [None][test] Kimi-K3 and MiniMax-M3 AgentX perf-sanity cases, AgentX single-phase lanes, drop gpt-oss | `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` |
| 2026-10-23 | [#20576](https://github.com/NVIDIA/TensorRT-LLM/pull/20576) | merged | [None][feat] Kimi K3: DWDP fabric gather and TCPStore rendezvous, KVCM-managed KDA replay buffers | `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py` |
| 2026-10-28 | [#20597](https://github.com/NVIDIA/TensorRT-LLM/pull/20597) | merged | [None][feat] Kimi K3: helix_a2a token-sliced MoE under helix + attention DP | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py` |
| 2026-10-28 | [#21080](https://github.com/NVIDIA/TensorRT-LLM/pull/21080) | merged | [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases | `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` |
| 2026-10-28 | [#21011](https://github.com/NVIDIA/TensorRT-LLM/pull/21011) | merged | [None][fix] Kimi K3 attn_res persistent fused kernel: 64-bit candidate offsets | `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` |
| 2026-10-28 | [#20893](https://github.com/NVIDIA/TensorRT-LLM/pull/20893) | merged | [None][feat] Consolidate Kimi K3 native modeling work into main (#19990, #19991) | `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_kernel.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_kda_attn/k3_kda_attn_kernel.py` |
| 2026-10-29 | [#20941](https://github.com/NVIDIA/TensorRT-LLM/pull/20941) | merged | [None][perf] Kimi-K3 KDA prefill grid sizing and MTP-verify kernels; DWDP cross-step expert prefetch with configurable slots | `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py`, `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` |
| 2026-10-30 | [#20888](https://github.com/NVIDIA/TensorRT-LLM/pull/20888) | merged | [None][feat] Kimi K3: support NVFP4 KV cache (FP4 MLA) with the hybrid KV cache manager | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`, `tensorrt_llm/_torch/kimi_k3_cache_policy.py` |
| 2026-10-30 | [#21200](https://github.com/NVIDIA/TensorRT-LLM/pull/21200) | merged | [None][refactor] Adopt per-family native libraries for K3 modeling v2 | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlCommOp.cpp` |
| 2026-11-03 | [#21391](https://github.com/NVIDIA/TensorRT-LLM/pull/21391) | merged | [None][fix] Kimi-K3: honour the thinking and effort settings of Anthropic and chat requests | `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`, `tensorrt_llm/serve/extensions/kimi_k3.py`, `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` |
| 2026-11-04 | [#21489](https://github.com/NVIDIA/TensorRT-LLM/pull/21489) | merged | [None][fix] Kimi-K3: count Responses usage as Chat Completions does | `tensorrt_llm/serve/extensions/kimi_k3.py`, `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` |
| 2026-11-04 | [#21505](https://github.com/NVIDIA/TensorRT-LLM/pull/21505) | merged | [None][test] Add coverage for KimiK3ForConditionalGeneration | `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` |
| 2026-11-04 | [#21504](https://github.com/NVIDIA/TensorRT-LLM/pull/21504) | merged | [None][test] Add coverage for KimiK25ForConditionalGeneration | `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` |
| 2026-11-04 | [#21503](https://github.com/NVIDIA/TensorRT-LLM/pull/21503) | merged | [None][fix] Kimi K2 tool parser: release the arguments of a call that ends the stream | `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` |
| 2026-11-04 | [#21399](https://github.com/NVIDIA/TensorRT-LLM/pull/21399) | merged | [TRTLLM-14978][perf] Kimi-K3 decode attention-residual kernel: CuTe DSL PDL mix with the MoE residual folded in, MXFP8 hand-off to KDA, gated/sigmoid low-M G... | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py` |
| 2026-11-06 | [#21012](https://github.com/NVIDIA/TensorRT-LLM/pull/21012) | merged | [None][feat] Dense DWDP for Kimi-K3 context servers and a balanced DWDP expert partition | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py` |
| 2026-11-06 | [#21400](https://github.com/NVIDIA/TensorRT-LLM/pull/21400) | merged | [TRTLLM-14978][perf] Kimi-K3 MoE decode front: routing + moe_sort in one launch, CuTe router logits, router-first order, NVFP4 latent_down epilogue | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py` |
| 2026-11-10 | [#21911](https://github.com/NVIDIA/TensorRT-LLM/pull/21911) | merged | [None][test] Place the Kimi K3 unit tests by scope | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py` |
| 2026-11-10 | [#21832](https://github.com/NVIDIA/TensorRT-LLM/pull/21832) | merged | [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases | `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` |
| 2026-11-13 | [#21625](https://github.com/NVIDIA/TensorRT-LLM/pull/21625) | merged | [None][fix] Kimi-K3 tool parser: warn only when a call names no declared tool | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` |
| 2026-11-16 | [#22168](https://github.com/NVIDIA/TensorRT-LLM/pull/22168) | merged | [None][test] Add coverage for KimiLinearForCausalLM | `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` |
| 2026-11-16 | [#21959](https://github.com/NVIDIA/TensorRT-LLM/pull/21959) | merged | [None][feat] Run Kimi K3 shared experts through the SM107 MXFP8 FC12 kernel | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py`, `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` |
| 2026-11-17 | [#22078](https://github.com/NVIDIA/TensorRT-LLM/pull/22078) | merged | [https://nvbugs/7023200][fix] Enable FP4 MLA on SM100/SM103, preserve Kimi KV policy and fixed cache budget | `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` |
| 2026-11-17 | [#22330](https://github.com/NVIDIA/TensorRT-LLM/pull/22330) | merged | [None][fix] Kimi-K3: stop skipping the decode-kernel prewarm | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` |
| 2026-11-18 | [#21996](https://github.com/NVIDIA/TensorRT-LLM/pull/21996) | merged | [None][feat] Kimi K3 NVFP4 on Rubin (SM107): four modeling_v2 targets | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_mufu16.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/k3_fp8w_lowm_gemm.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` |
| 2026-11-18 | [#22545](https://github.com/NVIDIA/TensorRT-LLM/pull/22545) | merged | [None][fix] Kimi K3 Modeling V2: follow the FP4 MLA backend API on main | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py` |
| 2026-11-19 | [#22615](https://github.com/NVIDIA/TensorRT-LLM/pull/22615) | merged | [https://nvbugs/7088415][fix] Raise Kimi K3 NVFP4 DEP8 memory gate | `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-11-19 | [#22247](https://github.com/NVIDIA/TensorRT-LLM/pull/22247) | merged | [TRTLLM-17793][chore] Build the Kimi K3 Modeling V2 targets without Modeling V1 model code | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/drafter.py` |
| 2026-11-20 | [#22689](https://github.com/NVIDIA/TensorRT-LLM/pull/22689) | merged | [https://nvbugs/7125857][fix] Update K3 Helix probe for the shared KV gate | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` |
| 2026-11-23 | [#22685](https://github.com/NVIDIA/TensorRT-LLM/pull/22685) | merged | [https://nvbugs/7125691][fix] Restore the Kimi K3 KDA reference helpers used by test_kda_prefill.py | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py` |
| 2026-11-24 | [#22793](https://github.com/NVIDIA/TensorRT-LLM/pull/22793) | merged | [https://nvbugs/7135748][fix] Declare helix_global_kv_lens in K3 spec-head test metadata | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py` |
| 2026-11-25 | [#22322](https://github.com/NVIDIA/TensorRT-LLM/pull/22322) | merged | [None][fix] Preserve FP32 split-K accumulation for Kimi SM107 | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py` |
| 2026-11-25 | [#22570](https://github.com/NVIDIA/TensorRT-LLM/pull/22570) | merged | [None][test] Fix the Kimi K3 tests that follow the hybrid manager push-down | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py` |
| 2026-11-26 | [#21111](https://github.com/NVIDIA/TensorRT-LLM/pull/21111) | merged | [None][fix] serve: take Kimi-K3 chat prompt ids from its renderer; count_tokens matches usage | `tensorrt_llm/serve/extensions/kimi_k3.py` |
| 2026-11-29 | [#22660](https://github.com/NVIDIA/TensorRT-LLM/pull/22660) | merged | [TRTLLM-17818][feat] Kimi K3.1 Pro modeling_v2: MXFP4 and NVFP4 targets for GB300 and Vera Rubin | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` |
| 2026-11-30 | [#22736](https://github.com/NVIDIA/TensorRT-LLM/pull/22736) | merged | [#22735][fix] Kimi K2 tool parser: skip a call to an undeclared function in streaming too | `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` |
| 2026-11-30 | [#21588](https://github.com/NVIDIA/TensorRT-LLM/pull/21588) | merged | [TRTLLM-16731][perf] Read Kimi-Linear expert shards with pread into pinned host buffers | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-12-01 | [#22932](https://github.com/NVIDIA/TensorRT-LLM/pull/22932) | merged | [None][test] Retire Kimi-K2.5 & Ministral-8B tests, move Mistral-Large-3 to post-merge, and deduplicate Kimi K3 suites | `tests/integration/defs/test_kimi_k3_specdec.py` |
| 2026-12-01 | [#22400](https://github.com/NVIDIA/TensorRT-LLM/pull/22400) | merged | [None][feat] Support DSpark confidence scheduling for Kimi K3 | `examples/models/core/deepseek_v4/README.md`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py` |
| 2026-12-01 | [#22953](https://github.com/NVIDIA/TensorRT-LLM/pull/22953) | merged | [https://nvbugs/7125714][fix] Align the K3 FP4 MLA test fixture with the current Fp4MlaState | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py` |
| 2026-12-02 | [#23164](https://github.com/NVIDIA/TensorRT-LLM/pull/23164) | merged | [None][fix] Fix Kimi K3.1 draft history under overlap | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` |
| 2026-12-02 | [#23084](https://github.com/NVIDIA/TensorRT-LLM/pull/23084) | merged | [None][fix] Support canonical image placeholder on tokenized Kimi K3 / K3.1 prompts | `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py` |
| 2026-12-03 | [#23279](https://github.com/NVIDIA/TensorRT-LLM/pull/23279) | merged | [TRTLLM-18378][fix] Import TransformersTokenizer from tensorrt_llm.tokenizer in kimi_k3_processor_utils | `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` |
| 2026-12-03 | [#20717](https://github.com/NVIDIA/TensorRT-LLM/pull/20717) | merged | [TRTLLM-16725][refactor] Move Kimi K3 weight loading into modeling_kimi_k3_loader.py | `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py`, `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` |
| 2026-12-04 | [#23350](https://github.com/NVIDIA/TensorRT-LLM/pull/23350) | merged | [None][test] Remove hard-coded Kimi K3 DSpark pytest timeout | `tests/integration/defs/accuracy/test_kimi3.py` |
| 2026-12-04 | [#23243](https://github.com/NVIDIA/TensorRT-LLM/pull/23243) | merged | [None][perf] Make Kimi K3.1 large-bucket MegaMoE tactics opt-in | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py` |
| 2026-12-04 | [#23309](https://github.com/NVIDIA/TensorRT-LLM/pull/23309) | merged | [None][test] Replace Kimi K3 SM107 GSM8K entries with VR200 8k1k QA perf configs | `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` |
| 2026-12-07 | [#23209](https://github.com/NVIDIA/TensorRT-LLM/pull/23209) | merged | [None][fix] Order all math warps' TMEM loads before the dealloc in the Kimi K3.1 Rubin paged MQA-logits kernel | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/rubin_fp8_paged_mqa_logits.py` |
| 2026-12-07 | [#23210](https://github.com/NVIDIA/TensorRT-LLM/pull/23210) | merged | [None][fix] Acquire at cluster scope on the DSMEM mailbox waits of the Kimi K3.1 Rubin router and push GEMMs | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_router_exact.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/kernels/spec/rubin_draft_gemm_push.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/kernels/moe/rubin_ull_push_gemm.py` |
| 2026-12-08 | [#23405](https://github.com/NVIDIA/TensorRT-LLM/pull/23405) | merged | [None][feat] Kimi K3.1 SM107 DEP16: static expert placement from moe_config.load_balancer | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` |
| 2026-12-09 | [#23611](https://github.com/NVIDIA/TensorRT-LLM/pull/23611) | merged | [None][perf] Kimi K3.1: key-sharded decode Top-K on the general Helix path | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py` |
| 2026-12-09 | [#22512](https://github.com/NVIDIA/TensorRT-LLM/pull/22512) | merged | [None][feat] Kimi K3 NVFP4 on Rubin (SM107): ultra-low-latency Helix16 modeling_v2 target | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py` |
| 2026-12-09 | [#23679](https://github.com/NVIDIA/TensorRT-LLM/pull/23679) | merged | [None][fix] Bound the K3.1 draft page check by the committed window | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` |
| 2026-12-10 | [#23637](https://github.com/NVIDIA/TensorRT-LLM/pull/23637) | merged | [None][test] Add VR200 Kimi K3 NVFP4 AgentX Pareto disaggregated perf recipes | `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` |
| 2026-12-10 | [#23355](https://github.com/NVIDIA/TensorRT-LLM/pull/23355) | merged | [None][test] Add Kimi K3.1 Pro MXFP4 GB300 post-merge perf-sanity cases | `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml` |
| 2026-12-10 | [#21112](https://github.com/NVIDIA/TensorRT-LLM/pull/21112) | merged | [None][fix] Kimi-K3 tool parser: read calls whose close tags are missing | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` |
| 2026-12-10 | [#23237](https://github.com/NVIDIA/TensorRT-LLM/pull/23237) | merged | [TRTLLM-18406][feat] Support dspark for Kimi K3.1 Pro | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py` |
| 2026-12-11 | [#23751](https://github.com/NVIDIA/TensorRT-LLM/pull/23751) | merged | [None][feat] Support new TP layouts for K3.1 | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py` |
| 2026-12-12 | [#22100](https://github.com/NVIDIA/TensorRT-LLM/pull/22100) | merged | [None][feat] Adaptive EPLB: replicate hot experts and re-route tokens while decoding, with DSv4 + Kimi K3.1 on MegaMoE | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` |
| 2026-12-13 | [#21265](https://github.com/NVIDIA/TensorRT-LLM/pull/21265) | merged | [None][perf] Kimi K3: start shared expert at MoE A2A dispatch for small batches | `tensorrt_llm/_torch/models/modeling_kimi_linear.py` |
| 2026-12-14 | [#23843](https://github.com/NVIDIA/TensorRT-LLM/pull/23843) | merged | [https://nvbugs/7169034][fix] Test the Kimi K3.1 KDA metadata against values worked out from the batch | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_kda_metadata.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/kda_metadata.py` |
| 2026-12-14 | [#23855](https://github.com/NVIDIA/TensorRT-LLM/pull/23855) | merged | [#23712][perf] Kimi K3.1: map adaptive slots across 1..2048 rows in Rubin routing and prime adaptive variants | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py` |
| 2026-12-15 | [#23623](https://github.com/NVIDIA/TensorRT-LLM/pull/23623) | merged | [None][feat] Handle Kimi K3.1 recurrent state and snapshots | `tensorrt_llm/_torch/configs/kimi_k31.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_midchunk_snapshots.py`, `tensorrt_llm/_torch/modules/kimi_kda/midchunk_snapshots.py` |
| 2026-12-15 | [#23831](https://github.com/NVIDIA/TensorRT-LLM/pull/23831) | merged | [TRTLLM-18361][fix] Kimi K3.1: size the Helix drafter context store by the ledger block | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py` |
| 2026-12-16 | [#23807](https://github.com/NVIDIA/TensorRT-LLM/pull/23807) | merged | [TRTLLM-17818][perf] Massive merge back of Kimi K3.1 Pro GB300 MXFP4 + NVFP4 perf optimizations | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_key_shard_prune.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/gemm/mxfp8_lowm_gemm.py` |
| 2026-12-17 | [#24207](https://github.com/NVIDIA/TensorRT-LLM/pull/24207) | merged | [https://nvbugs/7259053][fix] Restrict Kimi K3.1 SM103 attention unit tests to on_sm(103) | `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_guarded_paged_topk.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_index_front.py` |
| 2026-12-18 | [#24204](https://github.com/NVIDIA/TensorRT-LLM/pull/24204) | merged | [TRTLLM-18410][refactor] Share CuTe DSL MoE experts between Modeling V1 and Kimi K3 | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/k3r_experts.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/weights.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/test_k3r_weight_binding.py` |
| 2026-12-18 | [#23781](https://github.com/NVIDIA/TensorRT-LLM/pull/23781) | merged | [None][feat] Improve Kimi streaming whitespace flush and strict tool defaults | `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`, `tensorrt_llm/serve/extensions/kimi_k31.py` |
| 2026-12-18 | [#24308](https://github.com/NVIDIA/TensorRT-LLM/pull/24308) | merged | [https://nvbugs/7264364][fix] Avoid optional None defaults in Rubin K3 routing CuTe DSL launches | `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py` |
| 2026-12-24 | [#23638](https://github.com/NVIDIA/TensorRT-LLM/pull/23638) | merged | [None][refactor] Migrate Kimi K3 ULL target to device_copy.CopyPlan and clean up FP4 MLA tests/scratch | `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/common/k3_ull_runtime.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_step/copy_plan_prologue.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/test_k3_ull_copy_plan_cuda.py` |
| 2026-12-25 | [#24181](https://github.com/NVIDIA/TensorRT-LLM/pull/24181) | merged | [TRTLLM-17818][feat] Kimi K3.1: tuned GB300 MXFP4 Helix decode target (helix8) | `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/moe/moe_front.py` |

## 逐 PR diff 审计卡

### PR #9711 - Deployment Guide for Kimi K2 Thinking on TensorRT LLM - Blackwell

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/9711
- 状态/时间: merged / 2025-12-05
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+309/-0，本地 patch 534 行。
- 动机: 给 Kimi K2 Thinking NVFP4 在 DGX B200 与 GB200 NVL72 上的部署提供官方路径。
- 实现要点: 文档加入 Docker build/run、`trtllm-serve nvidia/Kimi-K2-Thinking-NVFP4`、8-way EP/attention DP、SLURM wide EP 和 disaggregated serving 示例。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+trtllm-serve nvidia/Kimi-K2-Thinking-NVFP4 \
+--extra_llm_api_options
```

- 已读文件: `deployment-guide-for-kimi-k2-thinking-on-trtllm.md`
- 验证与风险: SOTA loop 里 TensorRT-LLM Kimi lane 要标注 Blackwell/GB200 和 disagg 形态；文档命令不是 engine 后端的等价物。

### PR #9830 - Support tool parser for Kimi K2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/9830
- 状态/时间: merged / 2025-12-12
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 5 个文件，+374/-1，本地 patch 528 行。
- 动机: Kimi K2 OpenAI-compatible serving 需要正确解析 tool call，否则 agentic workload 的功能/评分会偏离。
- 实现要点: 新增 `kimi_k2_tool_parser.py`，接入 OpenAI server postprocess handler 和 parser factory，并补工具调用测试。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+from .kimi_k2_tool_parser import KimiK2ToolParser
+class KimiK2ToolParser(BaseToolParser):
+        "kimi_k2": KimiK2ToolParser,
```

- 已读文件: `openai_server.py`, `postprocess_handlers.py`, `kimi_k2_tool_parser.py`, `tool_parser_factory.py`, tests
- 验证与风险: 对 agentic benchmark，tool parser 是 correctness surface；不能只比较 tokens/s。

### PR #11645 - [None][chore] Moving kimi-k2-thinking deployment guide configs to config files.

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11645
- 状态/时间: merged / 2026-02-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md`, `examples/configs/curated/kimi-k2-thinking.yaml`, `examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml`；关联提交 `730797461ee5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+168/-129，可读 patch 336 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/configs/curated/kimi-k2-thinking.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15；`docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md` modified +50/-129 (179 lines); hunks: -30,37 +30,42 @@ make -C docker release_build IMAGE_TAG=kimi-k2-thinking-local; -84,120 +89,36 @@ When the `Status: 200` code is returned, the server is read...；`examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml` added +98/-0 (98 lines); hunks: -0,0 +1,98。
- 代码 diff 细节:
  - `examples/configs/curated/kimi-k2-thinking.yaml` added +15/-0 (15 lines); hunks: -0,0 +1,15
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md` modified +50/-129 (179 lines); hunks: -30,37 +30,42 @@ make -C docker release_build IMAGE_TAG=kimi-k2-thinking-local; -84,120 +89,36 @@ When the `Status: 200` code is returned, the server is read...
  - `examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml` added +98/-0 (98 lines); hunks: -0,0 +1,98
- 关键代码摘录:

```diff
diff -- examples/configs/curated/kimi-k2-thinking.yaml
@@ -0,0 +1,15 @@
+max_batch_size: 128
+max_num_tokens: 8448
+max_seq_len: 8212
+tensor_parallel_size: 8
+moe_expert_parallel_size: 8
+enable_attention_dp: true
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md
@@ -30,37 +30,42 @@ make -C docker release_build IMAGE_TAG=kimi-k2-thinking-local
-### Launch the TensorRT LLM Server
+### Recommended Performance Settings
+We maintain YAML configuration files with recommended performance settings in the [`examples/configs`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/configs) directory
+'''shell
+TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment
+EXTRA_LLM_API_FILE=${TRTLLM_DIR}/examples/configs/curated/kimi-k2-thinking.yaml
diff -- examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml
@@ -0,0 +1,98 @@
```

- 提取文件（未人工审阅）:
  - docs: `examples/configs/curated/kimi-k2-thinking.yaml` added +15/-0; `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md` modified +50/-129; `examples/wide_ep/slurm_scripts/kimi-k2-thinking.yaml` added +98/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/source/deployment-guide/deployment-guide-for-kimi-k2-thinking-on-trtllm.md`, `docs/source/deployment-guide/index.rst`, `examples/configs/curated/kimi-k2-thinking.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #11777 - Add Kimi-K2.5 text model support (NVFP4)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11777
- 状态/时间: merged / 2026-03-04
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 2 个文件，+96/-0，本地 patch 532 行。
- 动机: TensorRT-LLM PyTorch backend 需要把 Kimi-K2.5 text NVFP4 接入已有 DeepSeekV3-style runtime。
- 实现要点: 在 `modeling_deepseekv3.py` 中适配 Kimi K2.5 text model，并新增 accuracy refs/tests。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+MODEL_NAME = "moonshotai/Kimi-K2.5"
+quant_algo: NVFP4
```

- 已读文件: `modeling_deepseekv3.py`, accuracy tests/refs
- 验证与风险: Kimi K2.5 text 与 Kimi multimodal 不是同一验证面；benchmark 记录要区分 text-only 和 VLM。

### PR #11780 - AutoDeploy onboarding agent + Kimi K2.5 AD modeling code

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/11780
- 状态/时间: merged / 2026-03-05
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 9 个文件，+2190/-9，本地 patch 2,807 行。
- 动机: Kimi K2.5 需要 AutoDeploy modeling code，而不是仅依赖通用 PyTorch model wrapper。
- 实现要点: 新增 `modeling_kimi_k2.py`、registry config、MLA custom ops 和 AutoDeploy tests，并加入 agent/scaffolding 文件。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+model_factory: KimiK2ForCausalLM
+flashinfer_mla
```

- 已读文件: agent scaffold files, `configs/kimi_k2.yaml`, `flashinfer_mla.py`, `torch_backend_mla.py`, `modeling_kimi_k2.py`, AD tests
- 验证与风险: TensorRT-LLM Kimi 竞品路径可能是 AutoDeploy，而不是普通 model wrapper；SGLang loop 要记录 backend/API 入口。

### PR #13801 - Add reasoning parser for Kimi-K2.5 and enable auto flow

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/13801
- 状态/时间: merged / 2026-05-11
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 2 个文件，+5/-1，本地 patch 47 行。
- 动机: Kimi-K2.5 thinking output 需要自动选择正确 reasoning parser。
- 实现要点: `commands/serve.py` 的 auto-detect hint 加入 `kimi_k2/kimi_k25`，`reasoning_parser.py` 注册 `kimi_k25` 且 `reasoning_at_start=True`。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+"kimi_k25": "kimi_k25",
+@register_reasoning_parser("kimi_k25", reasoning_at_start=True)
```

- 已读文件: `commands/serve.py`, `llmapi/reasoning_parser.py`
- 验证与风险: AIME/agentic 输出解析不同会改变分数；公平对比必须记录 reasoning parser。

### PR #12788 - Add Kimi K2.5 multimodal vision support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/12788
- 状态/时间: merged / 2026-05-14
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 12 个文件，+2912/-64，本地 patch 3,536 行。
- 动机: Kimi K2.5 需要 text/image/video multimodal path，包括 vision encoder、processor、hashing fallback 和 multimodal eval。
- 实现要点: 新增 `KimiK25ForConditionalGeneration`、`KimiK25VisionModel`、input processor、vision attention/projector 结构，接入 multimodal eval/test。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+@register_auto_model("KimiK25ForConditionalGeneration")
+class KimiK25ForConditionalGeneration(PreTrainedModel):
+    "video_placeholder": "<|kimi_k25_video_placeholder|>",
```

- 已读文件: `modeling_kimi_k25.py`, `modeling_deepseekv3.py`, eval wrappers, multimodal tests, `test_modeling_kimi_k25.py`
- 验证与风险: 多模态 Kimi 比 text-only 多了 vision encoder、placeholder expansion、hashing fallback；profile 要分 stage。

### PR #14379 - Fix Kimi_k25 with spec dec

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14379
- 状态/时间: merged / 2026-05-22
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+53/-35，本地 patch 187 行。
- 动机: Kimi K2.5 在 speculative decoding 下 multimodal params 和 `lm_head` 访问不完整。
- 实现要点: `forward` 显式接收 `multimodal_params`，按 `attn_metadata.num_contexts` 切 context params，并增加 `lm_head` 代理方法。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+multimodal_params: Optional[List[MultimodalParams]] = None
+def lm_head(self): return self.llm.lm_head
```

- 已读文件: `tensorrt_llm/_torch/models/modeling_kimi_k25.py`
- 验证与风险: SGLang 对标 speculative decoding 时，要确认 multimodal context-only 路径是否正确处理。

### PR #14392 - [https://nvbugs/6182617][fix] Restore K2.5 multimodal dep8 accuracy test on transformers 5.5.x

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14392
- 状态/时间: merged / 2026-05-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`；关联提交 `546a5b091256`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+42/-3，可读 patch 82 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +36/-0 (36 lines); hunks: -1052,6 +1052,13 @@ def __init__(; -1168,6 +1175,35 @@ def get_num_tokens_per_video(self, *, video: List, **kwar...; symbols: __init__, config, get_num_tokens_per_video, _ensure_k25_slow_tokenizer，涉及 `__init__, config, get_num_tokens_per_video`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +36/-0 (36 lines); hunks: -1052,6 +1052,13 @@ def __init__(; -1168,6 +1175,35 @@ def get_num_tokens_per_video(self, *, video: List, **kwar...; symbols: __init__, config, get_num_tokens_per_video, _ensure_k25_slow_tokenizer
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -1052,6 +1052,13 @@ def __init__(
+        # transformers 5.5.x ``AutoTokenizer`` may route K2.5 to the Rust
+        # fast backend, which BPE-splits ``<|media_pad|>`` / ``<|im_user|>``
+        # / etc. instead of mapping them to their canonical IDs. Force the
+        # K2.5 slow ``TikTokenTokenizer`` for deterministic tokenization.
+        # See NVBug 6182617.
+        self._ensure_k25_slow_tokenizer()
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +36/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/test_llm_api_pytorch_multimodal.py`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`, `tests/integration/test_lists/waives.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #14741 - [https://nvbugs/6227203][fix] Remove redundant TikTokenTokenizer shim from KimiK25InputProcessor

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14741
- 状态/时间: merged / 2026-06-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`；关联提交 `28845ddf99a3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+0/-85，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +0/-84 (84 lines); hunks: -291,23 +291,6 @@ def _frames_to_chunks(; -1069,16 +1052,6 @@ def __init__(; symbols: _frames_to_chunks, __init__, config, get_num_tokens_per_video，涉及 `_frames_to_chunks, __init__, config`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +0/-84 (84 lines); hunks: -291,23 +291,6 @@ def _frames_to_chunks(; -1069,16 +1052,6 @@ def __init__(; symbols: _frames_to_chunks, __init__, config, get_num_tokens_per_video
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -291,23 +291,6 @@ def _frames_to_chunks(
-# K2.5 special token markers that the transformers 5.5.x Rust fast tokenizer
-# BPE-splits instead of mapping to canonical IDs. When any of these appear in
-# a prompt, we must route tokenization through the slow ``TikTokenTokenizer``.
-# Pure text (no markers and no multimodal data) keeps the fast tokenizer.
-# See NVBug 6182617 (correctness) and NVBug 6248987 (perf).
-_K25_SPECIAL_TOKEN_MARKERS = (
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +0/-84
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/waives.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #14960 - [None][test] Update K2.5 andGLM-5 into CI Perf Test

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14960
- 状态/时间: merged / 2026-06-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`；关联提交 `835fd6115bf7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 48 个文件，+2666/-41，可读 patch 2937 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -60,6 +60,9 @@ worker_config:；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -60,6 +60,9 @@ worker_config:；`tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -71,6 +71,9 @@ worker_config:；`tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -71,6 +71,9 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -60,6 +60,9 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -60,6 +60,9 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -71,6 +71,9 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0 (3 lines); hunks: -71,6 +71,9 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml
@@ -60,6 +60,9 @@ worker_config:
+      load_balancer:
+        num_slots: 416
+        layer_updates_per_iter: 1
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml
@@ -60,6 +60,9 @@ worker_config:
+      load_balancer:
+        num_slots: 416
+        layer_updates_per_iter: 1
diff -- tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml
@@ -71,6 +71,9 @@ worker_config:
+      load_balancer:
+        num_slots: 416
+        layer_updates_per_iter: 1
diff -- tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml
@@ -71,6 +71,9 @@ worker_config:
+      load_balancer:
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0; `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0; `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` renamed +3/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/integration/test_lists/test-db/l0_b200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_gpus_perf_sanity.yml`, `tests/integration/test_lists/test-db/l0_gb200_multi_nodes_perf_sanity_ctx1_node1_gpu4_gen1_node8_gpu32.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15233 - Fix embedding vocab mask for rejection sampling in Kimi-K2.5

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15233
- 状态/时间: merged / 2026-06-17
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+15/-8，本地 patch 129 行。
- 动机: FlashInfer rejection kernel 会为未接受 token pad 非 vocab 值，如果 embedding mask 不 clamp，会在 Kimi-K2.5 rejection sampling 中越界。
- 实现要点: 在 `pre_comm_embedding_ops` 中先 mask/clamp 输入，再做 `F.embedding`。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+# flashinfer's rejection kernel pads non-accepted tokens
+        input_, input_mask = get_masked_input_and_mask(
+            input_,
+            0,
+            weight.shape[0],
+        )
```

- 已读文件: `tensorrt_llm/_torch/modules/embedding.py`
- 验证与风险: speculative/rejection sampling 的 correctness 风险在 embedding 前处理，profile 表很难直接暴露。

### PR #15443 - Un-waive K2.5 Thinking FP4 disagg-NIXL tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15443
- 状态/时间: merged / 2026-06-23
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 2 个文件，+2/-3，本地 patch 86 行。
- 动机: Kimi K2.5 Thinking FP4 disaggregated NIXL e2e/gen_only lane 已足够稳定，可以从 waive 列表移除并拉长 KV transfer timeout。
- 实现要点: 删除 waives 中三条 Kimi NIXL skip，并在 perf-sanity YAML 设置 `kv_transfer_timeout_ms: 600000`。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+kv_transfer_timeout_ms: 600000
```

- 已读文件: `waives.txt`, `gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`
- 验证与风险: disagg/NIXL lane 与单机 serving 完全不同；SOTA loop 要单独建 workload bucket。

### PR #15180 - Add necessary methods for guided decoding in Kimi K2.5

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15180
- 状态/时间: merged / 2026-06-25
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+3/-0，本地 patch 28 行。
- 动机: Kimi K2.5 wrapper 缺少 guided decoding 需要的代理方法。
- 实现要点: 在 `KimiK25ForConditionalGeneration` 上透传 `set_guided_decoder` 到内部 LLM。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+def set_guided_decoder(self, *args, **kwargs):
+    return self.llm.set_guided_decoder(*args, **kwargs)
```

- 已读文件: `tensorrt_llm/_torch/models/modeling_kimi_k25.py`
- 验证与风险: guided decoding 会改变 decode control flow；benchmark 需要标注是否启用。

### PR #14848 - DeepSeek-V3.2 / Kimi-K2.5 的 RMSNorm NVFP4 量化融合

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/14848
- 状态/时间: merged / 2026-07-15
- 反查来源: `git log --name-only -- <model-files>`，并结合最终上游提交和 PR 正文。
- 代码 diff 已读范围: 完整 2,487 行 diff，16 个文件，+1993/-101。
- 动机: 静态 NVFP4 Kimi-K2.5 在兼容 Linear 前会分别启动 RMSNorm 和激活量化 kernel，既落地中间归一化张量，也多一次 launch。
- 实现要点: 新增 Blackwell 专用 C++/CUDA 算子，把可选 residual-add、RMSNorm 和 NVFP4 量化融合；同时支持紧凑与按行有 stride 的输入，需要其他消费者时还能返回未量化 norm，并把合适的 RMSNorm→Linear 边接到融合结果。
- 代码 diff 细节: `rmsNormFp4QuantKernel` 同时完成 reduction、E2M1 打包和 E4M3 block scale 输出；Python dispatch 对不支持的架构/shape 保持原路径。
- 关键代码摘录:

```diff
+// Fused (optional residual-add +) RMSNorm + NVFP4 input-quantize.
+__global__ void rmsNormFp4QuantKernel(RmsNormFp4QuantParams params)
+{
+    float const denom = rsqrtf(acc / params.hidden_size + params.eps);
+    uint32_t const quant_val = cvt_warp_fp16_to_fp4<T, kSfVecSize, false>(
+        pv, sf_scale, sf_out_ptr);
+}
```

- 已读文件: runtime：`cpp/tensorrt_llm/kernels/rmsNormFp4QuantKernels.{cu,h}`、`cpp/tensorrt_llm/thop/rmsNormFp4Quant.cpp`、`tensorrt_llm/_torch/modules/{rms_norm,linear,mla}.py`、`modeling_deepseekv3.py`；测试：`test_fused_rmsnorm_fp4_quantize.py`、`test_fp4_num_tokens_slice.py`、B200 test database。
- 验证与风险: 融合 FP4 epilogue 仅支持 SM10.x；验证同时比较 packed FP4 与反 swizzle 后的 scale factor，覆盖 stride 输入和不修改输入，并区分 RMSNorm 舍入漂移与对返回 norm 重新量化时的 bit-exact 要求。

### PR #15966 - [TRTLLM-13639][perf] Migrate Kimi perf-sanity tests to Transceiver v2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15966
- 状态/时间: merged / 2026-07-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` 等 12 个文件；关联提交 `4188dbe33076`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+32/-0，可读 patch 193 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -63,6 +63,8 @@ worker_config:; -88,5 +90,7 @@ worker_config:；`tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -86,5 +88,7 @@ worker_config:；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -86,5 +88,7 @@ worker_config:；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -92,6 +94,8 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -63,6 +63,8 @@ worker_config:; -88,5 +90,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -86,5 +88,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -86,5 +88,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -61,6 +61,8 @@ worker_config:; -92,6 +94,8 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb0_mtp0_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -63,6 +63,7 @@ worker_config:; -88,5 +89,6 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml
@@ -63,6 +63,8 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 384
@@ -88,5 +90,7 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 384
diff -- tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml
@@ -61,6 +61,8 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 384
@@ -86,5 +88,7 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 384
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml
@@ -61,6 +61,8 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 384
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb0_mtp0_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con2048_ctx1_dep4_gen1_dep32_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4096_ctx1_dep4_gen1_dep8_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_1k1k_con4_ctx1_dep4_gen1_tep4_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16482 - [TRTLLM-13639][test] Migrate Kimi dis-agg tests to Transceiver v2 and trim tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16482
- 状态/时间: merged / 2026-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py`；关联提交 `93909240665c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+32/-59，可读 patch 148 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +16/-1 (17 lines); hunks: -34,7 +34,7; -1517,6 +1517,21 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):; symbols: KimiK25ForConditionalGeneration, get_preferred_transceiver_runtime, __init__，涉及 `KimiK25ForConditionalGeneration, get_preferred_transceiver_runtime, __init__`；`tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +6/-0 (6 lines); hunks: -605,6 +605,12 @@ def test_auto_model_registered(self):; symbols: test_auto_model_registered, test_prefers_python_transceiver，涉及 `test_auto_model_registered, test_prefers_python_transceiver`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +16/-1 (17 lines); hunks: -34,7 +34,7; -1517,6 +1517,21 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):; symbols: KimiK25ForConditionalGeneration, get_preferred_transceiver_runtime, __init__
  - `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +6/-0 (6 lines); hunks: -605,6 +605,12 @@ def test_auto_model_registered(self):; symbols: test_auto_model_registered, test_prefers_python_transceiver
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -34,7 +34,7 @@
-from typing import Any, Dict, List, Optional, Tuple, Union
+from typing import Any, Dict, List, Literal, Optional, Tuple, Union
@@ -1517,6 +1517,21 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):
+    @classmethod
+    def get_preferred_transceiver_runtime(
+        cls,
diff -- tests/unittest/_torch/modeling/test_modeling_kimi_k25.py
@@ -605,6 +605,12 @@ def test_auto_model_registered(self):
+    def test_prefers_python_transceiver(self):
+        """Kimi-K2.5 defaults to the Python KV-cache transceiver in disagg."""
+        self.assertEqual(
+            KimiK25ForConditionalGeneration.get_preferred_transceiver_runtime(), "PYTHON"
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +16/-1
  - tests: `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +6/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/test_disaggregated_serving.py`, `tests/integration/test_lists/qa/llm_function_core.txt`, `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #16763 - 统一 phase-1 CUDA graph 清理

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16763
- 状态/时间: merged / 2026-07-27
- 反查来源: 最终上游提交
  `6046f34e1ac8fc20c2c5553d00a98eb15a172555`；已读完整 2 文件 diff。
- 代码 diff 已读范围: 2 files，+5/-8。
- 动机: KV capacity 估算已经关闭 phase-1 executor 并释放 CUDA graph，再次显式释放
  会重复资源所有权并干扰最终 KV-cache 分配。
- 实现要点: 由 `configure_kv_cache_capacity` 负责 graph/resource teardown，
  重建最终 KV manager 前只清除 profiling attention metadata。
- 代码 diff 细节: 从 `py_executor_creator.py` 删除第二次
  `_release_cuda_graphs()`，保留 `eng.attn_metadata = None`，并解除两个相关配置的
  waive。
- 关键代码摘录:

```diff
-            if eng.attn_metadata is not None:
-                if llm_args.cuda_graph_config is not None:
-                    eng._release_cuda_graphs()
+            if eng is not None:
         eng.attn_metadata = None
```

- 已读文件: `py_executor_creator.py` 与两个解除 waive 的 DeepSeek-V3Lite 集成用例。
- 验证与风险: 比较 capacity estimation 前后启动显存，并确认 graph resource 只释放一次。

### PR #16805 - 修复 disaggregated draft-token 记账

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/16805
- 状态/时间: merged / 2026-07-27
- 反查来源: 合并提交
  `93924532ff65e6dce000c1dcee604e585386781b`；已读完 6-commit 增量和该 PR
  的 5 文件完整 diff。
- 代码 diff 已读范围: 5 files，+164/-4。
- 动机: generation-only request 通过 `ContextPhaseParams` 接收 first-gen 与
  draft token，但 decode request 没有接管 draft token，sequence-length 也只统计
  first-gen token。
- 实现要点: `GenericLlmRequest` 在构造或后置 context 设置时接管 draft token；
  统一 helper 统计 first-gen + draft token，decoder sequence-length 使用该总数。
- 代码 diff 细节: `llmRequest.h` 新增 draft-token 接管和统一计数 helper；
  `createNewDecoderRequests.cpp` 替换只统计 first token 的算式，C++/Python 测试覆盖
  构造与后置 assignment。
- 关键代码摘录:

```diff
+        adoptContextPhaseDraftTokens();
+        auto numTokens = static_cast<SizeType32>(
+            contextPhaseParams.getFirstGenTokens().size());
+        numTokens += static_cast<SizeType32>(draftTokens->size());
```

- 已读文件: `llmRequest.h`、`createNewDecoderRequests.cpp`、C++ request 测试、
  Python executor-request 测试和 binding 测试。
- 验证与风险: 需覆盖有/无 draft token、后置 context assignment 和下游长度；
  这是 correctness fix，不是吞吐实测。

### PR #17225 - [None][feat] Add Kimi K3 KDA prefill/MTP decode CuTe DSL kernels and fused attention-residual kernel

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17225
- 状态/时间: merged / 2026-08-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/kimiK3AttnRes/CMakeLists.txt`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` 等 12 个文件；关联提交 `3e16ef24091b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+12059/-0，可读 patch 9819 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k123.py` added +2305/-0 (2305 lines)；`tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k1234.py` added +2278/-0 (2278 lines); hunks: -0,0 +1,2278; symbols: k1_internal_barrier, mma_tf32_m16n8k8, read_clock, fast_rcp，涉及 `k1_internal_barrier, mma_tf32_m16n8k8, read_clock`；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` added +1557/-0 (1557 lines); hunks: -0,0 +1,1557；`tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/k4_persistent.py` added +1496/-0 (1496 lines); hunks: -0,0 +1,1496; symbols: _DummyExperimentalDSL, mma_tf32_m16n8k8, inv_internal_barrier, _invert_diag，涉及 `_DummyExperimentalDSL, mma_tf32_m16n8k8, inv_internal_barrier`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k123.py` added +2305/-0 (2305 lines)
  - `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k1234.py` added +2278/-0 (2278 lines); hunks: -0,0 +1,2278; symbols: k1_internal_barrier, mma_tf32_m16n8k8, read_clock, fast_rcp
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` added +1557/-0 (1557 lines); hunks: -0,0 +1,1557
  - `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/k4_persistent.py` added +1496/-0 (1496 lines); hunks: -0,0 +1,1496; symbols: _DummyExperimentalDSL, mma_tf32_m16n8k8, inv_internal_barrier, _invert_diag
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` added +1352/-0 (1352 lines); hunks: -0,0 +1,1352; symbols: _ct, _current_cu_stream, _get_eqlen_dummies, _cute_int_type
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k1234.py
@@ -0,0 +1,2278 @@
+# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu
@@ -0,0 +1,1557 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/k4_persistent.py
@@ -0,0 +1,1496 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k123.py` added +2305/-0; `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/fused_k1234.py` added +2278/-0; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` added +1557/-0; `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/k4_persistent.py` added +1496/-0; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` added +1352/-0; `tensorrt_llm/_torch/cute_dsl_kernels/blackwell/kimi_k3_kda/akk_inverse.py` added +1075/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/unittest/_torch/cute_dsl/test_kimi_k3_kda_ptx_patch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17269 - [TRTLLM-14813][feat] Add Kimi K3 (KimiLinear) model

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17269
- 状态/时间: merged / 2026-08-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/kimi_linear.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_attn_res/__init__.py`, `tensorrt_llm/_torch/modules/kimi_k3_attn_res/_attn_res_kernels.py`, `tensorrt_llm/_torch/modules/kimi_k3_attn_res/kimi_k3_attn_res.py` 等 15 个文件；关联提交 `36922c7283ed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 49 个文件，+10705/-60，可读 patch 8877 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` added +2640/-0 (2640 lines)；`tensorrt_llm/_torch/configs/kimi_linear.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: KimiLinearConfig, __init__, attribute, is_mla，涉及 `KimiLinearConfig, __init__, attribute`；`tensorrt_llm/_torch/configs/__init__.py` modified +8/-0 (8 lines); hunks: -23,6 +23,7; -54,6 +55,12 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers，涉及 `_register_custom_configs_with_transformers`；`tensorrt_llm/_torch/models/__init__.py` modified +2/-0 (2 lines); hunks: -30,6 +30,7; -89,6 +90,7。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` added +2640/-0 (2640 lines)
  - `tensorrt_llm/_torch/configs/kimi_linear.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: KimiLinearConfig, __init__, attribute, is_mla
  - `tensorrt_llm/_torch/configs/__init__.py` modified +8/-0 (8 lines); hunks: -23,6 +23,7; -54,6 +55,12 @@ def _register_custom_configs_with_transformers() -> None:; symbols: _register_custom_configs_with_transformers
  - `tensorrt_llm/_torch/models/__init__.py` modified +2/-0 (2 lines); hunks: -30,6 +30,7; -89,6 +90,7
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` added +723/-0 (723 lines); hunks: -0,0 +1,723; symbols: _meta_safe_cast_dtype, _cast, _MetaSafeFusedRMSNormGated, reset_parameters
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/configs/kimi_linear.py
@@ -0,0 +1,175 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""In-tree config for Kimi K3 ("kimi_linear") text checkpoints.
+Mirrors the checkpoint-shipped ``configuration_kimi_k3.KimiLinearConfig`` so
+TRT-LLM can parse Kimi K3 checkpoints without ``trust_remote_code`` for the
+config. The top-level Kimi K3 checkpoints use a composite VLM config
diff -- tensorrt_llm/_torch/configs/__init__.py
@@ -23,6 +23,7 @@
+from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
@@ -54,6 +55,12 @@ def _register_custom_configs_with_transformers() -> None:
+        # Kimi K3 text config ("kimi_linear"). The composite "kimi_k3"
+        # model_type is flattened to the text config by
+        # pyexecutor.config_utils.load_pretrained_config; registering the
+        # text config here lets AutoConfig / AutoTokenizer resolve
diff -- tensorrt_llm/_torch/models/__init__.py
@@ -30,6 +30,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` added +2640/-0; `tensorrt_llm/_torch/configs/kimi_linear.py` added +175/-0; `tensorrt_llm/_torch/configs/__init__.py` modified +8/-0; `tensorrt_llm/_torch/models/__init__.py` modified +2/-0; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` added +723/-0; `tensorrt_llm/_torch/modules/kimi_k3_attn_res/kimi_k3_attn_res.py` added +403/-0
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_state_parity.py` added +397/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modeling/test_kimi_kda_verify_parity.py`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_op.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17125 - [None][feat] Default Kimi K2.5 to KV cache manager V2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17125
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`；关联提交 `a9be9ecf23f3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 12 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +5/-0 (5 lines); hunks: -1517,6 +1517,11 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):; symbols: KimiK25ForConditionalGeneration, get_model_defaults, get_preferred_transceiver_runtime，涉及 `KimiK25ForConditionalGeneration, get_model_defaults, get_preferred_transceiver_runtime`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +5/-0 (5 lines); hunks: -1517,6 +1517,11 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):; symbols: KimiK25ForConditionalGeneration, get_model_defaults, get_preferred_transceiver_runtime
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -1517,6 +1517,11 @@ class KimiK25ForConditionalGeneration(PreTrainedModel):
+    @classmethod
+    def get_model_defaults(cls, llm_args: Any) -> dict:
+        """Use the C++ KV cache manager V2 by default."""
+        return {"kv_cache_config": {"use_kv_cache_manager_v2": True}}
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17332 - [TRTLLM-14813][test] Port Kimi K3 unit tests and wire GB300 L0 stages

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17332
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`；关联提交 `2c96f9424a6c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1130/-3，可读 patch 1186 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: _has_supported_gpu, _make_attention_pair, _make_cache, _assert_close，涉及 `_has_supported_gpu, _make_attention_pair, _make_cache`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` added +401/-0 (401 lines); hunks: -0,0 +1,401; symbols: _has_supported_gpu, _make_attention_pair, _make_cache, _assert_close
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py
@@ -0,0 +1,401 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Parity tests for the optimized Kimi K3 KDA decode op."""
+import copy
+import pytest
+import torch
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` added +401/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_gb300_multi_gpus.yml`, `tests/unittest/_torch/executor/test_mamba_cache_manager.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`, `tests/unittest/_torch/modules/moe/test_kimi_k3_mlp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17327 - [TRTLLM-14814][feat] Kimi K3 serving parsers, chat template, and speculative decoding (suffix automaton + DFlash scaffold)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17327
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/README.md`, `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/integration/defs/test_kimi_k3_specdec.py` 等 7 个文件；关联提交 `937bacc2ab87`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+4066/-29，可读 patch 4431 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _unescape_attr, _parse_attrs, KimiK3ToolParser, __init__，涉及 `_unescape_attr, _parse_attrs, KimiK3ToolParser`；`tests/integration/defs/kimi_k3_sa_harness.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: _truncated_checkpoint, _graphs_enabled, _build_llm, _parity_prompts，涉及 `_truncated_checkpoint, _graphs_enabled, _build_llm`；`tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` added +494/-0 (494 lines); hunks: -0,0 +1,494; symbols: _RefVanillaMarkov, __init__, compute_step_bias, sample_block_tokens，涉及 `_RefVanillaMarkov, __init__, compute_step_bias`；`tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: _load_generator, test_even_spacing_matches_k27_reference, test_tensor_plan_matches_k27_schema, test_even_spacing_matches_real_k3_drafter，涉及 `_load_generator, test_even_spacing_matches_k27_reference, test_tensor_plan_matches_k27_schema`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` added +201/-0 (201 lines); hunks: -0,0 +1,201; symbols: _unescape_attr, _parse_attrs, KimiK3ToolParser, __init__
  - `tests/integration/defs/kimi_k3_sa_harness.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: _truncated_checkpoint, _graphs_enabled, _build_llm, _parity_prompts
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` added +494/-0 (494 lines); hunks: -0,0 +1,494; symbols: _RefVanillaMarkov, __init__, compute_step_bias, sample_block_tokens
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` added +344/-0 (344 lines); hunks: -0,0 +1,344; symbols: _load_generator, test_even_spacing_matches_k27_reference, test_tensor_plan_matches_k27_schema, test_even_spacing_matches_real_k3_drafter
  - `tests/integration/defs/test_kimi_k3_specdec.py` added +95/-0 (95 lines); hunks: -0,0 +1,95; symbols: _find_checkpoint, test_kimi_k3_sa_specdec_logits_parity, test_kimi_k3_disagg_parity_selftest
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -0,0 +1,201 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Tool-call parser for the Kimi K3 XTML output format.
+K3 emits tool calls as an XTML tag stream built from the special tokens
+``<|open|>`` / ``<|close|>`` / ``<|sep|>`` with plain-text tag headers
+(authoritative rendering: the checkpoint's ``encoding_k3.py``)::
diff -- tests/integration/defs/kimi_k3_sa_harness.py
@@ -0,0 +1,558 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi K3 SA spec-dec / sanity test harness via the LLM API.
+Runs greedy prompts through the standard TRT-LLM PyTorch backend and
+asserts the outputs contain expected content, optionally with SA
+(suffix-automaton) speculative decoding and parity checking against a
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py
@@ -0,0 +1,494 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` added +201/-0
  - tests: `tests/integration/defs/kimi_k3_sa_harness.py` added +558/-0; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` added +494/-0; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` added +344/-0; `tests/integration/defs/test_kimi_k3_specdec.py` added +95/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +0/-2; `examples/kimi_k3/README.md` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/integration/defs/test_kimi_k3_specdec.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dflash_accept_stats.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17333 - [TRTLLM-14813][doc] Add Kimi K3 examples and deployment guide

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17333
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/README.md`, `examples/kimi_k3/eval_extra_llm_options.yaml`, `examples/kimi_k3/eval_extra_llm_options_reuse.yaml`, `examples/kimi_k3/perf_sweep/acc_sweep.sbatch` 等 11 个文件；关联提交 `d7053e55a7f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1781/-0，可读 patch 1806 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` added +361/-0 (361 lines); hunks: -0,0 +1,361；`examples/kimi_k3/perf_sweep/perf_sweep.sbatch` added +264/-0 (264 lines); hunks: -0,0 +1,264；`examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch` added +233/-0 (233 lines); hunks: -0,0 +1,233；`examples/kimi_k3/README.md` added +196/-0 (196 lines); hunks: -0,0 +1,196。
- 代码 diff 细节:
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` added +361/-0 (361 lines); hunks: -0,0 +1,361
  - `examples/kimi_k3/perf_sweep/perf_sweep.sbatch` added +264/-0 (264 lines); hunks: -0,0 +1,264
  - `examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch` added +233/-0 (233 lines); hunks: -0,0 +1,233
  - `examples/kimi_k3/README.md` added +196/-0 (196 lines); hunks: -0,0 +1,196
  - `examples/kimi_k3/perf_sweep/acc_sweep.sbatch` added +177/-0 (177 lines); hunks: -0,0 +1,177
- 关键代码摘录:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -0,0 +1,361 @@
+# Deployment Guide for Kimi K3 on TensorRT LLM - Blackwell
+## Introduction
+This deployment guide provides step-by-step instructions for running the Kimi K3 model using TensorRT LLM on NVIDIA Blackwell GPUs. The deployment configurations and results in th
+Kimi K3 is a large hybrid Mixture-of-Experts (MoE) model. Its 93 decoder layers interleave two attention families: most layers use Kimi Delta Attention (KDA), a linear-attention m
+This guide uses Slurm and the `trtllm-llmapi-launch` multi-node launcher. The configuration walkthrough focuses on the **DEP16** high-throughput deployment: attention runs data-pa
+## Prerequisites
diff -- examples/kimi_k3/perf_sweep/perf_sweep.sbatch
@@ -0,0 +1,264 @@
+#!/bin/bash
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Kimi K3 serving perf sweep (8K-in/1K-out): one trtllm-serve launch
+# per job, all requested concurrencies measured against it.
diff -- examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch
@@ -0,0 +1,233 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` added +361/-0; `examples/kimi_k3/perf_sweep/perf_sweep.sbatch` added +264/-0; `examples/kimi_k3/run_serving_benchmark_kimi_k3.sbatch` added +233/-0; `examples/kimi_k3/README.md` added +196/-0; `examples/kimi_k3/perf_sweep/acc_sweep.sbatch` added +177/-0; `examples/kimi_k3/quick_start_kimi_k3.sbatch` added +116/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/attention/sparse/dsa/test_req_idx_per_token.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17334 - [TRTLLM-14815][feat] Enable disaggregated serving for Kimi K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17334
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`, `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml`, `examples/kimi_k3/disagg/ctx_config.yaml`, `examples/kimi_k3/disagg/disagg_proxy_config.yaml` 等 7 个文件；关联提交 `4d02d80eaa90`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+2666/-85，可读 patch 3164 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/kimi_k3_disagg_parity.py` added +792/-0 (792 lines); hunks: -0,0 +1,792; symbols: _http_json, _served_model, Endpoint, __init__，涉及 `_http_json, _served_model, Endpoint`；`examples/kimi_k3/disagg/README.md` added +165/-0 (165 lines); hunks: -0,0 +1,165；`examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` added +136/-0 (136 lines); hunks: -0,0 +1,136；`examples/kimi_k3/disagg/ctx_config.yaml` added +67/-0 (67 lines); hunks: -0,0 +1,67。
- 代码 diff 细节:
  - `tests/integration/defs/kimi_k3_disagg_parity.py` added +792/-0 (792 lines); hunks: -0,0 +1,792; symbols: _http_json, _served_model, Endpoint, __init__
  - `examples/kimi_k3/disagg/README.md` added +165/-0 (165 lines); hunks: -0,0 +1,165
  - `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` added +136/-0 (136 lines); hunks: -0,0 +1,136
  - `examples/kimi_k3/disagg/ctx_config.yaml` added +67/-0 (67 lines); hunks: -0,0 +1,67
  - `examples/kimi_k3/disagg/gen_config_no_sa.yaml` added +50/-0 (50 lines); hunks: -0,0 +1,50
- 关键代码摘录:

```diff
diff -- tests/integration/defs/kimi_k3_disagg_parity.py
@@ -0,0 +1,792 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi K3 two-endpoint parity harness (aggregated vs disaggregated).
+Compares a REFERENCE deployment against a CANDIDATE deployment through
+their OpenAI-compatible ``/v1/completions`` endpoints and produces a
+parity report:
diff -- examples/kimi_k3/disagg/README.md
@@ -0,0 +1,165 @@
+# Kimi K3 disaggregated serving (ctx/gen split)
+Configuration pair + deployment wiring for running Kimi K3 with separate
+context (prefill) and generation (decode) servers. Status: **validated
+end-to-end on hardware** (GB300 NVL72, 1 ctx + 1 gen, DEP16 both sides,
+GSM8K accuracy parity with aggregated serving) — see the caveats section
+for constraints.
diff -- examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml
@@ -0,0 +1,136 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/kimi_k3_disagg_parity.py` added +792/-0
  - docs: `examples/kimi_k3/disagg/README.md` added +165/-0; `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` added +136/-0; `examples/kimi_k3/disagg/ctx_config.yaml` added +67/-0; `examples/kimi_k3/disagg/gen_config_no_sa.yaml` added +50/-0; `examples/kimi_k3/disagg/disagg_proxy_config.yaml` added +23/-0; `examples/kimi_k3/README.md` modified +0/-1
  - runtime: `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +129/-0
- 验证与风险: diff 自带测试面 `examples/disaggregated/slurm/cache_transceiver_test/configs/kda_payload_kimi_k3.yaml`, `examples/disaggregated/slurm/cache_transceiver_test/run_cache_transceiver_test.py`, `tests/integration/defs/disaggregated/test_configs/disagg_config_overlap_transceiver_runtime_python_bounce.yaml`, `tests/integration/defs/kimi_k3_disagg_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17413 - [TRTLLM-15177][chore] Kimi K3 post-merge cleanup: config/import/test hygiene + L0 wiring

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17413
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `f949d3b8924e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+205/-184，可读 patch 655 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +100/-79 (179 lines); hunks: -74,10 +74,14; -95,7 +99,7; symbols: forward, _swap_linear_to_fp8_weight_read, _convert_moe_mlps_to_fp8_weight_read, _swap，涉及 `forward, _swap_linear_to_fp8_weight_read, _convert_moe_mlps_to_fp8_weight_read`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +100/-79 (179 lines); hunks: -74,10 +74,14; -95,7 +99,7; symbols: forward, _swap_linear_to_fp8_weight_read, _convert_moe_mlps_to_fp8_weight_read, _swap
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -74,10 +74,14 @@
+import gc
+import json
-from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
+from contextlib import ExitStack
+from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
+from safetensors import safe_open
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +100/-79
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modeling/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modules/moe/kimi_k3_ref_moe/_moe_kernels.py`, `tests/unittest/_torch/modules/moe/kimi_k3_ref_moe/_mxfp4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17421 - [None][fix] Kimi K3: eager CUDA-graph buffer allocation and prebuilt fused-verify constants

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17421
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `ae4520506f4d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+53/-24，可读 patch 131 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +49/-24 (73 lines); hunks: -986,8 +986,13 @@ def __init__(; -1056,7 +1061,7 @@ def _build_decode_kernel_constants(self) -> None:; symbols: __init__, finalize_decode_weights, _build_decode_kernel_constants, finalize_decode_weights_fp8，涉及 `__init__, finalize_decode_weights, _build_decode_kernel_constants`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +49/-24 (73 lines); hunks: -986,8 +986,13 @@ def __init__(; -1056,7 +1061,7 @@ def _build_decode_kernel_constants(self) -> None:; symbols: __init__, finalize_decode_weights, _build_decode_kernel_constants, finalize_decode_weights_fp8
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -986,8 +986,13 @@ def __init__(
-        # per-section conv windows (lazily sized to the pool slot count).
+        # per-section conv windows. Sized once, on the first decode call,
+        # to the conv pool's slot count and never reallocated (see
+        # ``_forward_decode``).
+        # fp32 [dim, W] conv weights for the fused verify kernel, prebuilt
+        # by ``_build_mtp_conv_weights()`` at weight-load finalize time.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +49/-24
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_kda_fused_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17445 - [None][fix] Kimi K3 MLA: pass attn_output to MLA.forward_impl

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17445
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；关联提交 `4ec478deded5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-6，可读 patch 22 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-6 (13 lines); hunks: -228,14 +228,15 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-6 (13 lines); hunks: -228,14 +228,15 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -228,14 +228,15 @@ def forward(
-        attn_out = self.create_output(
-            hidden_states,
-            attn_metadata.num_contexts,
-        )
+        # _create_outputs() rather than create_output(): the base implementation
+        # takes a list so a sparse-attention backend can append its own buffers,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-6
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17446 - [TRTLLM-15215][fix] Kimi K3: make the FP8 weight-read master switch opt-in

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17446
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `c67879c43287`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+103/-4，可读 patch 129 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-4 (25 lines); hunks: -135,7 +135,9; -178,6 +180,23; symbols: _resolve_fp8_weight_read_gates, get_tensor，涉及 `_resolve_fp8_weight_read_gates, get_tensor`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-4 (25 lines); hunks: -135,7 +135,9; -178,6 +180,23; symbols: _resolve_fp8_weight_read_gates, get_tensor
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -135,7 +135,9 @@
-# lossy relative to BF16; set this to "0" to keep BF16.
+# lossy relative to BF16, so it is opt-in: set this to "1" to trade accuracy
+# for decode bandwidth. Default "0" keeps BF16, which is what the published
+# accuracy numbers are measured against.
@@ -178,6 +180,23 @@
+def _resolve_fp8_weight_read_gates() -> tuple[bool, bool, bool]:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-4
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_k3_fp8_weight_read_gates.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17456 - [None][doc] Note runtime-dependency requirement for the kimi_k3 Slurm container image

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17456
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`；关联提交 `6fb2f4fc996f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+17/-1，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/README.md` modified +17/-1 (18 lines); hunks: -32,7 +32,23 @@ other GPU architectures may be added in a future release.。
- 代码 diff 细节:
  - `examples/kimi_k3/README.md` modified +17/-1 (18 lines); hunks: -32,7 +32,23 @@ other GPU architectures may be added in a future release.
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/README.md
@@ -32,7 +32,23 @@ other GPU architectures may be added in a future release.
-  image.
+  image. The image passed as `--image` below must already provide
+  TensorRT-LLM's runtime dependencies, that is, a release-style TensorRT-LLM
+  container; a build or devel image without them does not work. The Slurm
+  scripts start a fresh container from that image. They mount the
+  repository, including `.venv-3.12`, and the checkpoint, so packages installed in
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/README.md` modified +17/-1
- 验证与风险: 该 PR 主要落在文档/示例 `examples/kimi_k3/README.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #17455 - [TRTLLM-14814][chore] Add SA speculative-decoding eval config for Kimi K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17455
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`, `examples/kimi_k3/eval_extra_llm_options_sa.yaml`；关联提交 `e61a6e93c9f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+79/-4，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/eval_extra_llm_options_sa.yaml` added +41/-0 (41 lines); hunks: -0,0 +1,41；`examples/kimi_k3/README.md` modified +16/-1 (17 lines); hunks: -113,6 +113,21 @@ approximately:; -208,4 +223,4 @@ default cache manager.。
- 代码 diff 细节:
  - `examples/kimi_k3/eval_extra_llm_options_sa.yaml` added +41/-0 (41 lines); hunks: -0,0 +1,41
  - `examples/kimi_k3/README.md` modified +16/-1 (17 lines); hunks: -113,6 +113,21 @@ approximately:; -208,4 +223,4 @@ default cache manager.
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/eval_extra_llm_options_sa.yaml
@@ -0,0 +1,41 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Suffix-automaton (SA) speculative-decoding evaluation config. Identical
+# to eval_extra_llm_options.yaml except for the SA-specific keys, each
+# marked below: max_batch_size, cuda_graph_config.max_batch_size,
diff -- examples/kimi_k3/README.md
@@ -113,6 +113,21 @@ approximately:
+To evaluate with suffix-automaton (SA) speculative decoding, add `--sa`:
+'''bash
+sbatch examples/kimi_k3/run_gsm8k_kimi_k3.sbatch \
+    --model /path/to/kimi-k3-checkpoint \
+    --image /path/to/tensorrt-llm-container.sqsh \
+    --sa
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/eval_extra_llm_options_sa.yaml` added +41/-0; `examples/kimi_k3/README.md` modified +16/-1
- 验证与风险: 该 PR 主要落在文档/示例 `examples/kimi_k3/README.md`, `examples/kimi_k3/eval_extra_llm_options_sa.yaml`, `examples/kimi_k3/run_gsm8k_kimi_k3.sbatch`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #17479 - [TRTLLM-15264][doc] Kimi K3 disagg: stop recommending a UCX_TLS pin by default

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17479
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml`；关联提交 `fdbe8d5d0c9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+30/-24，可读 patch 89 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/disagg/README.md` modified +19/-16 (35 lines); hunks: -53,14 +53,12 @@ for constraints.; -103,9 +101,11 @@ python3 examples/disaggregated/slurm/benchmark/submit.py \；`examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` modified +11/-8 (19 lines); hunks: -57,13 +57,16 @@ environment:; -73,7 +76,7 @@ environment:。
- 代码 diff 细节:
  - `examples/kimi_k3/disagg/README.md` modified +19/-16 (35 lines); hunks: -53,14 +53,12 @@ for constraints.; -103,9 +101,11 @@ python3 examples/disaggregated/slurm/benchmark/submit.py \
  - `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` modified +11/-8 (19 lines); hunks: -57,13 +57,16 @@ environment:; -73,7 +76,7 @@ environment:
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/disagg/README.md
@@ -53,14 +53,12 @@ for constraints.
-Each K3 worker spans 16 GPUs (4 NVL72 nodes at 4 GPUs/node). Environment
-prerequisites for every worker shell (see caveats below for why):
-'''bash
-export UCX_TLS=tcp,self,sm,cuda_copy,cuda_ipc   # on clusters where verbs cannot
-                                                # initialize; a container-default
-                                                # UCX_TLS=tcp breaks V2 NIXL
diff -- examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml
@@ -57,13 +57,16 @@ environment:
-  # - On clusters where verbs UCX transports cannot initialize on the
-  #   compute nodes, UCX_TLS must be pinned — UCX_TLS=all can wedge
-  #   native NIXL init asymmetrically, leaving the surviving ranks hung
-  #   in the V2 setup MPI collectives. start_worker.sh clears
-  #   UCX_TLS (a container-provided UCX_TLS=tcp also breaks V2 NIXL VRAM
-  #   registration), so the pin is carried via TRTLLM_WORKER_UCX_TLS and
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/disagg/README.md` modified +19/-16; `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml` modified +11/-8
- 验证与风险: 该 PR 主要落在文档/示例 `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/benchmark_kimi_k3_dep16.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #17050 - [TRTLLM-14704][feat] Support multi-modal part of K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17050
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/README.md`, `examples/kimi_k3/perf_sweep/acc_sweep.sbatch`, `examples/kimi_k3/run_dspark_acceptance.sbatch`, `examples/kimi_k3/run_eval_kimi_k3.sbatch` 等 10 个文件；关联提交 `1f17e7cc3f48`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1746/-236，可读 patch 2245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` added +540/-0 (540 lines); hunks: -0,0 +1,540; symbols: K3PatchEmbed3d, __init__, forward, K3VisionMLP，涉及 `K3PatchEmbed3d, __init__, forward`；`tensorrt_llm/_torch/configs/kimi_k3.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: KimiK3VisionConfig, __init__, KimiK3Config，涉及 `KimiK3VisionConfig, __init__, KimiK3Config`；`tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +64/-17 (81 lines); hunks: -355,8 +355,28 @@ def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:; -694,6 +714,7 @@ def __init__(; symbols: _gelu_tanh, _get_vision_tp_mapping, _vision_requires_replication, __init__，涉及 `_gelu_tanh, _get_vision_tp_mapping, _vision_requires_replication`；`tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +6/-2 (8 lines); hunks: -2089,10 +2089,14 @@ def _materialize(value) -> torch.Tensor:; symbols: _materialize, KimiLinearForCausalLM, __init__，涉及 `_materialize, KimiLinearForCausalLM, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` added +540/-0 (540 lines); hunks: -0,0 +1,540; symbols: K3PatchEmbed3d, __init__, forward, K3VisionMLP
  - `tensorrt_llm/_torch/configs/kimi_k3.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: KimiK3VisionConfig, __init__, KimiK3Config
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +64/-17 (81 lines); hunks: -355,8 +355,28 @@ def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:; -694,6 +714,7 @@ def __init__(; symbols: _gelu_tanh, _get_vision_tp_mapping, _vision_requires_replication, __init__
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +6/-2 (8 lines); hunks: -2089,10 +2089,14 @@ def _materialize(value) -> torch.Tensor:; symbols: _materialize, KimiLinearForCausalLM, __init__
  - `examples/kimi_k3/run_eval_kimi_k3.sbatch` added +348/-0 (348 lines); hunks: -0,0 +1,348
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py
@@ -0,0 +1,540 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/configs/kimi_k3.py
@@ -0,0 +1,144 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""In-tree composite config for Kimi K3 ("kimi_k3") multimodal checkpoints.
+Mirrors the checkpoint-shipped ``configuration_kimi_k3.KimiK3Config`` /
+``KimiK3VisionConfig`` so TRT-LLM can parse the released Kimi K3 VLM checkpoint
+without ``trust_remote_code`` for the config. The composite ``kimi_k3`` config
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -355,8 +355,28 @@ def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` added +540/-0; `tensorrt_llm/_torch/configs/kimi_k3.py` added +144/-0; `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +64/-17; `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +6/-2
  - docs: `examples/kimi_k3/run_eval_kimi_k3.sbatch` added +348/-0; `examples/kimi_k3/run_dspark_acceptance.sbatch` added +189/-0; `examples/kimi_k3/README.md` modified +19/-21
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` added +151/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py`, `tests/unittest/others/test_lm_eval.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17311 - [None][perf] Fuse Kimi K3 KDA projections

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17311
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `a702ae903517`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+437/-137，可读 patch 873 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +260/-121 (381 lines); hunks: -108,6 +108,12; -165,14 +171,12; symbols: _convert_kda_projections_to_fp8_weight_read, KimiKDARuntime, __init__，涉及 `_convert_kda_projections_to_fp8_weight_read, KimiKDARuntime, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +260/-121 (381 lines); hunks: -108,6 +108,12; -165,14 +171,12; symbols: _convert_kda_projections_to_fp8_weight_read, KimiKDARuntime, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -108,6 +108,12 @@
+# Heuristic ported from SGLang's Blackwell cutoff:
+# https://github.com/sgl-project/sglang/blob/e84bbf68efb683c9e2eef4168c5198042544599d/python/sglang/srt/models/kimi_k3.py#L946-L954
+# It has not been tuned for TensorRT-LLM; benchmark and retune it for TRT-LLM's
+# projection kernels. Verify intentionally counts B * num_steps because those
+# flattened token rows form the projection GEMMs' M dimension.
+_KDA_BFA_MULTISTREAM_MAX_ROWS = 128
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +260/-121
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modeling/test_kimi_kda_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17624 - [TRTLLM-15284][feat] add Kimi K3 SiTU MegaMoE support

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17624
- 状态/时间: merged / 2026-08-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/eval_extra_llm_options.yaml`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `c63946966483`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+688/-68，可读 patch 1154 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +57/-10 (67 lines); hunks: -662,7 +662,7 @@ def _convert_mla_projections_to_fp8_weight_read(model: nn.Mo...; -706,7 +706,7 @@ def __init__(; symbols: _convert_mla_projections_to_fp8_weight_read, KimiK3MoERuntime, __init__，涉及 `_convert_mla_projections_to_fp8_weight_read, KimiK3MoERuntime, __init__`；`examples/kimi_k3/eval_extra_llm_options.yaml` modified +2/-0 (2 lines); hunks: -11,6 +11,8 @@ cuda_graph_config:。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +57/-10 (67 lines); hunks: -662,7 +662,7 @@ def _convert_mla_projections_to_fp8_weight_read(model: nn.Mo...; -706,7 +706,7 @@ def __init__(; symbols: _convert_mla_projections_to_fp8_weight_read, KimiK3MoERuntime, __init__
  - `examples/kimi_k3/eval_extra_llm_options.yaml` modified +2/-0 (2 lines); hunks: -11,6 +11,8 @@ cuda_graph_config:
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -662,7 +662,7 @@ def _convert_mla_projections_to_fp8_weight_read(model: nn.Module) -> int:
-    """Kimi K3 latent MoE block backed by ConfigurableMoE/TRTLLM-Gen."""
+    """Kimi K3 latent MoE block backed by ConfigurableMoE."""
@@ -706,7 +706,7 @@ def __init__(
-        self.routed_experts = create_moe(
+        routed_moe_kwargs = dict(
@@ -716,20 +716,38 @@ def __init__(
diff -- examples/kimi_k3/eval_extra_llm_options.yaml
@@ -11,6 +11,8 @@ cuda_graph_config:
+  # TRTLLM chunking bound. Kimi's MegaMoE path privately raises this to
+  # max_num_tokens * dp_size for per-rank SymmBuffer capacity.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +57/-10
  - docs: `examples/kimi_k3/eval_extra_llm_options.yaml` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modules/moe/test_kimi_k3_situ_moe.py`, `tests/unittest/_torch/modules/moe/test_moe_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17480 - [TRTLLM-15264][fix] Reject non-Python transceiver routes for Kimi K3 disaggregated serving

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17480
- 状态/时间: merged / 2026-08-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `55be7e53d345`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+94/-1，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +18/-1 (19 lines); hunks: -78,7 +78,7; -2144,6 +2144,23 @@ def get_model_defaults(cls, llm_args) -> dict:; symbols: get_model_defaults, get_preferred_transceiver_runtime，涉及 `get_model_defaults, get_preferred_transceiver_runtime`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +18/-1 (19 lines); hunks: -78,7 +78,7; -2144,6 +2144,23 @@ def get_model_defaults(cls, llm_args) -> dict:; symbols: get_model_defaults, get_preferred_transceiver_runtime
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -78,7 +78,7 @@
-from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple
+from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Set, Tuple
@@ -2144,6 +2144,23 @@ def get_model_defaults(cls, llm_args) -> dict:
+    @classmethod
+    def get_preferred_transceiver_runtime(
+        cls,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +18/-1
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/waives.txt`, `tests/unittest/_torch/executor/test_mamba_cache_manager.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17053 - [None][perf] Preallocate Kimi attention residual snapshots

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17053
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `e59fbf2bfd6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+29/-12，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +29/-12 (41 lines); hunks: -2281,26 +2281,30 @@ def forward(; -2312,7 +2316,7 @@ def forward(; symbols: forward, __init__，涉及 `forward, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +29/-12 (41 lines); hunks: -2281,26 +2281,30 @@ def forward(; -2312,7 +2316,7 @@ def forward(; symbols: forward, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -2281,26 +2281,30 @@ def forward(
+        num_snapshots: int,
-    ) -> Tuple[torch.Tensor, torch.Tensor]:
+    ) -> Tuple[torch.Tensor, int]:
-        Returns ``(prefix_sum, block_residual)`` with the snapshot stack in
-        kernel-native ``[K, M, H]`` layout; the running prefix sum is the
-        hidden state handed to the next layer.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +29/-12
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17312 - [None][refactor] Refactor Kimi K3 MLP

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17312
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `bef843ef979f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+730/-855，可读 patch 1944 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +241/-98 (339 lines); hunks: -50,8 +50,15; -76,6 +83,7; symbols: KimiK3MoEGate, __init__, compute_logits, routing_method，涉及 `KimiK3MoEGate, __init__, compute_logits`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +241/-98 (339 lines); hunks: -50,8 +50,15; -76,6 +83,7; symbols: KimiK3MoEGate, __init__, compute_logits, routing_method
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -50,8 +50,15 @@
-nonlinear/linear layers applied to the full sum). ``lm_head`` uses the stock
-``LMHead`` (vocab-sharded + gather), so logits are identical on all ranks.
+nonlinear/linear layers applied to the full sum). When attention DP is off,
+the shared experts use standard MLP TP over the model TP group: gate/up are
+column-sharded and down is row-sharded. Direct MoE-TP combines the shared
+hidden-width partial and routed latent partial into one all-reduce after the
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +241/-98
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modules/moe/kimi_k3_ref_moe/_moe_kernels.py`, `tests/unittest/_torch/modules/moe/kimi_k3_ref_moe/_mxfp4.py`, `tests/unittest/_torch/modules/moe/kimi_k3_ref_moe/kimi_k3_mlp_test_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17802 - [None][test] Add kimi k3 cases for multi-node disagg

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17802
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`；关联提交 `aede3825b7c4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+135/-0，可读 patch 150 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +130/-0 (130 lines); hunks: -0,0 +1,130。
- 代码 diff 细节:
  - `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +130/-0 (130 lines); hunks: -0,0 +1,130
- 关键代码摘录:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml
@@ -0,0 +1,130 @@
+metadata:
+  model_name: kimi_k3
+  precision: fp4
+  model_dir_name: Kimi-K3
+  supported_gpus:
+  - GB300
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +130/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/perf/_model_paths.py`, `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17861 - [None][test] Add back kimi k25 and deepseek v32 cases from qa side

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17861
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` 等 6 个文件；关联提交 `5a8462aef72e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+50/-7，可读 patch 211 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +7/-1 (8 lines); hunks: -35,7 +35,7 @@ environment:; -74,6 +74,9 @@ worker_config:；`tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -74,6 +74,8 @@ worker_config:; -99,5 +101,7 @@ worker_config:；`tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -72,6 +72,8 @@ worker_config:; -103,6 +105,8 @@ worker_config:；`tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -77,6 +77,7 @@ worker_config:; -107,6 +108,7 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +7/-1 (8 lines); hunks: -35,7 +35,7 @@ environment:; -74,6 +74,9 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -74,6 +74,8 @@ worker_config:; -99,5 +101,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0 (4 lines); hunks: -72,6 +72,8 @@ worker_config:; -103,6 +105,8 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -77,6 +77,7 @@ worker_config:; -107,6 +108,7 @@ worker_config:
  - `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -72,6 +72,7 @@ worker_config:; -103,6 +104,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml
@@ -35,7 +35,7 @@ environment:
-  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TRTLLM_ENABLE_PDL=1 ENROOT_ALLOW_DEV=yes
+  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TRTLLM_ENABLE_PDL=1 ENROOT_ALLOW_DEV=yes TRTLLM_KV_TRANSFER_NUM_THREADS=4
@@ -74,6 +74,9 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_cache_bounce_size_mb: 2048
+      kv_transfer_timeout_ms: 600000
diff -- tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml
@@ -74,6 +74,8 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_transfer_timeout_ms: 600000
@@ -99,5 +101,7 @@ worker_config:
+      transceiver_runtime: PYTHON
+      kv_transfer_timeout_ms: 600000
diff -- tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml
@@ -72,6 +72,8 @@ worker_config:
+      transceiver_runtime: PYTHON
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +7/-1; `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4096_ctx1_dep4_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +4/-0; `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf/disaggregated/gb200_kimi-k25-thinking-fp4_8k1k_con4_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf/disaggregated/gb300_kimi-k25-thinking-fp4_8k1k_con1024_ctx1_dep4_gen1_dep32_eplb416_mtp3_ccb-NIXL.yaml` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/qa/llm_perf_multinode.txt`, `tests/scripts/perf/disaggregated/gb200_deepseek-v32-fp4_32k4k_con1_ctx1_dep4_gen1_tep8_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_deepseek-v32-fp4_32k4k_con256_ctx1_dep4_gen1_dep32_eplb0_mtp3_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/gb200_deepseek-v32-fp4_32k4k_con256_ctx1_dep8_gen1_dep8_eplb0_mtp0_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17684 - [None][feat] Remove padding in Kimi K3 MLA module

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17684
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；关联提交 `4815338556cb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+82/-199，可读 patch 440 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +55/-187 (242 lines); hunks: -673,78 +673,6 @@ def _convert_kda_projections_to_fp8_weight_read(model: nn.M...; -2076,15 +2004,13 @@ def _output_gate_and_proj(; symbols: _convert_kda_projections_to_fp8_weight_read, _load_kimi_k3_mla_kv_b_proj, _convert_mla_projections_to_fp8_weight_read, _output_gate_and_proj，涉及 `_convert_kda_projections_to_fp8_weight_read, _load_kimi_k3_mla_kv_b_proj, _convert_mla_projections_to_fp8_weight_read`；`tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +14/-7 (21 lines); hunks: -13,13 +13,12; -158,15 +157,12 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +55/-187 (242 lines); hunks: -673,78 +673,6 @@ def _convert_kda_projections_to_fp8_weight_read(model: nn.M...; -2076,15 +2004,13 @@ def _output_gate_and_proj(; symbols: _convert_kda_projections_to_fp8_weight_read, _load_kimi_k3_mla_kv_b_proj, _convert_mla_projections_to_fp8_weight_read, _output_gate_and_proj
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +14/-7 (21 lines); hunks: -13,13 +13,12; -158,15 +157,12 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -673,78 +673,6 @@ def _convert_kda_projections_to_fp8_weight_read(model: nn.Module) -> int:
-@torch.no_grad()
-def _load_kimi_k3_mla_kv_b_proj(
-    mixer: nn.Module,
-    source: torch.Tensor,
-    *,
-    head_start: int,
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -13,13 +13,12 @@
-from torch import nn
-from ....models.modeling_utils import QuantConfig
+from ..linear import Linear, TensorParallelMode
@@ -158,15 +157,12 @@ def __init__(
-        quant_config: Optional[QuantConfig] = None,
+        model_config: ModelConfig,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +55/-187; `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +14/-7
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/attention_backend/fmha/cute_dsl_mla.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17939 - [TRTLLM-15465][feat] Support SA speculative decoding under disaggregated serving for Kimi K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17939
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`, `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/gen_config.yaml`；关联提交 `8325542983ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+177/-36，可读 patch 311 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/disagg/README.md` modified +40/-35 (75 lines); hunks: -11,7 +11,8 @@ for constraints.; -34,8 +35,8 @@ for constraints.；`examples/kimi_k3/disagg/gen_config.yaml` added +48/-0 (48 lines); hunks: -0,0 +1,48；`examples/kimi_k3/README.md` modified +1/-1 (2 lines); hunks: -221,4 +221,4 @@ decoding requires the default cache manager, which cannot re...。
- 代码 diff 细节:
  - `examples/kimi_k3/disagg/README.md` modified +40/-35 (75 lines); hunks: -11,7 +11,8 @@ for constraints.; -34,8 +35,8 @@ for constraints.
  - `examples/kimi_k3/disagg/gen_config.yaml` added +48/-0 (48 lines); hunks: -0,0 +1,48
  - `examples/kimi_k3/README.md` modified +1/-1 (2 lines); hunks: -221,4 +221,4 @@ decoding requires the default cache manager, which cannot re...
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/disagg/README.md
@@ -11,7 +11,8 @@ for constraints.
-| `gen_config_no_sa.yaml` | Generation-server options, no speculative decoding (CUDA graphs ON by default: GSM8K 96.89, 765/2138 tok/s @c64/c256 vs aggregated 643/1972; null `cuda
+| `gen_config.yaml` | Generation-server options WITH suffix-automaton (SA) speculative decoding (DEP16, eager) |
+| `gen_config_no_sa.yaml` | Generation-server options WITHOUT spec decode — use this first (CUDA graphs ON by default: GSM8K 96.89, 765/2138 tok/s @c64/c256 vs aggregated 643/1972
@@ -34,8 +35,8 @@ for constraints.
-  requirement) and on the gen server (keeps the smoke runs maximally
-  comparable across configurations).
diff -- examples/kimi_k3/disagg/gen_config.yaml
@@ -0,0 +1,48 @@
+# Kimi K3 disaggregated serving - GENERATION (decode) server extra LLM-API
+# options WITH suffix-automaton (SA) speculative decoding
+# (`trtllm-serve <model> --config gen_config.yaml`).
+#
+# DEP16 deployment (attention data-parallel + MoE EP dispatch/combine),
+# mirroring examples/kimi_k3/eval_extra_llm_options_sa.yaml: SA runs
diff -- examples/kimi_k3/README.md
@@ -221,4 +221,4 @@ decoding requires the default cache manager, which cannot reuse blocks.
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/disagg/README.md` modified +40/-35; `examples/kimi_k3/disagg/gen_config.yaml` added +48/-0; `examples/kimi_k3/README.md` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/disaggregated/test_configs/disagg_config_sa.yaml`, `tests/integration/defs/disaggregated/test_configs/disagg_config_sa_python.yaml`, `tests/integration/defs/disaggregated/test_disaggregated.py`, `tests/integration/test_lists/qa/llm_function_core.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17804 - [None][feat] Add Kimi K3 to layer-wise benchmarks

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17804
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `32dbd5b41cef`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+383/-17，可读 patch 666 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +32/-6 (38 lines); hunks: -549,6 +549,16 @@ def _swap_linear_to_fp8_weight_read(; -563,6 +573,8 @@ def _convert_moe_mlps_to_fp8_weight_read(; symbols: _swap_linear_to_fp8_weight_read, _has_weights, _convert_moe_mlps_to_fp8_weight_read, _convert_kda_projections_to_fp8_weight_read，涉及 `_swap_linear_to_fp8_weight_read, _has_weights, _convert_moe_mlps_to_fp8_weight_read`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +32/-6 (38 lines); hunks: -549,6 +549,16 @@ def _swap_linear_to_fp8_weight_read(; -563,6 +573,8 @@ def _convert_moe_mlps_to_fp8_weight_read(; symbols: _swap_linear_to_fp8_weight_read, _has_weights, _convert_moe_mlps_to_fp8_weight_read, _convert_kda_projections_to_fp8_weight_read
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -549,6 +549,16 @@ def _swap_linear_to_fp8_weight_read(
+def _has_weights(module: nn.Module) -> bool:
+    """False once ``modeling_utils.remove_weights()`` has stripped a module.
+    Post-load finalization walks every decoder layer, so it must skip layers
+    whose parameters were dropped — the layer-wise benchmarks keep only the
+    profiled slice resident.
+    """
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +32/-6
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/tools/test_layer_wise_benchmarks.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17846 - [TRTLLM-14818][test] Port Kimi K3 DFlash/DSpark eval helpers and KDA FP8 prefill test to main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17846
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/eval_extra_llm_options_dflash.yaml`, `examples/kimi_k3/make_synthetic_dflash_drafter.py`, `examples/kimi_k3/measure_dspark_acceptance.py`, `examples/kimi_k3/run_dspark_acceptance.sbatch`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`；关联提交 `d4b7b61e92a7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1029/-1，可读 patch 1048 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/make_synthetic_dflash_drafter.py` added +402/-0 (402 lines); hunks: -0,0 +1,402; symbols: even_target_layer_ids, validate_target_layer_ids, drafter_tensor_plan, drafter_config，涉及 `even_target_layer_ids, validate_target_layer_ids, drafter_tensor_plan`；`examples/kimi_k3/measure_dspark_acceptance.py` added +383/-0 (383 lines); hunks: -0,0 +1,383; symbols: parse_arguments, load_prompts, build_llm, _remove_warmup，涉及 `parse_arguments, load_prompts, build_llm`；`tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _Cfg, _Layer, __init__, _Model，涉及 `_Cfg, _Layer, __init__`；`examples/kimi_k3/eval_extra_llm_options_dflash.yaml` added +39/-0 (39 lines); hunks: -0,0 +1,39。
- 代码 diff 细节:
  - `examples/kimi_k3/make_synthetic_dflash_drafter.py` added +402/-0 (402 lines); hunks: -0,0 +1,402; symbols: even_target_layer_ids, validate_target_layer_ids, drafter_tensor_plan, drafter_config
  - `examples/kimi_k3/measure_dspark_acceptance.py` added +383/-0 (383 lines); hunks: -0,0 +1,383; symbols: parse_arguments, load_prompts, build_llm, _remove_warmup
  - `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` added +203/-0 (203 lines); hunks: -0,0 +1,203; symbols: _Cfg, _Layer, __init__, _Model
  - `examples/kimi_k3/eval_extra_llm_options_dflash.yaml` added +39/-0 (39 lines); hunks: -0,0 +1,39
  - `examples/kimi_k3/run_dspark_acceptance.sbatch` modified +1/-1 (2 lines); hunks: -167,7 +167,7 @@ if [[ "$SKIP_BASELINE" -eq 0 ]]; then
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/make_synthetic_dflash_drafter.py
@@ -0,0 +1,402 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Emit a synthetic (random-weight) Kimi K3 DFlash/DSpark drafter checkpoint.
+The real K3 drafter (training in progress) is a DSpark drafter — DeepSeek's
+DFlash follow-up (arXiv 2607.05147): a dense Qwen3-style parallel block
+backbone (q/k-norm attention, SiLU MLP) plus the DFlash pooling projection,
diff -- examples/kimi_k3/measure_dspark_acceptance.py
@@ -0,0 +1,383 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+r"""Kimi K3 DSpark acceptance / speedup readiness harness.
+Drives generation over a GSM8K prompt subset with the DSpark (DFlash)
+drafter and reports the weights-drop-day figures of merit:
+- AL: mean accepted tokens per target verify step (bonus token included),
diff -- tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py
@@ -0,0 +1,203 @@
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/make_synthetic_dflash_drafter.py` added +402/-0; `examples/kimi_k3/measure_dspark_acceptance.py` added +383/-0; `examples/kimi_k3/eval_extra_llm_options_dflash.yaml` added +39/-0; `examples/kimi_k3/run_dspark_acceptance.sbatch` modified +1/-1
  - tests: `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` added +203/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17865 - [None][feat] bring up Kimi K3 NVFP4 with CUTLASS and cuteDSL MegaMoE SiTU

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17865
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_gpqa.yaml`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe.yaml`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep8.yaml` 等 9 个文件；关联提交 `19573c81f30f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+2553/-125，可读 patch 3498 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +635/-38 (673 lines); hunks: -85,8 +85,20; -100,13 +112,14; symbols: _resolve_fp8_weight_read_gates, _resolve_kimi_situ_betas, quantize_weight, prepare_checkpoint_scale，涉及 `_resolve_fp8_weight_read_gates, _resolve_kimi_situ_betas, quantize_weight`；`tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +4/-0 (4 lines); hunks: -1733,6 +1733,10 @@ def load_weights(self, weights) -> None:; symbols: load_weights，涉及 `load_weights`；`examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml` added +52/-0 (52 lines); hunks: -0,0 +1,52；`examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml` added +48/-0 (48 lines); hunks: -0,0 +1,48。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +635/-38 (673 lines); hunks: -85,8 +85,20; -100,13 +112,14; symbols: _resolve_fp8_weight_read_gates, _resolve_kimi_situ_betas, quantize_weight, prepare_checkpoint_scale
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +4/-0 (4 lines); hunks: -1733,6 +1733,10 @@ def load_weights(self, weights) -> None:; symbols: load_weights
  - `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml` added +52/-0 (52 lines); hunks: -0,0 +1,52
  - `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml` added +48/-0 (48 lines); hunks: -0,0 +1,48
  - `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_gpqa.yaml` added +37/-0 (37 lines); hunks: -0,0 +1,37
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -85,8 +85,20 @@
+import threading
-from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Set, Tuple
+from typing import (
+    TYPE_CHECKING,
+    Any,
+    Callable,
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -1733,6 +1733,10 @@ def load_weights(self, weights) -> None:
+            checkpoint_dir = getattr(weights, "checkpoint_dir", None)
+            if checkpoint_dir is not None:
+                lm_weights.checkpoint_dir = checkpoint_dir
+            lm_weights.checkpoint_prefix = self._LANG_PREFIX
diff -- examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml
@@ -0,0 +1,52 @@
+# Kimi K3 NVFP4 on DEP16 for GPQA-Diamond, MegaMoE CuteDSL (4 nodes x 4 GPU).
+#
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +635/-38; `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +4/-0
  - docs: `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe_gpqa.yaml` added +52/-0; `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml` added +48/-0; `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_gpqa.yaml` added +37/-0; `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16_megamoe.yaml` added +37/-0; `examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +23/-8; `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep8.yaml` added +30/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b300.yml`, `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py`, `tests/unittest/_torch/models/checkpoints/hf/test_weight_loader.py`, `tests/unittest/_torch/modules/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17483 - [TRTLLM-15264][test] Kimi K3 disagg review fixups: KDA test geometry, gate docs, example cleanup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17483
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/disagg/README.md`, `examples/kimi_k3/disagg/ctx_config.yaml`；关联提交 `afe626dd5cd8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+262/-175，可读 patch 685 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/disagg/README.md` modified +17/-7 (24 lines); hunks: -20,11 +20,12 @@ for constraints.; -52,6 +53,15 @@ for constraints.；`examples/kimi_k3/disagg/ctx_config.yaml` modified +4/-2 (6 lines); hunks: -8,8 +8,10；`tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +12/-9 (21 lines); hunks: -363,12 +363,15 @@ def validate_peer_compatible(; -411,9 +414,9 @@ def _check_global(field: str, self_bytes: int, peer_bytes: i...; symbols: validate_peer_compatible, _check_global，涉及 `validate_peer_compatible, _check_global`；`tensorrt_llm/_torch/disaggregation/transceiver.py` modified +7/-1 (8 lines); hunks: -372,7 +372,13 @@ def _create_kv_slice(self, req: LlmRequest) -> KVSlice:; symbols: _create_kv_slice, _slice_num_bytes，涉及 `_create_kv_slice, _slice_num_bytes`。
- 代码 diff 细节:
  - `examples/kimi_k3/disagg/README.md` modified +17/-7 (24 lines); hunks: -20,11 +20,12 @@ for constraints.; -52,6 +53,15 @@ for constraints.
  - `examples/kimi_k3/disagg/ctx_config.yaml` modified +4/-2 (6 lines); hunks: -8,8 +8,10
  - `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +12/-9 (21 lines); hunks: -363,12 +363,15 @@ def validate_peer_compatible(; -411,9 +414,9 @@ def _check_global(field: str, self_bytes: int, peer_bytes: i...; symbols: validate_peer_compatible, _check_global
  - `tensorrt_llm/_torch/disaggregation/transceiver.py` modified +7/-1 (8 lines); hunks: -372,7 +372,13 @@ def _create_kv_slice(self, req: LlmRequest) -> KVSlice:; symbols: _create_kv_slice, _slice_num_bytes
  - `tensorrt_llm/_torch/disaggregation/native/bounce/config.py` modified +7/-0 (7 lines); hunks: -25,6 +25,13
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/disagg/README.md
@@ -20,11 +20,12 @@ for constraints.
-- **Matched ctx/gen parallelism (DEP16 = DEP16)** for now. Heterogeneous
-  ctx/gen TP with attention-DP *off* would silently corrupt memory for
-  K3's replicated KDA state and is rejected at peer registration — do
-  not deviate. Hetero DEP with attention-DP on both sides is believed
-  correct but unvalidated.
+- **Matched ctx/gen parallelism (DEP16 = DEP16)** for now: only this
diff -- examples/kimi_k3/disagg/ctx_config.yaml
@@ -8,8 +8,10 @@
-# Ctx/gen parallelism must match: heterogeneous ctx/gen TP is rejected
-# for K3's replicated KDA recurrent state.
+# Keep ctx/gen parallelism matched: heterogeneous ctx/gen TP passes
+# peer validation (the KDA recurrent state is head-sharded with
+# attention-DP off) but only matched DEP16=DEP16 is validated
+# end-to-end.
diff -- tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py
@@ -363,12 +363,15 @@ def validate_peer_compatible(
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/disagg/README.md` modified +17/-7; `examples/kimi_k3/disagg/ctx_config.yaml` modified +4/-2
  - runtime: `tensorrt_llm/_torch/disaggregation/native/mixers/ssm/peer.py` modified +12/-9; `tensorrt_llm/_torch/disaggregation/transceiver.py` modified +7/-1; `tensorrt_llm/_torch/disaggregation/native/bounce/config.py` modified +7/-0
- 验证与风险: diff 自带测试面 `examples/disaggregated/slurm/cache_transceiver_test/configs/kda_payload_kimi_k3.yaml`, `tests/unittest/disaggregated/test_kda_mamba_transfer.py`, `tests/unittest/disaggregated/test_mamba_transfer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17800 - [TRTLLM-15033][feat] Upstream Kimi K3 MLA decode backend selection to main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17800
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/README.md`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`；关联提交 `d32190761933`, `f51e32335aef`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+717/-25，可读 patch 1042 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +82/-1 (83 lines); hunks: -10,17 +10,90; -183,6 +256,7 @@ def __init__(; symbols: _select_mla_generation_backend, _kimi_k3_mla_decode_backend_policy, _meta_safe_cast_dtype, __init__，涉及 `_select_mla_generation_backend, _kimi_k3_mla_decode_backend_policy, _meta_safe_cast_dtype`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +82/-1 (83 lines); hunks: -10,17 +10,90; -183,6 +256,7 @@ def __init__(; symbols: _select_mla_generation_backend, _kimi_k3_mla_decode_backend_policy, _meta_safe_cast_dtype, __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -10,17 +10,90 @@
+import os
+from functools import partial
-from ...attention_backend import AttentionMetadata, TrtllmAttention
+from ....logger import logger
+from ....models.modeling_utils import QuantConfig
+from ...attention_backend import AttentionMetadata, TrtllmAttention, TrtllmAttentionMetadata
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +82/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/sysinfo/get_sysinfo.py`, `tests/unittest/_torch/attention/sparse/dsa/test_req_idx_per_token.py`, `tests/unittest/_torch/attention/test_fmha_page_index.py`, `tests/unittest/_torch/modules/test_kimi_k3_mla_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17999 - [None][fix] release Kimi K3 checkpoint mappings after loading

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17999
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `75b023cd1250`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+22/-9，可读 patch 61 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +5/-0 (5 lines); hunks: -2991,6 +2991,11 @@ def load_weights(self, weights: Dict[str, torch.Tensor])...; symbols: load_weights, _validate_checkpoint_keys，涉及 `load_weights, _validate_checkpoint_keys`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +5/-0 (5 lines); hunks: -2991,6 +2991,11 @@ def load_weights(self, weights: Dict[str, torch.Tensor])...; symbols: load_weights, _validate_checkpoint_keys
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -2991,6 +2991,11 @@ def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
+        device = next(self.parameters()).device
+        if device.type == "cuda":
+            # Lazy source mappings are load-scoped; finish nonblocking H2D
+            # work before the caller can release the weights container.
+            torch.cuda.synchronize(device)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17822 - [TRTLLM-15498][refactor] consolidate Kimi KDA production frontend

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17822
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/__init__.py`, `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` 等 12 个文件；关联提交 `88592cda9dfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1802/-1713，可读 patch 4235 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +28/-983 (1011 lines); hunks: -109,12 +109,13; -129,14 +130,6; symbols: _convert_kda_projections_to_fp8_weight_read, _routed_output, _kda_split_conv_sections, KimiKDARuntime，涉及 `_convert_kda_projections_to_fp8_weight_read, _routed_output, _kda_split_conv_sections`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +944/-577 (1521 lines); hunks: -1,83 +1,69; -86,162 +72,82 @@ def reset_parameters(self) -> None:; symbols: _meta_safe_cast_dtype, _cast, _MetaSafeFusedRMSNormGated，涉及 `_meta_safe_cast_dtype, _cast, _MetaSafeFusedRMSNormGated`；`tests/unittest/_torch/modules/kimi_kda/kimi_kda_test_utils.py` added +351/-0 (351 lines); hunks: -0,0 +1,351; symbols: get_production_prefill_kernel_path, get_production_decode_kernel_path, _meta_safe_cast_dtype, _cast，涉及 `get_production_prefill_kernel_path, get_production_decode_kernel_path, _meta_safe_cast_dtype`；`tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +202/-42 (244 lines); hunks: -2,12 +2,21; -25,7 +34,9 @@ def _has_supported_gpu() -> bool:; symbols: _has_supported_gpu, _make_attention_pair, _run_production_prefill，涉及 `_has_supported_gpu, _make_attention_pair, _run_production_prefill`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +28/-983 (1011 lines); hunks: -109,12 +109,13; -129,14 +130,6; symbols: _convert_kda_projections_to_fp8_weight_read, _routed_output, _kda_split_conv_sections, KimiKDARuntime
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +944/-577 (1521 lines); hunks: -1,83 +1,69; -86,162 +72,82 @@ def reset_parameters(self) -> None:; symbols: _meta_safe_cast_dtype, _cast, _MetaSafeFusedRMSNormGated
  - `tests/unittest/_torch/modules/kimi_kda/kimi_kda_test_utils.py` added +351/-0 (351 lines); hunks: -0,0 +1,351; symbols: get_production_prefill_kernel_path, get_production_decode_kernel_path, _meta_safe_cast_dtype, _cast
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +202/-42 (244 lines); hunks: -2,12 +2,21; -25,7 +34,9 @@ def _has_supported_gpu() -> bool:; symbols: _has_supported_gpu, _make_attention_pair, _run_production_prefill
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +160/-25 (185 lines); hunks: -3,17 +3,19; -36,7 +38,9 @@ def _has_supported_gpu() -> bool:; symbols: _has_supported_gpu, _make_attention_pair, _make_cache
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -109,12 +109,13 @@
-from ..distributed import AllReduce, AllReduceParams, AllReduceStrategy
+from ..distributed import AllReduce, AllReduceParams
+from ..modules.kimi_kda import KimiKDALinearAttention
@@ -129,14 +130,6 @@
-_KDA_INDEXED_STATE_POOL_ENABLED = os.environ.get("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "1") == "1"
-# Heuristic ported from SGLang's Blackwell cutoff:
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -1,83 +1,69 @@
-"""KimiKDALinearAttention — Kimi K3 linear-attention module for the PyTorch backend.
+"""Kimi K3 KDA production frontend for the TensorRT-LLM PyTorch executor.
-Structural mirror of the HF reference ``KimiDeltaAttention`` in
-``modeling_kimi.py``. Same parameter names, same layer shapes, same short
-convolution + FLA gating + FusedRMSNormGated output-gate stack. The
-delta-rule inner loop is routed through :mod:`_kda_kernels`, which selects
diff -- tests/unittest/_torch/modules/kimi_kda/kimi_kda_test_utils.py
@@ -0,0 +1,351 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +28/-983; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +944/-577
  - tests: `tests/unittest/_torch/modules/kimi_kda/kimi_kda_test_utils.py` added +351/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +202/-42; `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +160/-25; `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` modified +30/-29; `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` added +39/-0; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` renamed +15/-12
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_gb300_multi_gpus.yml`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17796 - [None][feat] Kimi K3: KDA-TP + MLA-DCP (helix) wiring

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17796
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；关联提交 `f1f9f00b0883`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+135/-9，可读 patch 270 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +112/-3 (115 lines); hunks: -148,6 +148,8; -2406,10 +2408,11 @@ class KimiMLARuntime(nn.Module):; symbols: KimiMLARuntime, __init__, forward，涉及 `KimiMLARuntime, __init__, forward`；`tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-3 (10 lines); hunks: -18,6 +18,7; -231,6 +232,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +112/-3 (115 lines); hunks: -148,6 +148,8; -2406,10 +2408,11 @@ class KimiMLARuntime(nn.Module):; symbols: KimiMLARuntime, __init__, forward
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-3 (10 lines); hunks: -18,6 +18,7; -231,6 +232,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -148,6 +148,8 @@
+    from ...llmapi.llm_args import DecodingBaseConfig
@@ -2406,10 +2408,11 @@ class KimiMLARuntime(nn.Module):
-        cfg,
+        cfg: "PretrainedConfig",
-    ):
+        mapping_with_cp: Optional[Mapping] = None,
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -18,6 +18,7 @@
+from ....mapping import Mapping
@@ -231,6 +232,7 @@ def __init__(
+        mapping_with_cp: Optional[Mapping] = None,
@@ -253,6 +255,7 @@ def __init__(
+            mapping_with_cp=mapping_with_cp,
@@ -266,14 +269,15 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +112/-3; `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +7/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `tensorrt_llm/_torch/pyexecutor/mamba_cache_manager.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17980 - [TRTLLM-15176][fix] Harden Kimi K3 tool-call parsing

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17980
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`；关联提交 `0a4861dcabd9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+600/-22，可读 patch 782 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +64/-10 (74 lines); hunks: -50,29 +50,43 @@ class KimiK3ToolParser(BaseToolParser):; -99,9 +113,8 @@ def _coerce_value(value: str, value_type: str) -> Any:; symbols: KimiK3ToolParser, __init__, _coerce_value, _parse_call_arguments，涉及 `KimiK3ToolParser, __init__, _coerce_value`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +64/-10 (74 lines); hunks: -50,29 +50,43 @@ class KimiK3ToolParser(BaseToolParser):; -99,9 +113,8 @@ def _coerce_value(value: str, value_type: str) -> Any:; symbols: KimiK3ToolParser, __init__, _coerce_value, _parse_call_arguments
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -50,29 +50,43 @@ class KimiK3ToolParser(BaseToolParser):
+    # Forced/named tool_choice has no grammar for XTML (no structural-tag
+    # support), so the model output still carries preamble + markup and the
+    # serving layer must extract instead of passing raw text through.
+    extracts_forced_tool_calls = True
+        # Set once a complete tools section has been emitted. A K3 tools
+        # section terminates the message, so anything streamed afterwards is
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +64/-10
- 验证与风险: diff 自带测试面 `tests/unittest/llmapi/apps/test_tool_parsers.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18059 - [None][fix] Kimi K3: bound MegaMoE expert-weight memory at EP8; drop the MoE TP/EP env overrides

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18059
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `3d4e91920bde`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+390/-102，可读 patch 628 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-24 (27 lines); hunks: -45,8 +45,7; -130,14 +129,6; symbols: _select_moe_tp_ep，涉及 `_select_moe_tp_ep`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-24 (27 lines); hunks: -45,8 +45,7; -130,14 +129,6; symbols: _select_moe_tp_ep
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -45,8 +45,7 @@
-``moe_expert_parallel_size`` explicitly (or the ``TLLM_K3_MOE_TP_SIZE`` /
-``TLLM_K3_MOE_EP_SIZE`` env overrides). Routing is computed replicated; the
+``moe_expert_parallel_size`` explicitly. Routing is computed replicated; the
@@ -130,14 +129,6 @@
-# Routed-expert MoE TP/EP split overrides (read per model init, not import).
-# Highest precedence; either one may be set alone, the other is derived from
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-24
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b300.yml`, `tests/unittest/_torch/modules/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17741 - [None][feat] k3 weight pipeline opt

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17741
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`；关联提交 `88f79692f938`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+332/-109，可读 patch 644 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +116/-77 (193 lines); hunks: -116,6 +116,7; -440,6 +441,74 @@ def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:; symbols: _gate_up_ckpt_keys, _shard_head_major_param, _helix_cp_v_b_shard, _load_trunk_params，涉及 `_gate_up_ckpt_keys, _shard_head_major_param, _helix_cp_v_b_shard`；`tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +147/-2 (149 lines); hunks: -1,6 +1,6; -9,7 +9,11; symbols: test_checkpoint_plan_preserves_external_attention_names, _trunk_parameters, _distinct, test_shard_kda_column_projection，涉及 `test_checkpoint_plan_preserves_external_attention_names, _trunk_parameters, _distinct`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +20/-26 (46 lines); hunks: -316,7 +316,7 @@ def forward(; -336,9 +336,9 @@ def forward(; symbols: forward, _has_kda_replay_caches，涉及 `forward, _has_kda_replay_caches`；`tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +15/-4 (19 lines); hunks: -64,6 +64,9 @@ def __init__(self, slots, dim3, w, h, v, k, t_max, device):; -140,10 +143,14 @@ def test_kda_fused_prefill_matches_separate_projections():; symbols: __init__, _decode_metadata, test_kda_fused_prefill_matches_separate_projections, test_kda_qkvg_multistream_decode_matches_separate_projections，涉及 `__init__, _decode_metadata, test_kda_fused_prefill_matches_separate_projections`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +116/-77 (193 lines); hunks: -116,6 +116,7; -440,6 +441,74 @@ def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:; symbols: _gate_up_ckpt_keys, _shard_head_major_param, _helix_cp_v_b_shard, _load_trunk_params
  - `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +147/-2 (149 lines); hunks: -1,6 +1,6; -9,7 +9,11; symbols: test_checkpoint_plan_preserves_external_attention_names, _trunk_parameters, _distinct, test_shard_kda_column_projection
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +20/-26 (46 lines); hunks: -316,7 +316,7 @@ def forward(; -336,9 +336,9 @@ def forward(; symbols: forward, _has_kda_replay_caches
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +15/-4 (19 lines); hunks: -64,6 +64,9 @@ def __init__(self, slots, dim3, w, h, v, k, t_max, device):; -140,10 +143,14 @@ def test_kda_fused_prefill_matches_separate_projections():; symbols: __init__, _decode_metadata, test_kda_fused_prefill_matches_separate_projections, test_kda_qkvg_multistream_decode_matches_separate_projections
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +2/-0 (2 lines); hunks: -147,6 +147,7 @@ def _conv_cache(section):; -156,6 +157,7 @@ def _make_seq_layer_cache(B):; symbols: _conv_cache, _make_seq_layer_cache
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -116,6 +116,7 @@
+from ..modules.linear import TensorParallelMode, load_weight_shard
@@ -440,6 +441,74 @@ def _gate_up_ckpt_keys(fused_key: str) -> Tuple[str, str]:
+def _shard_head_major_param(
+    name: str,
+    src: torch.Tensor,
+    param: torch.nn.Parameter,
diff -- tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py
@@ -1,6 +1,6 @@
-"""Checkpoint-name tests for the Kimi Linear model."""
+"""Checkpoint-name and weight-shard tests for the Kimi Linear model."""
@@ -9,7 +9,11 @@
-from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM  # noqa: E402
+from tensorrt_llm._torch.models.modeling_kimi_linear import (  # noqa: E402
+    KimiLinearForCausalLM,
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -316,7 +316,7 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +116/-77; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +20/-26
  - tests: `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +147/-2; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +15/-4; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17845 - [TRTLLM-14764][feat] trtllm-serve: Kimi K3 API compliance for the Kimi Vendor Verifier (KVV)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17845
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`；关联提交 `11d8ef198ce9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1132/-43，可读 patch 1515 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +99/-2 (101 lines); hunks: -28,6 +28,7; -42,6 +43,10 @@ def _unescape_attr(value: str) -> str:; symbols: _unescape_attr, _escape_attr, _parse_attrs, has_tool_call，涉及 `_unescape_attr, _escape_attr, _parse_attrs`；`tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-0 (3 lines); hunks: -443,6 +443,9 @@ class KimiK3InputProcessor(KimiK25InputProcessor):; symbols: KimiK3InputProcessor, KimiK3ForConditionalGeneration，涉及 `KimiK3InputProcessor, KimiK3ForConditionalGeneration`；`tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` added +572/-0 (572 lines); hunks: -0,0 +1,572; symbols: make_request, dynamic_system_msg, TestToolChoiceValidation, test_required_with_tools_accepted，涉及 `make_request, dynamic_system_msg, TestToolChoiceValidation`；`docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +10/-0 (10 lines); hunks: -210,6 +210,16 @@ These options are set within the YAML file passed to `trtll...。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +99/-2 (101 lines); hunks: -28,6 +28,7; -42,6 +43,10 @@ def _unescape_attr(value: str) -> str:; symbols: _unescape_attr, _escape_attr, _parse_attrs, has_tool_call
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-0 (3 lines); hunks: -443,6 +443,9 @@ class KimiK3InputProcessor(KimiK25InputProcessor):; symbols: KimiK3InputProcessor, KimiK3ForConditionalGeneration
  - `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` added +572/-0 (572 lines); hunks: -0,0 +1,572; symbols: make_request, dynamic_system_msg, TestToolChoiceValidation, test_required_with_tools_accepted
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +10/-0 (10 lines); hunks: -210,6 +210,16 @@ These options are set within the YAML file passed to `trtll...
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -28,6 +28,7 @@
+import os
@@ -42,6 +43,10 @@ def _unescape_attr(value: str) -> str:
+def _escape_attr(value: str) -> str:
+    return value.replace("&", "&amp;").replace('"', "&quot;")
@@ -96,15 +101,107 @@ def has_tool_call(self, text: str) -> bool:
-        # JSON-schema-driven structural-tag constrained decoding used for
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py
@@ -443,6 +443,9 @@ class KimiK3InputProcessor(KimiK25InputProcessor):
+        # K3's reference renderer concatenates content parts with no
+        # separator; the default "\n" join skews prompt-token parity.
+        placeholders_separator="",
diff -- tests/unittest/llmapi/apps/test_kimi_serve_extensions.py
@@ -0,0 +1,572 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +99/-2; `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-0
  - tests: `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` added +572/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +10/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_cpu.yml`, `tests/unittest/api_stability/references/trtllm_serve_api.yaml`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17870 - [TRTLLM-15498][perf] optimize Kimi KDA prefill convolution data flow

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17870
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`, `tests/unittest/_torch/modules/kimi_kda/kda_prefill_test_utils.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` 等 8 个文件；关联提交 `2dddac64810f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+610/-229，可读 patch 1468 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +217/-32 (249 lines); hunks: -2,17 +2,25; -34,39 +42,45 @@ def _has_supported_gpu() -> bool:; symbols: _has_supported_gpu, _make_attention_pair, _make_kda, _make_reference，涉及 `_has_supported_gpu, _make_attention_pair, _make_kda`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +101/-117 (218 lines); hunks: -10,7 +10,7; -27,10 +27,11; symbols: _cast, _kda_split_conv_sections, _kda_expand_fla_conv_cache, KimiKDALinearAttention，涉及 `_cast, _kda_split_conv_sections, _kda_expand_fla_conv_cache`；`tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +201/-7 (208 lines); hunks: -27,9 +27,10; -68,6 +69,202 @@ def is_kda_optimized_supported() -> bool:; symbols: is_kda_optimized_supported, _fused_kda_post_conv_kernel, fused_kda_post_conv, _copy_kda_replay_conv_window_kernel，涉及 `is_kda_optimized_supported, _fused_kda_post_conv_kernel, fused_kda_post_conv`；`tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +21/-10 (31 lines); hunks: -139,9 +139,9 @@ def _run_production_decode(; -165,9 +165,20 @@ def _run_production_decode(; symbols: _run_production_decode, test_optimized_decode_updates_indexed_recurrent_state_pool_in_place，涉及 `_run_production_decode, test_optimized_decode_updates_indexed_recurrent_state_pool_in_place`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +217/-32 (249 lines); hunks: -2,17 +2,25; -34,39 +42,45 @@ def _has_supported_gpu() -> bool:; symbols: _has_supported_gpu, _make_attention_pair, _make_kda, _make_reference
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +101/-117 (218 lines); hunks: -10,7 +10,7; -27,10 +27,11; symbols: _cast, _kda_split_conv_sections, _kda_expand_fla_conv_cache, KimiKDALinearAttention
  - `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +201/-7 (208 lines); hunks: -27,9 +27,10; -68,6 +69,202 @@ def is_kda_optimized_supported() -> bool:; symbols: is_kda_optimized_supported, _fused_kda_post_conv_kernel, fused_kda_post_conv, _copy_kda_replay_conv_window_kernel
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +21/-10 (31 lines); hunks: -139,9 +139,9 @@ def _run_production_decode(; -165,9 +165,20 @@ def _run_production_decode(; symbols: _run_production_decode, test_optimized_decode_updates_indexed_recurrent_state_pool_in_place
  - `tests/unittest/_torch/modules/kimi_kda/kda_prefill_test_utils.py` modified +9/-4 (13 lines); hunks: -3,6 +3,7; -26,6 +27,8 @@ def run_indexed_prefill(; symbols: run_indexed_prefill, run_fla_prefill
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py
@@ -2,17 +2,25 @@
+from collections.abc import Mapping
+from fla.modules import ShortConvolution  # noqa: E402
+from tensorrt_llm._torch.modules.kimi_kda._kda_kernels import (  # noqa: E402
+    copy_kda_replay_conv_window,
+    fused_kda_post_conv,
+)
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -10,7 +10,7 @@
-``[slots, 3D, W]`` bf16 pool and one delta-rule recurrent state in the
+``[slots, 3D, W - 1]`` bf16 pool and one delta-rule recurrent state in the
@@ -27,10 +27,11 @@
+from ..mamba.causal_conv1d import causal_conv1d_fn
-from ._kda_kernels import KDAKernelDispatch
+from ._kda_kernels import KDAKernelDispatch, fused_kda_post_conv
diff -- tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py
@@ -27,9 +27,10 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +217/-32; `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +21/-10; `tests/unittest/_torch/modules/kimi_kda/kda_prefill_test_utils.py` modified +9/-4; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +5/-6; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +4/-4; `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` modified +4/-1
  - runtime: `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +101/-117; `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +201/-7
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/executor/test_mamba_cache_manager.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`, `tests/unittest/_torch/modules/kimi_kda/kda_prefill_test_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18226 - [None][fix] Keep CuTe-DSL MLA decode for Kimi K3 H=96 speculative-verify batches

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18226
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；关联提交 `bd03d5ff32bc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+24/-14，可读 patch 70 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +11/-9 (20 lines); hunks: -77,19 +77,21 @@ def _kimi_k3_mla_decode_backend_policy(; symbols: _kimi_k3_mla_decode_backend_policy，涉及 `_kimi_k3_mla_decode_backend_policy`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +11/-9 (20 lines); hunks: -77,19 +77,21 @@ def _kimi_k3_mla_decode_backend_policy(; symbols: _kimi_k3_mla_decode_backend_policy
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -77,19 +77,21 @@ def _kimi_k3_mla_decode_backend_policy(
-    they fall back to TRTLLM-Gen. The H=96 path is the correctness exception:
-    TRTLLM-Gen may select a 64-head Q tile, which does not divide 96 and
-    produces an invalid configuration after K3's head padding was removed.
-    The CuTe-DSL kernel itself accepts multi-token queries, but K3's decode
-    tuning covers only the one-token-per-request regime, so generation-only
-    speculative verification also falls back.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +11/-9
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modules/test_kimi_k3_mla_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18164 - [TRTLLM-14705][fix] Kimi K3 B200 enablement: MLA decode dispatch fix, L0 wiring, docs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18164
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/README.md`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`；关联提交 `3d466dba8dcf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+197/-7，可读 patch 329 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +39/-3 (42 lines); hunks: -10,7 +10,15 @@ This guide uses Slurm and the `trtllm-llmapi-launch` multi-no...; -26,7 +34,7 @@ The checkpoint and the configuration file must live on a share...; symbols: per，涉及 `per`；`tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +33/-0 (33 lines); hunks: -61,6 +61,34 @@ def _select_mla_generation_backend(quant_config: Optional[Qua...; -298,6 +326,11 @@ def __init__(; symbols: _select_mla_generation_backend, _validate_mla_generation_backend, _kimi_k3_mla_decode_backend_policy, __init__，涉及 `_select_mla_generation_backend, _validate_mla_generation_backend, _kimi_k3_mla_decode_backend_policy`；`examples/kimi_k3/README.md` modified +24/-4 (28 lines); hunks: -5,8 +5,15 @@ start and configuration for GSM8K evaluation.; -27,12 +34,14 @@ other GPU architectures may be added in a future release.; symbols: per，涉及 `per`。
- 代码 diff 细节:
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +39/-3 (42 lines); hunks: -10,7 +10,15 @@ This guide uses Slurm and the `trtllm-llmapi-launch` multi-no...; -26,7 +34,7 @@ The checkpoint and the configuration file must live on a share...; symbols: per
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +33/-0 (33 lines); hunks: -61,6 +61,34 @@ def _select_mla_generation_backend(quant_config: Optional[Qua...; -298,6 +326,11 @@ def __init__(; symbols: _select_mla_generation_backend, _validate_mla_generation_backend, _kimi_k3_mla_decode_backend_policy, __init__
  - `examples/kimi_k3/README.md` modified +24/-4 (28 lines); hunks: -5,8 +5,15 @@ start and configuration for GSM8K evaluation.; -27,12 +34,14 @@ other GPU architectures may be added in a future release.; symbols: per
- 关键代码摘录:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -10,7 +10,15 @@ This guide uses Slurm and the `trtllm-llmapi-launch` multi-node launcher. The co
-* GPU: NVIDIA Blackwell GPUs. DEP16 and TEP16 use 16 GPUs; the TEP8 recipe uses 8 GPUs. These deployment recipes were validated on GB300 NVL GPUs. The repository's Slurm examples
+* GPU: NVIDIA Blackwell GPUs. DEP16 and TEP16 use 16 GPUs; the TEP8 recipe uses 8 GPUs. These deployment recipes were validated on GB300 NVL GPUs. The repository's Slurm examples
+  | Recipe | Attention layout | Per-rank weights | Requires |
+  | :-- | :-- | --: | :-- |
+  | DEP16 | attention-DP (replicated) | 210 GB | GB300-class per-GPU memory |
+  | TEP8 | attention-TP, EP8 | 213 GB | GB300-class per-GPU memory |
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -61,6 +61,34 @@ def _select_mla_generation_backend(quant_config: Optional[QuantConfig]) -> str:
+def _validate_mla_generation_backend(backend: str, num_heads: int) -> None:
+    """Fail fast when `backend` can never run at this per-rank head count.
+    FlashInfer's `trtllm_batch_decode_with_kv_cache_mla` rejects
+    `64 < num_heads_q < 128` for every batch shape, and the per-batch policy
+    never demotes away from an explicit `trtllm-gen` selection (the
+    FP8-KV-cache override or a `TLLM_K3_MLA_GEN_BACKEND=trtllm-gen` request).
diff -- examples/kimi_k3/README.md
@@ -5,8 +5,15 @@ start and configuration for GSM8K evaluation.
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +39/-3; `examples/kimi_k3/README.md` modified +24/-4
  - runtime: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +33/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_dgx_b200.yml`, `tests/unittest/_torch/modules/test_kimi_k3_mla_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17921 - [TRTLLM-15035][test] Wire Kimi K3 spec-dec and suffix-automaton tests into L0 CI

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17921
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/kimi_k3_disagg_parity.py`, `tests/integration/defs/test_kimi_k3_specdec.py`；关联提交 `0f94be2600b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+166/-167，可读 patch 718 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/test_kimi_k3_specdec.py` modified +50/-13 (63 lines); hunks: -10,10 +10,14; -38,13 +42,48 @@ def _find_checkpoint():; symbols: _find_checkpoint, _find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity, test_kimi_k3_disagg_parity_selftest，涉及 `_find_checkpoint, _find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity`；`tests/integration/defs/kimi_k3_disagg_parity.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7。
- 代码 diff 细节:
  - `tests/integration/defs/test_kimi_k3_specdec.py` modified +50/-13 (63 lines); hunks: -10,10 +10,14; -38,13 +42,48 @@ def _find_checkpoint():; symbols: _find_checkpoint, _find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity, test_kimi_k3_disagg_parity_selftest
  - `tests/integration/defs/kimi_k3_disagg_parity.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
- 关键代码摘录:

```diff
diff -- tests/integration/defs/test_kimi_k3_specdec.py
@@ -10,10 +10,14 @@
-<LLM_MODELS_ROOT>/Kimi-K3). Skips cleanly when the
-checkpoint is absent. The MoE backend defaults to VANILLA (the reference
-dequant path — the bit-parity oracle; slow but fine at 4 layers) so the
-test has no fused-kernel dependency and runs on any arch.
+<LLM_MODELS_ROOT>/Kimi-K3). Fails — deliberately does not skip — when the
+checkpoint is absent: the test is CI-listed (GB300 post-merge), and a
diff -- tests/integration/defs/kimi_k3_disagg_parity.py
@@ -39,7 +39,7 @@
-    # examples/kimi_k3/run_gsm8k_kimi_k3.sbatch, but served)
+    # examples/kimi_k3/run_eval_kimi_k3.sbatch, but served)
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/test_kimi_k3_specdec.py` modified +50/-13; `tests/integration/defs/kimi_k3_disagg_parity.py` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/kimi_k3_disagg_parity.py`, `tests/integration/defs/test_kimi_k3_specdec.py`, `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_cpu.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18064 - [TRTLLM-15498][perf] prepare Kimi K3 prefill metadata

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18064
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py`；关联提交 `42903f9a9496`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+173/-6，可读 patch 267 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-0 (3 lines); hunks: -112,6 +112,7; -1986,6 +1987,8 @@ class KimiLinearForCausalLM(SpecDecOneEngineForCausalLM[Ki...; symbols: KimiLinearForCausalLM, __init__，涉及 `KimiLinearForCausalLM, __init__`；`tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +1/-0 (1 lines); hunks: -458,6 +458,7 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalGe...; symbols: KimiK3ForConditionalGeneration, __init__，涉及 `KimiK3ForConditionalGeneration, __init__`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: _prepare_kda_chunk_indices, KimiK3MambaMetadata, __init__, prepare，涉及 `_prepare_kda_chunk_indices, KimiK3MambaMetadata, __init__`；`tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: _make_attention_metadata, test_k3_prepare_metadata_match_chunk_indices，涉及 `_make_attention_metadata, test_k3_prepare_metadata_match_chunk_indices`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-0 (3 lines); hunks: -112,6 +112,7; -1986,6 +1987,8 @@ class KimiLinearForCausalLM(SpecDecOneEngineForCausalLM[Ki...; symbols: KimiLinearForCausalLM, __init__
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +1/-0 (1 lines); hunks: -458,6 +458,7 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalGe...; symbols: KimiK3ForConditionalGeneration, __init__
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: _prepare_kda_chunk_indices, KimiK3MambaMetadata, __init__, prepare
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: _make_attention_metadata, test_k3_prepare_metadata_match_chunk_indices
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -112,6 +112,7 @@
+from ..modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
@@ -1986,6 +1987,8 @@ class KimiLinearForCausalLM(SpecDecOneEngineForCausalLM[KimiLinearModel, Any]):
+    mamba_metadata_cls = KimiK3MambaMetadata
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py
@@ -458,6 +458,7 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalGeneration):
+    mamba_metadata_cls = KimiLinearForCausalLM.mamba_metadata_cls
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py
@@ -0,0 +1,83 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi K3-specific recurrent-state metadata."""
+import torch
+from tensorrt_llm._torch.attention_backend.interface import AttentionMetadata
+from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
diff -- tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py
@@ -0,0 +1,56 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +3/-0; `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +1/-0; `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` added +83/-0
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` added +56/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18251 - [TRTLLM-15498][perf] optimize Kimi KDA decode data flow

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18251
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_kda/_kda_decode.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`；关联提交 `16881d4fa8ed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+356/-228，可读 patch 1098 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +84/-0 (84 lines); hunks: -468,6 +468,90 @@ def _make_direct_decode_args(; symbols: _make_direct_decode_args, test_decode_reads_row_strided_projection_slices, clone_args, _profile_decode_backend，涉及 `_make_direct_decode_args, test_decode_reads_row_strided_projection_slices, clone_args`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +19/-63 (82 lines); hunks: -194,9 +194,6 @@ def __init__(; -533,15 +530,12 @@ def forward_decode(; symbols: __init__, forward_decode, _project_qkvg，涉及 `__init__, forward_decode, _project_qkvg`；`tests/unittest/_torch/thop/parallel/test_kda_decode.py` modified +57/-24 (81 lines); hunks: -31,6 +31,9 @@ class KdaInputs:; -75,22 +78,32 @@ def _make_inputs(; symbols: KdaInputs, _make_inputs, make_conv_state, test_kda_decode_matches_fla，涉及 `KdaInputs, _make_inputs, make_conv_state`；`tensorrt_llm/_torch/modules/kimi_kda/_kda_decode.py` modified +24/-16 (40 lines); hunks: -33,6 +33,13 @@ def _require_cuda_fp32(name: str, tensor: torch.Tensor) -> None:; -159,19 +166,20 @@ def run_kda_decode_fusion_cuda(; symbols: _require_cuda_fp32, _as_token_rows, _dummy_tensor, run_kda_decode_fusion_cuda，涉及 `_require_cuda_fp32, _as_token_rows, _dummy_tensor`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +84/-0 (84 lines); hunks: -468,6 +468,90 @@ def _make_direct_decode_args(; symbols: _make_direct_decode_args, test_decode_reads_row_strided_projection_slices, clone_args, _profile_decode_backend
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +19/-63 (82 lines); hunks: -194,9 +194,6 @@ def __init__(; -533,15 +530,12 @@ def forward_decode(; symbols: __init__, forward_decode, _project_qkvg
  - `tests/unittest/_torch/thop/parallel/test_kda_decode.py` modified +57/-24 (81 lines); hunks: -31,6 +31,9 @@ class KdaInputs:; -75,22 +78,32 @@ def _make_inputs(; symbols: KdaInputs, _make_inputs, make_conv_state, test_kda_decode_matches_fla
  - `tensorrt_llm/_torch/modules/kimi_kda/_kda_decode.py` modified +24/-16 (40 lines); hunks: -33,6 +33,13 @@ def _require_cuda_fp32(name: str, tensor: torch.Tensor) -> None:; -159,19 +166,20 @@ def run_kda_decode_fusion_cuda(; symbols: _require_cuda_fp32, _as_token_rows, _dummy_tensor, run_kda_decode_fusion_cuda
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +9/-3 (12 lines); hunks: -196,13 +196,15 @@ def test_kda_prefill_matches_reference():; -243,8 +245,12 @@ def test_kda_qkvg_multistream_decode_matches_separate_proje...; symbols: test_kda_prefill_matches_reference, test_kda_qkvg_multistream_decode_matches_separate_projections, test_kda_decode_matches_reference
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py
@@ -468,6 +468,90 @@ def _make_direct_decode_args(
+@torch.no_grad()
+@pytest.mark.parametrize("num_heads", [2, 32], ids=["compact-heads", "many-heads"])
+def test_decode_reads_row_strided_projection_slices(num_heads: int) -> None:
+    """Fused-projection views match packed inputs with direct W-1 updates."""
+    torch.manual_seed(2)
+    batch_size = 5
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -194,9 +194,6 @@ def __init__(
-        # Persistent batch-row-dense staging for the fused decode kernel's
-        # W - 1 convolution windows. It is allocated once and never reallocated.
-        self._cs_dense: Optional[torch.Tensor] = None
@@ -533,15 +530,12 @@ def forward_decode(
-        * conv windows gathered and repacked into a persistent dense
-          per-section buffer;
diff -- tests/unittest/_torch/thop/parallel/test_kda_decode.py
@@ -31,6 +31,9 @@ class KdaInputs:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +84/-0; `tests/unittest/_torch/thop/parallel/test_kda_decode.py` modified +57/-24; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +9/-3
  - runtime: `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +19/-63; `tensorrt_llm/_torch/modules/kimi_kda/_kda_decode.py` modified +24/-16
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`, `tests/unittest/_torch/thop/parallel/test_kda_decode.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18491 - [None][test] Add coverage for KimiLinearForCausalLM._setup_helix_mappings and related paths

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18491
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py`；关联提交 `0c30590bbd8c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+276/-0，可读 patch 277 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` added +276/-0 (276 lines); hunks: -0,0 +1,276; symbols: _make_model_config, _make_cfg, _make_helix_mapping, _set_moe_attrs，涉及 `_make_model_config, _make_cfg, _make_helix_mapping`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` added +276/-0 (276 lines); hunks: -0,0 +1,276; symbols: _make_model_config, _make_cfg, _make_helix_mapping, _set_moe_attrs
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py
@@ -0,0 +1,276 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` added +276/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17816 - [None][feat] Kimi k3 Support bcg

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17816
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` 等 9 个文件；关联提交 `d773557c7557`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+338/-133，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +20/-13 (33 lines); hunks: -120,6 +120,7; -1067,6 +1068,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +226/-73 (299 lines); hunks: -19,6 +19,7; -27,6 +28,9; symbols: _kda_expand_fla_conv_cache, _extract_kda_extra_attrs, kda_core_inplace, KimiKDALinearAttention，涉及 `_kda_expand_fla_conv_cache, _extract_kda_extra_attrs, kda_core_inplace`；`tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` modified +30/-24 (54 lines); hunks: -141,29 +141,33 @@ def _hook(_module: nn.Module, _inputs: tuple, _output: obj...; -193,14 +197,16 @@ def _hook(_module: nn.Module, _inputs: tuple, _output: obj...; symbols: _hook，涉及 `_hook`；`tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +23/-8 (31 lines); hunks: -211,12 +211,16 @@ def tokens(scale=0.5):; -228,13 +232,24 @@ def tokens(scale=0.5):; symbols: tokens，涉及 `tokens`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +20/-13 (33 lines); hunks: -120,6 +120,7; -1067,6 +1068,7 @@ def __init__(; symbols: __init__
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +226/-73 (299 lines); hunks: -19,6 +19,7; -27,6 +28,9; symbols: _kda_expand_fla_conv_cache, _extract_kda_extra_attrs, kda_core_inplace, KimiKDALinearAttention
  - `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` modified +30/-24 (54 lines); hunks: -141,29 +141,33 @@ def _hook(_module: nn.Module, _inputs: tuple, _output: obj...; -193,14 +197,16 @@ def _hook(_module: nn.Module, _inputs: tuple, _output: obj...; symbols: _hook
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +23/-8 (31 lines); hunks: -211,12 +211,16 @@ def tokens(scale=0.5):; -228,13 +232,24 @@ def tokens(scale=0.5):; symbols: tokens
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +17/-3 (20 lines); hunks: -81,11 +81,12 @@ def forward_decode(hidden_states, conv_pool, ssm_pool, slot_...; -119,6 +120,7 @@ def _decode_metadata(layer_cache: SimpleNamespace, slot_indi...; symbols: forward_decode, _decode_metadata, _prefill_metadata, test_kda_verify_matches_sequential_decode
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -120,6 +120,7 @@
+from ..utils import AuxStreamType
@@ -1067,6 +1068,7 @@ def __init__(
+        moe_aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
@@ -1117,6 +1119,7 @@ def __init__(
+            aux_stream_dict=moe_aux_stream_dict,
@@ -1507,6 +1510,7 @@ def __init__(
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -19,6 +19,7 @@
+import weakref
@@ -27,6 +28,9 @@
+from ...model_config import ModelConfig
+from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
+from ...utils import get_model_extra_attrs
@@ -77,6 +81,34 @@ def _kda_expand_fla_conv_cache(conv_state: torch.Tensor) -> torch.Tensor:
diff -- tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py
@@ -141,29 +141,33 @@ def _hook(_module: nn.Module, _inputs: tuple, _output: object) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +20/-13; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +226/-73; `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +3/-4
  - tests: `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py` modified +30/-24; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +23/-8; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +17/-3; `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +15/-2; `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py` modified +2/-1
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_kda_fp8_packed_prefill.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_decode_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18643 - [None][perf] Give the K3 KDA prefill conv input its layout without a repack

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18643
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`；关联提交 `dec2efcf062d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+40/-20，可读 patch 90 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +40/-20 (60 lines); hunks: -28,6 +28,7; -384,6 +385,44 @@ def _sync_kda_replay_conv_window(self, layer_cache, slot_in...; symbols: _sync_kda_replay_conv_window, _project_packed_conv_input, forward_prefill，涉及 `_sync_kda_replay_conv_window, _project_packed_conv_input, forward_prefill`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +40/-20 (60 lines); hunks: -28,6 +28,7; -384,6 +385,44 @@ def _sync_kda_replay_conv_window(self, layer_cache, slot_in...; symbols: _sync_kda_replay_conv_window, _project_packed_conv_input, forward_prefill
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py
@@ -28,6 +28,7 @@
+from ..mamba.fuse_elementwise_ops import extract_transpose_prefill_slice
@@ -384,6 +385,44 @@ def _sync_kda_replay_conv_window(self, layer_cache, slot_indices, conv_pool) ->
+    def _project_packed_conv_input(
+        self, x: torch.Tensor, x2d: torch.Tensor
+    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
+        """Project the block input into the ``[3D, T]`` the convolution needs.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +40/-20
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18682 - [https://nvbugs/6707518][fix] Fix Kimi K3 spec dec test

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18682
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/integration/defs/test_kimi_k3_specdec.py`；关联提交 `709dd417f1fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+25/-9，可读 patch 71 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/kimi_k3_sa_harness.py` modified +18/-4 (22 lines); hunks: -46,7 +46,10; -295,7 +298,9 @@ def _dump_completions(path, completions, want_logprobs):; symbols: _dump_completions, main，涉及 `_dump_completions, main`；`tests/integration/defs/test_kimi_k3_specdec.py` modified +7/-5 (12 lines); hunks: -3,11 +3,13。
- 代码 diff 细节:
  - `tests/integration/defs/kimi_k3_sa_harness.py` modified +18/-4 (22 lines); hunks: -46,7 +46,10; -295,7 +298,9 @@ def _dump_completions(path, completions, want_logprobs):; symbols: _dump_completions, main
  - `tests/integration/defs/test_kimi_k3_specdec.py` modified +7/-5 (12 lines); hunks: -3,11 +3,13
- 关键代码摘录:

```diff
diff -- tests/integration/defs/kimi_k3_sa_harness.py
@@ -46,7 +46,10 @@
-                               check at divergence; truncated models)
+                               check at divergence; truncated models).
+                               Note that we have no log probs when spec
+                               dec is enabled (the sampler does not support it),
+                               so only the baseline side is scored for that case.
@@ -295,7 +298,9 @@ def _dump_completions(path, completions, want_logprobs):
diff -- tests/integration/defs/test_kimi_k3_specdec.py
@@ -3,11 +3,13 @@
-the first MLA layer) with SA spec dec and logits-parity checking: baseline
-and spec logprobs must agree along the shared output prefix (hard failure
-on drift — the state-bug signature), while non-tie divergences only warn
-(benign reduction-order rounding flips argmax on truncated-model noise
-logits; see the harness docstring).
+the first MLA layer) with SA spec dec and logits-parity checking.
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/kimi_k3_sa_harness.py` modified +18/-4; `tests/integration/defs/test_kimi_k3_specdec.py` modified +7/-5
- 验证与风险: diff 自带测试面 `tests/integration/defs/kimi_k3_sa_harness.py`, `tests/integration/defs/test_kimi_k3_specdec.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18294 - [None][feat] support Kimi K3 KDA replay with KV cache manager V2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18294
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` 等 6 个文件；关联提交 `4b9f3ae3de92`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+886/-24，可读 patch 1170 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +74/-0 (74 lines); hunks: -26,6 +26,7; -92,6 +93,79 @@ def forward_decode(hidden_states, conv_pool, ssm_pool, slot_i...; symbols: forward_decode, test_forward_uses_metadata_aligned_generation_state_indices, forward_prefill, forward_verify，涉及 `forward_decode, test_forward_uses_metadata_aligned_generation_state_indices, forward_prefill`；`tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` modified +48/-0 (48 lines); hunks: -54,3 +54,51 @@ def test_k3_prepare_metadata_match_chunk_indices() -> None:; symbols: test_k3_prepare_metadata_match_chunk_indices, test_k3_prepare_materializes_stable_aligned_generation_indices, KdaCacheManager, __init__，涉及 `test_k3_prepare_metadata_match_chunk_indices, test_k3_prepare_materializes_stable_aligned_generation_indices, KdaCacheManager`；`tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` modified +21/-0 (21 lines); hunks: -47,6 +47,13 @@ def __init__(self, max_batch_size: int, chunk_size: int, max_...; -56,6 +63,20 @@ def prepare(self, attn_metadata: AttentionMetadata) -> None:; symbols: __init__, prepare，涉及 `__init__, prepare`；`tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +18/-0 (18 lines); hunks: -534,6 +534,24 @@ def test_zero_accepted_hint_variant(B, H):; symbols: test_zero_accepted_hint_variant, test_misaligned_state_indices_rejected_after_aligned_warmup，涉及 `test_zero_accepted_hint_variant, test_misaligned_state_indices_rejected_after_aligned_warmup`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +74/-0 (74 lines); hunks: -26,6 +26,7; -92,6 +93,79 @@ def forward_decode(hidden_states, conv_pool, ssm_pool, slot_i...; symbols: forward_decode, test_forward_uses_metadata_aligned_generation_state_indices, forward_prefill, forward_verify
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` modified +48/-0 (48 lines); hunks: -54,3 +54,51 @@ def test_k3_prepare_metadata_match_chunk_indices() -> None:; symbols: test_k3_prepare_metadata_match_chunk_indices, test_k3_prepare_materializes_stable_aligned_generation_indices, KdaCacheManager, __init__
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` modified +21/-0 (21 lines); hunks: -47,6 +47,13 @@ def __init__(self, max_batch_size: int, chunk_size: int, max_...; -56,6 +63,20 @@ def prepare(self, attn_metadata: AttentionMetadata) -> None:; symbols: __init__, prepare
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +18/-0 (18 lines); hunks: -534,6 +534,24 @@ def test_zero_accepted_hint_variant(B, H):; symbols: test_zero_accepted_hint_variant, test_misaligned_state_indices_rejected_after_aligned_warmup
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +6/-5 (11 lines); hunks: -376,6 +376,9 @@ def _forward_impl(; -399,13 +402,11 @@ def _forward_impl(; symbols: _forward_impl
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py
@@ -26,6 +26,7 @@
+from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
@@ -92,6 +93,79 @@ def forward_decode(hidden_states, conv_pool, ssm_pool, slot_indices, *args, **kw
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
+def test_forward_uses_metadata_aligned_generation_state_indices(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
diff -- tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py
@@ -54,3 +54,51 @@ def test_k3_prepare_metadata_match_chunk_indices() -> None:
+def test_k3_prepare_materializes_stable_aligned_generation_indices() -> None:
+    class KdaCacheManager:
+        use_kda_replay_update = True
+        def __init__(self) -> None:
+            self.state_indices = torch.tensor([9, 4, 7], dtype=torch.int32, device="cuda")
+        def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> torch.Tensor:
diff -- tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py
@@ -47,6 +47,13 @@ def __init__(self, max_batch_size: int, chunk_size: int, max_num_tokens: int) ->
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py` modified +74/-0; `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py` modified +48/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +18/-0
  - runtime: `tensorrt_llm/_torch/modules/kimi_kda/kimi_k3_mamba_metadata.py` modified +21/-0; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +6/-5; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +2/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/executor/kv_cache/test_mamba_cache_manager.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_k3_mamba_metadata.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18699 - [None][test] add Kimi K3 feature matrix coverage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18699
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `5fa39642b9bc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+354/-163，可读 patch 693 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_kimi3.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: TestKimiK3, device, test_w4a16_mxfp4, _assert_checkpoint_routing，涉及 `TestKimiK3, device, test_w4a16_mxfp4`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_kimi3.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: TestKimiK3, device, test_w4a16_mxfp4, _assert_checkpoint_routing
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -0,0 +1,289 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` added +289/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/accuracy_core.py`, `tests/integration/defs/accuracy/test_glm52.py`, `tests/integration/defs/accuracy/test_kimi3.py`, `tests/integration/defs/accuracy/test_llm_api_pytorch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18709 - [None][fix] Kimi K3: admit every trtllm-gen SiTu quant format, not just MXFP4

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18709
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；关联提交 `3992241b737b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+106/-21，可读 patch 169 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +42/-20 (62 lines); hunks: -118,7 +118,7; -1133,25 +1133,9 @@ def __init__(; symbols: __init__, _resolve_routed_quant_config, _check_trtllm_situ_quant, _routed_moe_model_config，涉及 `__init__, _resolve_routed_quant_config, _check_trtllm_situ_quant`；`tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +51/-0 (51 lines); hunks: -610,6 +610,57 @@ def test_kimi_k3_moe_auto_backend_defaults_to_trtllm(archit...; symbols: test_kimi_k3_moe_auto_backend_defaults_to_trtllm, test_kimi_k3_trtllm_situ_admits_every_backend_supported_quant, test_kimi_k3_trtllm_situ_rejects_quant_without_fused_cubin，涉及 `test_kimi_k3_moe_auto_backend_defaults_to_trtllm, test_kimi_k3_trtllm_situ_admits_every_backend_supported_quant, test_kimi_k3_trtllm_situ_rejects_quant_without_fused_cubin`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +42/-20 (62 lines); hunks: -118,7 +118,7; -1133,25 +1133,9 @@ def __init__(; symbols: __init__, _resolve_routed_quant_config, _check_trtllm_situ_quant, _routed_moe_model_config
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +51/-0 (51 lines); hunks: -610,6 +610,57 @@ def test_kimi_k3_moe_auto_backend_defaults_to_trtllm(archit...; symbols: test_kimi_k3_moe_auto_backend_defaults_to_trtllm, test_kimi_k3_trtllm_situ_admits_every_backend_supported_quant, test_kimi_k3_trtllm_situ_rejects_quant_without_fused_cubin
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -118,7 +118,7 @@
-from ..moe.fused_moe import ConfigurableMoE, SiTuActivation, create_moe
+from ..moe.fused_moe import ConfigurableMoE, SiTuActivation, TRTLLMGenFusedMoE, create_moe
@@ -1133,25 +1133,9 @@ def __init__(
-        # trtllm-gen ships SiTu cubins for exactly one dtype combination
-        # (``Bmm_MxE4m3_MxE2m1MxE4m3`` = MXFP8 act x MXFP4 weight) and has no
-        # standalone SiTu activation kernel to fall back on, so a non-MXFP4
diff -- tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py
@@ -610,6 +610,57 @@ def test_kimi_k3_moe_auto_backend_defaults_to_trtllm(architecture):
+# ---------------------------------------------------------------------------
+# The K3 model layer and TRTLLMGenFusedMoE both have to know which routed-expert
+# formats trtllm-gen has a fused SiTu FC1 cubin for. They disagreed once: the
+# model's copy was written when MXFP4 was the only drop (#17865) and #17940 then
+# shipped the NVFP4 cubins and updated only the backend, so for a week an NVFP4
+# K3 checkpoint raised at construction on a path that the kernels supported.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +42/-20
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +51/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18728 - [None][fix] share Kimi auxiliary streams

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18728
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`, `tests/unittest/_torch/moe/test_kimi_k3_mlp.py`；关联提交 `eabb0c8a1513`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+106/-30，可读 patch 288 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-25 (47 lines); hunks: -1067,8 +1067,7 @@ def __init__(; -1119,7 +1118,7 @@ def __init__(; symbols: __init__, _routed_output，涉及 `__init__, _routed_output`；`tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: test_kimi_linear_model_builds_shared_aux_stream_registry, _FakeDecoderLayer, __init__，涉及 `test_kimi_linear_model_builds_shared_aux_stream_registry, _FakeDecoderLayer, __init__`；`tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +25/-5 (30 lines); hunks: -26,10 +26,21; -207,7 +218,6 @@ def test_kimi_k3_shared_expert_parallel_construction(; symbols: _make_aux_stream_dict, _UnfusedKimiMLP, test_kimi_k3_shared_expert_parallel_construction, __init__，涉及 `_make_aux_stream_dict, _UnfusedKimiMLP, test_kimi_k3_shared_expert_parallel_construction`；`tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +3/-0 (3 lines); hunks: -20,6 +20,7; -159,6 +160,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-25 (47 lines); hunks: -1067,8 +1067,7 @@ def __init__(; -1119,7 +1118,7 @@ def __init__(; symbols: __init__, _routed_output
  - `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: test_kimi_linear_model_builds_shared_aux_stream_registry, _FakeDecoderLayer, __init__
  - `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +25/-5 (30 lines); hunks: -26,10 +26,21; -207,7 +218,6 @@ def test_kimi_k3_shared_expert_parallel_construction(; symbols: _make_aux_stream_dict, _UnfusedKimiMLP, test_kimi_k3_shared_expert_parallel_construction, __init__
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +3/-0 (3 lines); hunks: -20,6 +20,7; -159,6 +160,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -1067,8 +1067,7 @@ def __init__(
-        aux_stream: Optional[torch.cuda.Stream] = None,
-        moe_aux_stream_dict: Optional[Dict[AuxStreamType, torch.cuda.Stream]] = None,
+        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
@@ -1119,7 +1118,7 @@ def __init__(
-            aux_stream_dict=moe_aux_stream_dict,
+            aux_stream_dict=aux_stream_dict,
diff -- tests/unittest/_torch/modeling/test_kimi_linear_modeling.py
@@ -0,0 +1,56 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import pytest
+import torch
+from torch import nn
+from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
diff -- tests/unittest/_torch/moe/test_kimi_k3_mlp.py
@@ -26,10 +26,21 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-25; `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +3/-0
  - tests: `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` added +56/-0; `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +25/-5
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`, `tests/unittest/_torch/moe/test_kimi_k3_mlp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19088 - [None][test] Supply auxiliary streams in Kimi K3 NVFP4 regression

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19088
- 状态/时间: merged / 2026-09-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；关联提交 `a3848cc0d8ec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-2，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-2 (9 lines); hunks: -49,7 +49,7; -633,7 +633,12 @@ def test_kimi_k3_trtllm_accepts_nvfp4_routed_experts():; symbols: test_kimi_k3_trtllm_accepts_nvfp4_routed_experts，涉及 `test_kimi_k3_trtllm_accepts_nvfp4_routed_experts`。
- 代码 diff 细节:
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-2 (9 lines); hunks: -49,7 +49,7; -633,7 +633,12 @@ def test_kimi_k3_trtllm_accepts_nvfp4_routed_experts():; symbols: test_kimi_k3_trtllm_accepts_nvfp4_routed_experts
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py
@@ -49,7 +49,7 @@
-from tensorrt_llm._torch.utils import ActType_TrtllmGen
+from tensorrt_llm._torch.utils import ActType_TrtllmGen, AuxStreamType
@@ -633,7 +633,12 @@ def test_kimi_k3_trtllm_accepts_nvfp4_routed_experts():
-    runtime = KimiK3MoERuntime(model_config, cfg, layer_idx=0)
+    runtime = KimiK3MoERuntime(
+        model_config,
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-2
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18461 - [TRTLLM-16020][test] Add Kimi K3 GSM8K accuracy tests to GB300 multi-node post-merge CI

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/18461
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `a494ef678a97`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+27/-1，可读 patch 60 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_kimi3.py` modified +7/-1 (8 lines); hunks: -54,7 +54,8 @@ class TestKimiK3(LlmapiAccuracyTestHarness):; -66,6 +67,11 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.Mon...; symbols: TestKimiK3, device, test_w4a16_mxfp4，涉及 `TestKimiK3, device, test_w4a16_mxfp4`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_kimi3.py` modified +7/-1 (8 lines); hunks: -54,7 +54,8 @@ class TestKimiK3(LlmapiAccuracyTestHarness):; -66,6 +67,11 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.Mon...; symbols: TestKimiK3, device, test_w4a16_mxfp4
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -54,7 +54,8 @@ class TestKimiK3(LlmapiAccuracyTestHarness):
-    # platform selection, not by this marker.
+    # platform selection and by the CI stage's gb300-only gpu wildcard,
+    # not by this marker.
@@ -66,6 +67,11 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
+        The baseline and sa modes run post-merge in the GB300 16-GPU 4-node CI
+        stage (test-db list l0_gb300_multi_nodes_node4_gpu16.yml); all four
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` modified +7/-1
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/test_kimi3.py`, `tests/integration/test_lists/test-db/l0_gb300_multi_nodes_node4_gpu16.yml`, `tests/integration/test_lists/waives.txt`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19084 - [https://nvbugs/6656598][tests] Deprecate K2 E2E test for K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19084
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `6882e320e8bc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+60/-1，可读 patch 91 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_kimi3.py` modified +50/-0 (50 lines); hunks: -34,6 +34,7; -154,6 +155,55 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.M...; symbols: test_w4a16_mxfp4, test_gpqa_diamond_w4a16_mxfp4, _assert_checkpoint_routing，涉及 `test_w4a16_mxfp4, test_gpqa_diamond_w4a16_mxfp4, _assert_checkpoint_routing`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_kimi3.py` modified +50/-0 (50 lines); hunks: -34,6 +34,7; -154,6 +155,55 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.M...; symbols: test_w4a16_mxfp4, test_gpqa_diamond_w4a16_mxfp4, _assert_checkpoint_routing
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -34,6 +34,7 @@
+    GPQADiamond,
@@ -154,6 +155,55 @@ def test_w4a16_mxfp4(self, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
+    @skip_pre_blackwell
+    @pytest.mark.skip_less_mpi_world_size(16)
+    @pytest.mark.skip_less_device_memory(200000)
+    def test_gpqa_diamond_w4a16_mxfp4(self) -> None:
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` modified +50/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/accuracy/references/gpqa_diamond.yaml`, `tests/integration/defs/accuracy/test_kimi3.py`, `tests/integration/test_lists/qa/llm_function_multinode.txt`, `tests/integration/test_lists/test-db/l0_gb300_multi_nodes_node4_gpu16.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19191 - [TRTLLM-16188][test] Add Kimi K3 short-context perf cases and fix stale disagg note

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19191
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`；关联提交 `166b51894fc4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+4/-1，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ The checkpoint and the configuration file must live on a share...。
- 代码 diff 细节:
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -39,7 +39,7 @@ The checkpoint and the configuration file must live on a share...
- 关键代码摘录:

```diff
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -39,7 +39,7 @@ The checkpoint and the configuration file must live on a shared filesystem visib
-* **Speculative decoding and disaggregated serving are not yet available** for Kimi K3; support is under development. See the "Current limitations" section of `examples/kimi_k3/RE
+* **Disaggregated serving and suffix-automaton speculative decoding are available.** Disaggregated serving is validated end-to-end on GB300 with matched DEP16 context/generation s
```

- 提取文件（未人工审阅）:
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/qa/llm_perf_core.yml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19277 - [None][fix] Make MoonViT replication helix-aware

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19277
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py`；关联提交 `34495fa8bf68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+25/-4，可读 patch 63 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2 (15 lines); hunks: -372,19 +372,30 @@ def _vision_requires_replication(model_config: ModelConfig...; symbols: _vision_requires_replication, _get_vision_tp_mapping，涉及 `_vision_requires_replication, _get_vision_tp_mapping`；`tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +12/-2 (14 lines); hunks: -84,10 +84,12 @@ def test_other_model_type_with_subconfigs(self):; -108,6 +110,14 @@ def test_k25_16_heads_under_tp8_shards(self):; symbols: test_other_model_type_with_subconfigs, _vision_model_config, test_k25_16_heads_under_tp8_shards, test_attention_dp_always_replicates，涉及 `test_other_model_type_with_subconfigs, _vision_model_config, test_k25_16_heads_under_tp8_shards`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2 (15 lines); hunks: -372,19 +372,30 @@ def _vision_requires_replication(model_config: ModelConfig...; symbols: _vision_requires_replication, _get_vision_tp_mapping
  - `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +12/-2 (14 lines); hunks: -84,10 +84,12 @@ def test_other_model_type_with_subconfigs(self):; -108,6 +110,14 @@ def test_k25_16_heads_under_tp8_shards(self):; symbols: test_other_model_type_with_subconfigs, _vision_model_config, test_k25_16_heads_under_tp8_shards, test_attention_dp_always_replicates
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -372,19 +372,30 @@ def _vision_requires_replication(model_config: ModelConfig, num_heads: int) -> b
+    # Helix carries its parallelism in cp with tp_size=1, so a tp-only test
+    # never trips; the tower has no context-parallel form, so any cp > 1
+    # must replicate.
+    if mapping.cp_size > 1:
+        return True
+    # Fold every parallel dimension (incl. helix cp) into pp so each rank
diff -- tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py
@@ -84,10 +84,12 @@ def test_other_model_type_with_subconfigs(self):
-def _vision_model_config(tp_size, enable_attention_dp):
+def _vision_model_config(tp_size, enable_attention_dp, cp_size=1):
-        mapping=SimpleNamespace(tp_size=tp_size, enable_attention_dp=enable_attention_dp)
+        mapping=SimpleNamespace(
+            tp_size=tp_size, enable_attention_dp=enable_attention_dp, cp_size=cp_size
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +12/-2
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19179 - [None][refactor] Clean up Kimi checkpoint FP8 attention loading

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19179
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/eval_extra_llm_options_nvfp4_dep16.yaml`, `examples/kimi_k3/perf_sweep/acc_sweep.sbatch`, `examples/kimi_k3/perf_sweep/perf_sweep.sbatch`, `examples/kimi_k3/run_eval_kimi_k3.sbatch` 等 16 个文件；关联提交 `347f5f172f37`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+1683/-962，可读 patch 3229 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +395/-509 (904 lines); hunks: -85,6 +85,7; -145,57 +146,15; symbols: KimiK3MoEGate, forward, _resolve_fp8_weight_read_gates, _resolve_kimi_situ_betas，涉及 `KimiK3MoEGate, forward, _resolve_fp8_weight_read_gates`；`tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +427/-1 (428 lines); hunks: -1,24 +1,37; -182,3 +195,416 @@ def test_helix_cp_v_b_shard_noop_without_cp():; symbols: test_checkpoint_plan_preserves_external_attention_names, _PlanHarness, _trunk_parameters, test_helix_cp_v_b_shard_noop_without_cp，涉及 `test_checkpoint_plan_preserves_external_attention_names, _PlanHarness, _trunk_parameters`；`tests/unittest/_torch/modeling/kimi_k3_mla_reference.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: KimiRMSNorm, __init__, forward, repeat_kv，涉及 `KimiRMSNorm, __init__, forward`；`tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _config, load_mla_checkpoint, _weights, test_checkpoint_loads_fp8_mla_values，涉及 `_config, load_mla_checkpoint, _weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +395/-509 (904 lines); hunks: -85,6 +85,7; -145,57 +146,15; symbols: KimiK3MoEGate, forward, _resolve_fp8_weight_read_gates, _resolve_kimi_situ_betas
  - `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +427/-1 (428 lines); hunks: -1,24 +1,37; -182,3 +195,416 @@ def test_helix_cp_v_b_shard_noop_without_cp():; symbols: test_checkpoint_plan_preserves_external_attention_names, _PlanHarness, _trunk_parameters, test_helix_cp_v_b_shard_noop_without_cp
  - `tests/unittest/_torch/modeling/kimi_k3_mla_reference.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: KimiRMSNorm, __init__, forward, repeat_kv
  - `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: _config, load_mla_checkpoint, _weights, test_checkpoint_loads_fp8_mla_values
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +0/-214 (214 lines); hunks: -122,14 +122,6 @@ def test_kimi_situ_betas_must_be_positive(situ_beta, situ_l...; -1876,212 +1868,6 @@ def test_nvfp4_streaming_drains_staging_per_expert():; symbols: test_kimi_situ_betas_must_be_positive, test_clear_checkpoint_fp8_pairs_releases_unconsumed_stashes, _init_block_weights, test_nvfp4_streaming_drains_staging_per_expert
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -85,6 +85,7 @@
+import weakref
@@ -145,57 +146,15 @@
+    ".self_attn.mixer.k_b_proj_trans_scale",
+    ".self_attn.mixer.v_b_proj_scale",
+    ".self_attn.mixer.k_b_proj_trans_dequant",
+    ".self_attn.mixer.v_b_proj_dequant",
diff -- tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py
@@ -1,24 +1,37 @@
-"""Checkpoint-name and weight-shard tests for the Kimi Linear model."""
+"""Checkpoint naming, weight sharding, and FP8 loading for the Kimi Linear model."""
+import copy
+from unittest.mock import patch
+from torch import nn
+from tensorrt_llm._torch.model_config import ModelConfig
diff -- tests/unittest/_torch/modeling/kimi_k3_mla_reference.py
@@ -0,0 +1,234 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +395/-509; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +93/-47; `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +31/-28
  - tests: `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +427/-1; `tests/unittest/_torch/modeling/kimi_k3_mla_reference.py` added +234/-0; `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` added +223/-0; `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +0/-214; `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` added +189/-0
- 验证与风险: diff 自带测试面 `tests/integration/defs/perf/test_perf.py`, `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/unittest/_torch/modeling/kimi_k3_mla_reference.py`, `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19182 - [None][feat] Kimi K3 attention-residual RMSNorm fusion + KDA beta-cache alignment

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19182
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/kimiK3AttnRes/CMakeLists.txt`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` 等 16 个文件；关联提交 `5958f7c70046`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+4476/-219，可读 patch 5488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +373/-48 (421 lines); hunks: -48,16 +48,16; -119,6 +119,7; symbols: _is_mla_layer, _read_attn_res_topology, _read_fused_attn_res_max_tokens, _persistent_attn_res_applicable，涉及 `_is_mla_layer, _read_attn_res_topology, _read_fused_attn_res_max_tokens`；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` added +1223/-0 (1223 lines); hunks: -0,0 +1,1223；`tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _has_supported_gpu, _production_rms_norm, _make_inputs, _unfused_reference，涉及 `_has_supported_gpu, _production_rms_norm, _make_inputs`；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +456/-85 (541 lines); hunks: -30,6 +30,7; -72,6 +73,14 @@ __inline__ __device__ float block_reduce_sum(float val, float...。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +373/-48 (421 lines); hunks: -48,16 +48,16; -119,6 +119,7; symbols: _is_mla_layer, _read_attn_res_topology, _read_fused_attn_res_max_tokens, _persistent_attn_res_applicable
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` added +1223/-0 (1223 lines); hunks: -0,0 +1,1223
  - `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` added +598/-0 (598 lines); hunks: -0,0 +1,598; symbols: _has_supported_gpu, _production_rms_norm, _make_inputs, _unfused_reference
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +456/-85 (541 lines); hunks: -30,6 +30,7; -72,6 +73,14 @@ __inline__ __device__ float block_reduce_sum(float val, float...
  - `tests/microbenchmarks/kimi_k3_attn_res_add_rmsnorm.py` added +338/-0 (338 lines); hunks: -0,0 +1,338; symbols: CaseInputs, _parse_candidates, _make_inputs, _attn_res
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -48,16 +48,16 @@
-``routed_expert_norm`` / ``routed_expert_up_proj``, which are
-nonlinear/linear layers applied to the full sum). When attention DP is off,
-the shared experts use standard MLP TP over the model TP group: gate/up are
-column-sharded and down is row-sharded. Direct MoE-TP combines the shared
-hidden-width partial and routed latent partial into one all-reduce after the
-two streams join, then splits them before the routed norm/up projection.
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu
@@ -0,0 +1,1223 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py
@@ -0,0 +1,598 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +373/-48; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` added +1223/-0; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +456/-85
  - tests: `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` added +598/-0; `tests/microbenchmarks/kimi_k3_attn_res_add_rmsnorm.py` added +338/-0; `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +274/-4; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_bf16_state_pool.py` added +219/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_host_metadata.py` added +181/-0
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b200.yml`, `tests/integration/test_lists/test-db/l0_gb300_multi_gpus.yml`, `tests/microbenchmarks/kimi_k3_attn_res_add_rmsnorm.py`, `tests/unittest/_torch/executor/kv_cache/test_mamba_cache_manager.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19003 - [None][feat] Kimi K3: unlock the CUTEDSL MoE backend for NVFP4 SiTU

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19003
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；关联提交 `77628ee84805`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+589/-60，可读 patch 956 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +27/-5 (32 lines); hunks: -1073,6 +1073,16 @@ def __init__(; -1129,12 +1139,20 @@ def __init__(; symbols: __init__, _check_trtllm_situ_quant, _routed_moe_model_config，涉及 `__init__, _check_trtllm_situ_quant, _routed_moe_model_config`；`tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +429/-29 (458 lines); hunks: -122,6 +122,45 @@ def test_kimi_situ_betas_must_be_positive(situ_beta, situ_l...; -583,6 +622,116 @@ def test_kimi_k3_routed_config_logs_megamoe_capacity_overr...; symbols: test_kimi_situ_betas_must_be_positive, test_cutedsl_kernel_rejects_unusable_situ_betas, _init_block_weights, test_kimi_k3_routed_config_logs_megamoe_capacity_override，涉及 `test_kimi_situ_betas_must_be_positive, test_cutedsl_kernel_rejects_unusable_situ_betas, _init_block_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +27/-5 (32 lines); hunks: -1073,6 +1073,16 @@ def __init__(; -1129,12 +1139,20 @@ def __init__(; symbols: __init__, _check_trtllm_situ_quant, _routed_moe_model_config
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +429/-29 (458 lines); hunks: -122,6 +122,45 @@ def test_kimi_situ_betas_must_be_positive(situ_beta, situ_l...; -583,6 +622,116 @@ def test_kimi_k3_routed_config_logs_megamoe_capacity_overr...; symbols: test_kimi_situ_betas_must_be_positive, test_cutedsl_kernel_rejects_unusable_situ_betas, _init_block_weights, test_kimi_k3_routed_config_logs_megamoe_capacity_override
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -1073,6 +1073,16 @@ def __init__(
+        """Build the routed experts and the shared expert for one MoE layer.
+        ``cfg`` is the raw ``PretrainedConfig`` rather than anything derived:
+        the SiTU soft-caps and the routed-expert geometry are Kimi K3 fields
+        that ``ModelConfig`` does not carry.
+        ``aux_stream_dict`` is shared across every layer of the model, so the
+        streams reached through it are borrowed and must not be synchronized
diff -- tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py
@@ -122,6 +122,45 @@ def test_kimi_situ_betas_must_be_positive(situ_beta, situ_linear_beta):
+@pytest.mark.parametrize(
+    "situ_beta,situ_linear_beta",
+    [
+        (float("nan"), 25.0),
+        (4.0, float("nan")),
+        (float("inf"), 25.0),
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +27/-5
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +429/-29
- 验证与风险: diff 自带测试面 `tests/integration/test_lists/test-db/l0_b300.yml`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`, `tests/unittest/_torch/moe/test_moe_backend.py`, `tests/unittest/_torch/thop/parallel/test_cute_dsl_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19040 - [TRTLLM-16564][feat] MLA-backboned standalone DSpark drafter (Inferact/Kimi-K3-DSpark)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19040
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py`；关联提交 `129655ff5674`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+4224/-302，可读 patch 5796 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +54/-2 (56 lines); hunks: -295,6 +295,44 @@ def _is_mla_layer(cfg, layer_idx: int) -> bool:; -1748,7 +1786,11 @@ def forward(; symbols: _is_mla_layer, forward, __init__，涉及 `_is_mla_layer, forward, __init__`；`tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +980/-24 (1004 lines); hunks: -19,6 +19,7; -34,8 +35,34; symbols: _has_absorbed_mla_kernel, test_swa_window_conventions, _build_drafter, _rms，涉及 `_has_absorbed_mla_kernel, test_swa_window_conventions, _build_drafter`；`tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +88/-69 (157 lines); hunks: -53,6 +53,7; -320,30 +321,50 @@ def _fits_32bit_stride(tensor: torch.Tensor) -> bool:; symbols: _fits_32bit_stride, _from_dlpack_arg, _dlpack_arg, _beta_cache_assumed_align，涉及 `_fits_32bit_stride, _from_dlpack_arg, _dlpack_arg`；`tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +124/-15 (139 lines); hunks: -260,7 +260,7 @@ def cpu_reference(data):; -275,7 +275,7 @@ def cute_run(data, zero_accepted_hint=False):; symbols: cpu_reference, cute_run, test_zero_accepted_hint_variant，涉及 `cpu_reference, cute_run, test_zero_accepted_hint_variant`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +54/-2 (56 lines); hunks: -295,6 +295,44 @@ def _is_mla_layer(cfg, layer_idx: int) -> bool:; -1748,7 +1786,11 @@ def forward(; symbols: _is_mla_layer, forward, __init__
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +980/-24 (1004 lines); hunks: -19,6 +19,7; -34,8 +35,34; symbols: _has_absorbed_mla_kernel, test_swa_window_conventions, _build_drafter, _rms
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +88/-69 (157 lines); hunks: -53,6 +53,7; -320,30 +321,50 @@ def _fits_32bit_stride(tensor: torch.Tensor) -> bool:; symbols: _fits_32bit_stride, _from_dlpack_arg, _dlpack_arg, _beta_cache_assumed_align
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +124/-15 (139 lines); hunks: -260,7 +260,7 @@ def cpu_reference(data):; -275,7 +275,7 @@ def cute_run(data, zero_accepted_hint=False):; symbols: cpu_reference, cute_run, test_zero_accepted_hint_variant
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` modified +133/-0 (133 lines); hunks: -462,3 +462,136 @@ def __call__(self, hidden_states, block_residual, num_snap...; symbols: __call__, test_aux_capture_taps_the_selected_stream, test_aux_capture_tail_follows_the_same_switch, _Layer
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -295,6 +295,44 @@ def _is_mla_layer(cfg, layer_idx: int) -> bool:
+KIMI_K3_AUX_ATTN_RES_STREAM_ENV = "KIMI_K3_AUX_ATTN_RES_STREAM"
+"""Which residual-stream value the DFlash/DSpark hidden-state tap captures.
+``1`` (default) captures the pre-norm attn_res mixture -- the value the next
+consumer actually reads. ``0`` captures the raw running prefix sum instead.
+Both conventions exist in the wild and a drafter distilled against one scores
+lower on the other with nothing raised, so this is a property of the DRAFTER
diff -- tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py
@@ -19,6 +19,7 @@
+import math
@@ -34,8 +35,34 @@
+needs_cuda = pytest.mark.skipif(
+    not torch.cuda.is_available(), reason="drafter module construction needs CUDA"
+)
+def _has_absorbed_mla_kernel() -> bool:
diff -- tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py
@@ -53,6 +53,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +54/-2; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +88/-69
  - tests: `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +980/-24; `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +124/-15; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` modified +133/-0
- 验证与风险: diff 自带测试面 `tests/unittest/_torch/executor/kv_cache/test_kv_cache_budget_split.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_eplb_config.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_dspark_heads.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19784 - [https://nvbugs/6783973][doc] Stop listing supported SA speculation as a Kimi K3 limitation

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19784
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`；关联提交 `f1a48e6c47b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+27/-4，可读 patch 49 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/kimi_k3/README.md` modified +27/-4 (31 lines); hunks: -115,8 +115,9 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \; -201,7 +202,21 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \。
- 代码 diff 细节:
  - `examples/kimi_k3/README.md` modified +27/-4 (31 lines); hunks: -115,8 +115,9 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \; -201,7 +202,21 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \
- 关键代码摘录:

```diff
diff -- examples/kimi_k3/README.md
@@ -115,8 +115,9 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \
-This selects `eval_extra_llm_options_sa.yaml` (see Current limitations
-below for what SA changes) and logs a speculative-decoding acceptance
+This selects `eval_extra_llm_options_sa.yaml` (see the suffix-automaton
+section and its restrictions under Current limitations below for what SA
+changes) and logs a speculative-decoding acceptance
@@ -201,7 +202,21 @@ sbatch examples/kimi_k3/run_eval_kimi_k3.sbatch \
```

- 提取文件（未人工审阅）:
  - docs: `examples/kimi_k3/README.md` modified +27/-4
- 验证与风险: 该 PR 主要落在文档/示例 `examples/kimi_k3/README.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #19758 - [#19756][fix] Parse hyphenated function names in the Kimi K2 tool parser

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19758
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；关联提交 `602c90be1c86`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+42/-4，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +5/-4 (9 lines); hunks: -33,17 +33,18 @@ def __init__(self):; symbols: __init__, has_tool_call，涉及 `__init__, has_tool_call`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +5/-4 (9 lines); hunks: -33,17 +33,18 @@ def __init__(self):; symbols: __init__, has_tool_call
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py
@@ -33,17 +33,18 @@ def __init__(self):
-            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w\.]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*?\})\s*<\|tool_call_end\|>"
+            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w.-]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*?\})\s*<\|tool_call_end\|>"
-            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w\.]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*)"
+            r"<\|tool_call_begin\|>\s*(?P<tool_call_id>[\w.-]+:\d+)\s*<\|tool_call_argument_begin\|>\s*(?P<function_arguments>\{.*)"
-        # Robust parser for ids like "functions.search:0" or fallback "search:0"
-        self.tool_call_id_regex = re.compile(r"^(?:functions\.)?(?P<name>[\w\.]+):(?P<index>\d+)$")
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +5/-4
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19885 - [None][fix] Kimi K3 KDA prefill: cap the scratch caches at 2 entries

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19885
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`；关联提交 `807a036f0640`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+266/-59，可读 patch 383 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +102/-59 (161 lines); hunks: -31,11 +31,14; -301,44 +304,90 @@ def _get_varlen_k4_inputs(cu_seqlens, BT):; symbols: _get_varlen_k4_inputs, _lru_put, _lru_touch, _scratch_cache_max_entries，涉及 `_get_varlen_k4_inputs, _lru_put, _lru_touch`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +102/-59 (161 lines); hunks: -31,11 +31,14; -301,44 +304,90 @@ def _get_varlen_k4_inputs(cu_seqlens, BT):; symbols: _get_varlen_k4_inputs, _lru_put, _lru_touch, _scratch_cache_max_entries
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py
@@ -31,11 +31,14 @@
+import os
-from typing import Optional
+from typing import Any, Hashable, Optional, TypeVar
+from tensorrt_llm.logger import logger
@@ -301,44 +304,90 @@ def _get_varlen_k4_inputs(cu_seqlens, BT):
+# ========== Shape-keyed scratch caches ==========
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +102/-59
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #19829 - [None][fix] Kimi K3 attn_res kernels: order the ws_stats reads and fence the slot releases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19829
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py`；关联提交 `f891b3d9bae1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+118/-7，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _code, violations, test_slot_release_follows_cross_proxy_fence, test_check_flags_a_release_without_the_fence，涉及 `_code, violations, test_slot_release_follows_cross_proxy_fence`；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +26/-7 (33 lines); hunks: -217,7 +217,10 @@ struct FwdSmemPlan; -411,9 +414,17 @@ __global__ void __launch_bounds__(BLK, 1) attn_res_fwd_onli...；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +5/-0 (5 lines); hunks: -650,6 +650,11 @@ __global__ void __launch_bounds__(BLK, 1)。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _code, violations, test_slot_release_follows_cross_proxy_fence, test_check_flags_a_release_without_the_fence
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +26/-7 (33 lines); hunks: -217,7 +217,10 @@ struct FwdSmemPlan; -411,9 +414,17 @@ __global__ void __launch_bounds__(BLK, 1) attn_res_fwd_onli...
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +5/-0 (5 lines); hunks: -650,6 +650,11 @@ __global__ void __launch_bounds__(BLK, 1)
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py
@@ -0,0 +1,87 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Source check of the cross-proxy fences in the Kimi K3 attention-residual kernels (PTX ISA, memory consistency
+model, proxies).
+The consumers read the V (and delta) slots with generic-proxy shared loads and release each slot with an mbarrier
+arrive on ``bar_consumed``. The producer then refills the slot with ``cp.async.bulk``, an async-proxy write. Accesses
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu
@@ -217,7 +217,10 @@ struct FwdSmemPlan
-    alignas(16) float2 ws_stats[CONSUMER_WARPS][NC];
+    // online_v2 writes chunk gci's per-warp statistics to ws_stats[gci & 1]. A warp writes chunk gci + 2 to the same
+    // buffer only after it passes chunk gci + 1's barrier, and every warp reads chunk gci before it arrives there, so
+    // the reads need no barrier of their own. The N == 1 tile kernel uses buffer 0 and orders its reads itself.
+    alignas(16) float2 ws_stats[2][CONSUMER_WARPS][NC];
@@ -411,9 +414,17 @@ __global__ void __launch_bounds__(BLK, 1) attn_res_fwd_online_v2_kernel(bf16_t c
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu
@@ -650,6 +650,11 @@ __global__ void __launch_bounds__(BLK, 1)
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py` added +87/-0
  - runtime: `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.cu` modified +26/-7; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_proxy_fences.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19988 - [None][fix] Kimi K3 / KDA / MNNVL / DFlash: fixes for defects on main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19988
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` 等 8 个文件；关联提交 `c98b9765d85f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+2809/-204，可读 patch 3890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +222/-0 (222 lines); hunks: -264,6 +264,228 @@ def copy_kda_replay_conv_window(; symbols: copy_kda_replay_conv_window, _store_kda_replay_conv_window_kernel, store_kda_replay_conv_window, _replay_kda_token_records_kernel，涉及 `copy_kda_replay_conv_window, _store_kda_replay_conv_window_kernel, store_kda_replay_conv_window`；`tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +193/-0 (193 lines); hunks: -2,7 +2,10; -490,6 +493,128 @@ def randn(; symbols: randn, _test_globaltimer, test_fused_prefill_does_not_depend_on_k1_warp_timing, l2norm，涉及 `randn, _test_globaltimer, test_fused_prefill_does_not_depend_on_k1_warp_timing`；`tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +161/-0 (161 lines); hunks: -661,6 +661,167 @@ def test_beta_cache_sibling_layer_after_aligned_warmup(; symbols: test_beta_cache_sibling_layer_after_aligned_warmup, _dim_contiguous_clone, _verify_after_round_one, test_commit_pending_drafts_matches_the_next_verify，涉及 `test_beta_cache_sibling_layer_after_aligned_warmup, _dim_contiguous_clone, _verify_after_round_one`；`tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +156/-3 (159 lines); hunks: -22,6 +22,7; -235,7 +236,9 @@ def test_swa_window_conventions():; symbols: test_swa_window_conventions, _tiny_config, _build_drafter，涉及 `test_swa_window_conventions, _tiny_config, _build_drafter`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +222/-0 (222 lines); hunks: -264,6 +264,228 @@ def copy_kda_replay_conv_window(; symbols: copy_kda_replay_conv_window, _store_kda_replay_conv_window_kernel, store_kda_replay_conv_window, _replay_kda_token_records_kernel
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +193/-0 (193 lines); hunks: -2,7 +2,10; -490,6 +493,128 @@ def randn(; symbols: randn, _test_globaltimer, test_fused_prefill_does_not_depend_on_k1_warp_timing, l2norm
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +161/-0 (161 lines); hunks: -661,6 +661,167 @@ def test_beta_cache_sibling_layer_after_aligned_warmup(; symbols: test_beta_cache_sibling_layer_after_aligned_warmup, _dim_contiguous_clone, _verify_after_round_one, test_commit_pending_drafts_matches_the_next_verify
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +156/-3 (159 lines); hunks: -22,6 +22,7; -235,7 +236,9 @@ def test_swa_window_conventions():; symbols: test_swa_window_conventions, _tiny_config, _build_drafter
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +102/-2 (104 lines); hunks: -124,6 +124,7 @@ def _run_kda_decode_mtp(; -173,6 +174,7 @@ def _run_kda_decode_mtp(; symbols: _run_kda_decode_mtp, kda_mtp_decode_impl
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py
@@ -264,6 +264,228 @@ def copy_kda_replay_conv_window(
+@triton.jit
+def _store_kda_replay_conv_window_kernel(
+    conv_ptr,
+    q_cache_ptr,
+    k_cache_ptr,
+    v_cache_ptr,
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py
@@ -2,7 +2,10 @@
+import importlib.util
+import sys
+from pathlib import Path
@@ -490,6 +493,128 @@ def randn(
+# fused_k123's K1 warps meet at this barrier after the cross-warp scan, then
+# read the scanned prefix rows and the chunk total from sPartialLast.
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py
@@ -661,6 +661,167 @@ def test_beta_cache_sibling_layer_after_aligned_warmup(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +222/-0; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +102/-2; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +46/-44
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +193/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +161/-0; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +156/-3; `tests/unittest/others/test_kimi_kda_runtime_dependencies.py` added +64/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py` modified +52/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py`, `tests/unittest/others/test_kimi_kda_runtime_dependencies.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19387 - [None][test] Validate Kimi default KVCM V2 accuracy and disaggregated transfer

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19387
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `7adc880405a1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+112/-56，可读 patch 349 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-11 (24 lines); hunks: -18,8 +18,11; -67,14 +70,13; symbols: _setup_helix_mappings, get_model_defaults，涉及 `_setup_helix_mappings, get_model_defaults`；`tests/integration/defs/accuracy/test_kimi3.py` modified +0/-6 (6 lines); hunks: -190,15 +190,9 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:; symbols: test_gpqa_diamond_w4a16_mxfp4，涉及 `test_gpqa_diamond_w4a16_mxfp4`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-11 (24 lines); hunks: -18,8 +18,11; -67,14 +70,13; symbols: _setup_helix_mappings, get_model_defaults
  - `tests/integration/defs/accuracy/test_kimi3.py` modified +0/-6 (6 lines); hunks: -190,15 +190,9 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:; symbols: test_gpqa_diamond_w4a16_mxfp4
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -18,8 +18,11 @@
-KDA states live on the mamba side of a ``MixedMambaHybridCacheManager``
-(wired in ``pyexecutor/_util.py``): per layer, a short-conv slot of
+KDA states use ``MambaHybridCacheManagerV2`` with the ``KvCacheConfig``
+default ``use_kv_cache_manager_v2=True`` (selected in ``pyexecutor/_util.py``).
+Setting this field to ``"auto"`` falls back to V1 for
+``KimiLinearForCausalLM``, which declares no V2 model preference.
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -190,15 +190,9 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:
-            # The qualified K3 GPQA configuration used KV cache manager V1.
-            # Like K3 MMMU, GPQA leaves very long generations after shorter
-            # requests finish. V2 has stalled or deadlocked at this shape even
-            # with a host tier and additional cache capacity. Pin V1 until the
-            # V2 x KDA-hybrid long-generation path is qualified.
-                use_kv_cache_manager_v2=False,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-11
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` modified +0/-6
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/accuracy/test_kimi3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19960 - [None][feat] Kimi K3 optimizations on Rubin

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/19960
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/integration/defs/accuracy/test_kimi3.py` 等 14 个文件；关联提交 `e88d19ca3bda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 68 个文件，+8324/-1569，可读 patch 10918 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +248/-25 (273 lines); hunks: -106,19 +106,19; -804,12 +804,27 @@ def _helix_cp_v_b_shard(; symbols: _helix_cp_v_b_shard, _rubin_mxfp8_is_available, _Fp8BlockScaleWeightReadLinear, __init__，涉及 `_helix_cp_v_b_shard, _rubin_mxfp8_is_available, _Fp8BlockScaleWeightReadLinear`；`tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +656/-131 (787 lines); hunks: -17,7 +17,7; -43,16 +43,16; symbols: _run_kda_decode_mtp，涉及 `_run_kda_decode_mtp`；`tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +565/-66 (631 lines); hunks: -34,7 +34,7; -57,12 +57,12 @@ def _is_blackwell():; symbols: _is_blackwell, make_conv_data, cpu_reference，涉及 `_is_blackwell, make_conv_data, cpu_reference`；`tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +325/-7 (332 lines); hunks: -21,6 +21,8; -204,13 +206,21 @@ def test_gated_mlp_supports_fused_situ(situ_beta, situ_lin...; symbols: test_gated_mlp_supports_fused_situ, test_kimi_k3_shared_expert_parallel_construction, __init__，涉及 `test_gated_mlp_supports_fused_situ, test_kimi_k3_shared_expert_parallel_construction, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +248/-25 (273 lines); hunks: -106,19 +106,19; -804,12 +804,27 @@ def _helix_cp_v_b_shard(; symbols: _helix_cp_v_b_shard, _rubin_mxfp8_is_available, _Fp8BlockScaleWeightReadLinear, __init__
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +656/-131 (787 lines); hunks: -17,7 +17,7; -43,16 +43,16; symbols: _run_kda_decode_mtp
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +565/-66 (631 lines); hunks: -34,7 +34,7; -57,12 +57,12 @@ def _is_blackwell():; symbols: _is_blackwell, make_conv_data, cpu_reference
  - `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +325/-7 (332 lines); hunks: -21,6 +21,8; -204,13 +206,21 @@ def test_gated_mlp_supports_fused_situ(situ_beta, situ_lin...; symbols: test_gated_mlp_supports_fused_situ, test_kimi_k3_shared_expert_parallel_construction, __init__
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +159/-9 (168 lines); hunks: -28,9 +28,8; -60,12 +59,12 @@ def _is_blackwell():; symbols: _is_blackwell, _conv_cache, _make_seq_layer_cache, _promote_sequential
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -106,19 +106,19 @@
-from ..._utils import is_sm_100f
+from ..._utils import get_sm_version, is_sm_100f
-from ..distributed import AllReduce, AllReduceParams
+from ..distributed import AllReduce, AllReduceFusionOp, AllReduceParams
-from ..modules.multi_stream_utils import maybe_execute_in_parallel
+from ..modules.multi_stream_utils import do_multi_stream, maybe_execute_in_parallel
diff -- tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py
@@ -17,7 +17,7 @@
-request: replay of previously-accepted draft tokens from the ``qkg/v/beta``
+request: replay of previously-accepted draft tokens from the ``kg/v/beta``
@@ -43,16 +43,16 @@
-* Bias / output-norm / ``pad_slot_id`` arguments (unsupported by the
-  specialized kernel, previously validated-then-rejected) are dropped from
-  the signature.
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py
@@ -34,7 +34,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +248/-25; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +656/-131; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +119/-36; `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +56/-11
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +565/-66; `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +325/-7; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +159/-9; `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +85/-9
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/moe/test_kimi_k3_mlp.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20163 - [None][test] Kimi-K3 and MiniMax-M3 AgentX perf-sanity cases, AgentX single-phase lanes, drop gpt-oss

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20163
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con88_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`；关联提交 `3163e66b2c5b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+1792/-127，可读 patch 2450 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con88_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con88_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +157/-0 (157 lines); hunks: -0,0 +1,157
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,157 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Ported from bench-trtllm-disagg srt-slurm recipe disagg-gb300-16p3d-dep1-helix8-c138-b16-mtp.
+metadata:
+  model_name: kimi_k3_nvfp4
+  precision: fp4
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml
@@ -0,0 +1,157 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Ported from bench-trtllm-disagg srt-slurm recipe disagg-gb300-16p1d-dep1-helix16-c220-b128-mtp.
+metadata:
+  model_name: kimi_k3_nvfp4
+  precision: fp4
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml
@@ -0,0 +1,157 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` added +157/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml` added +157/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` added +157/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con88_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +157/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con88_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20576 - [None][feat] Kimi K3: DWDP fabric gather and TCPStore rendezvous, KVCM-managed KDA replay buffers

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20576
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/quick_start_kimi_k3.sbatch`, `examples/kimi_k3/run_eval_kimi_k3.sbatch`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` 等 9 个文件；关联提交 `3024eb446e72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 62 个文件，+8170/-1058，可读 patch 11557 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +112/-12 (124 lines); hunks: -232,21 +232,104 @@ def _rep(name, a, b):; -299,6 +382,21 @@ def test_fused_vs_sequential_two_rounds(; symbols: _rep, _make_kvcm_replay_manager, _offload_and_resume, test_fused_vs_sequential_two_rounds，涉及 `_rep, _make_kvcm_replay_manager, _offload_and_resume`；`tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py` modified +71/-1 (72 lines); hunks: -31,7 +31,8; -298,6 +299,75 @@ def run_pass() -> None:; symbols: run_pass, _prefill_scratch_set_bytes, test_prefill_scratch_plateaus_over_distinct_token_counts, run，涉及 `run_pass, _prefill_scratch_set_bytes, test_prefill_scratch_plateaus_over_distinct_token_counts`；`tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py` added +65/-0 (65 lines); hunks: -0,0 +1,65; symbols: _OwnParamModule, __init__, test_cast_under_meta_init_does_not_detach, test_cast_off_meta_still_converts_values，涉及 `_OwnParamModule, __init__, test_cast_under_meta_init_does_not_detach`；`examples/kimi_k3/quick_start_kimi_k3.sbatch` modified +9/-0 (9 lines); hunks: -96,6 +96,15 @@ srun --mpi=pmix \。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +112/-12 (124 lines); hunks: -232,21 +232,104 @@ def _rep(name, a, b):; -299,6 +382,21 @@ def test_fused_vs_sequential_two_rounds(; symbols: _rep, _make_kvcm_replay_manager, _offload_and_resume, test_fused_vs_sequential_two_rounds
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py` modified +71/-1 (72 lines); hunks: -31,7 +31,8; -298,6 +299,75 @@ def run_pass() -> None:; symbols: run_pass, _prefill_scratch_set_bytes, test_prefill_scratch_plateaus_over_distinct_token_counts, run
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py` added +65/-0 (65 lines); hunks: -0,0 +1,65; symbols: _OwnParamModule, __init__, test_cast_under_meta_init_does_not_detach, test_cast_off_meta_still_converts_values
  - `examples/kimi_k3/quick_start_kimi_k3.sbatch` modified +9/-0 (9 lines); hunks: -96,6 +96,15 @@ srun --mpi=pmix \
  - `examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +8/-0 (8 lines); hunks: -302,6 +302,14 @@ srun --mpi=pmix \
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py
@@ -232,21 +232,104 @@ def _rep(name, a, b):
+def _make_kvcm_replay_manager(num_heads):
+    """A V2 hybrid manager whose KVCM pools hold the KDA states and replay caches, with a host tier to offload to."""
+    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
+        MambaHybridCacheManagerV2,
+    )
+    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py
@@ -31,7 +31,8 @@
-   keep it alive.
+   keep it alive. ``test_prefill_scratch_plateaus_over_distinct_token_counts``
+   checks that memory stays bounded when every call brings a new token count.
@@ -298,6 +299,75 @@ def run_pass() -> None:
+def _prefill_scratch_set_bytes(total_tokens: int) -> int:
+    """Upper bound on the large tensors of one varlen ``_get_buffers`` entry.
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py
@@ -0,0 +1,65 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +112/-12; `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py` modified +71/-1; `tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py` added +65/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +3/-3; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml` modified +3/-3; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` modified +3/-3
  - docs: `examples/kimi_k3/quick_start_kimi_k3.sbatch` modified +9/-0; `examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_soundness.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_meta_init_cast.py`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20597 - [None][feat] Kimi K3: helix_a2a token-sliced MoE under helix + attention DP

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20597
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py`, `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py`, `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` 等 8 个文件；关联提交 `8786940e8b74`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+790/-83，可读 patch 1434 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +233/-30 (263 lines); hunks: -110,8 +110,16; -129,6 +137,7; symbols: _k3_expert_ckpt_spec, _is_helix_a2a, KimiK3MoERuntime, __init__，涉及 `_k3_expert_ckpt_spec, _is_helix_a2a, KimiK3MoERuntime`；`tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-2 (5 lines); hunks: -317,8 +317,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__，涉及 `__init__`；`tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py` added +179/-0 (179 lines); hunks: -0,0 +1,179; symbols: _World, __init__, exchange, _SimulatedHelixA2A，涉及 `_World, __init__, exchange`；`tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` modified +42/-3 (45 lines); hunks: -22,7 +22,7; -75,13 +75,13 @@ class _FakeSelf:; symbols: _FakeSelf, test_setup_helix_mappings_precondition_validation, test_lm_head_layout_under_helix_attention_dp, test_setup_helix_mappings_dual_mapping_swap_restore，涉及 `_FakeSelf, test_setup_helix_mappings_precondition_validation, test_lm_head_layout_under_helix_attention_dp`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +233/-30 (263 lines); hunks: -110,8 +110,16; -129,6 +137,7; symbols: _k3_expert_ckpt_spec, _is_helix_a2a, KimiK3MoERuntime, __init__
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-2 (5 lines); hunks: -317,8 +317,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__
  - `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py` added +179/-0 (179 lines); hunks: -0,0 +1,179; symbols: _World, __init__, exchange, _SimulatedHelixA2A
  - `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` modified +42/-3 (45 lines); hunks: -22,7 +22,7; -75,13 +75,13 @@ class _FakeSelf:; symbols: _FakeSelf, test_setup_helix_mappings_precondition_validation, test_lm_head_layout_under_helix_attention_dp, test_setup_helix_mappings_dual_mapping_swap_restore
  - `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` modified +23/-2 (25 lines); hunks: -393,7 +393,15 @@ def __init__(self, idx):; -423,6 +431,8 @@ def __call__(self, hidden_states, block_residual, num_snapsh...; symbols: __init__, __call__, test_aux_capture_taps_the_selected_stream
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -110,8 +110,16 @@
+from ..attention.attention import _helix_cp_pad
-from ..distributed import AllReduce, AllReduceFusionOp, AllReduceParams
+from ..distributed import (
+    AllReduce,
+    AllReduceFusionOp,
+    AllReduceParams,
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py
@@ -317,8 +317,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]) -> None:
-        # already replicates the vision tower via its own path, so leave it be.
-        if not model_config.mapping.enable_attention_dp:
+        # already replicates the vision tower via its own path, except under
+        # helix: the mapping still carries cp, which Attention would shard by.
+        if not model_config.mapping.enable_attention_dp or model_config.mapping.cp_size > 1:
diff -- tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py
@@ -0,0 +1,179 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +233/-30; `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +3/-2; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +4/-1
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py` added +179/-0; `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` modified +42/-3; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py` modified +23/-2; `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` modified +1/-0; `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_op.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py`, `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dflash_scaffold.py`, `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21080 - [None][test] Add DeepSeek-V4.1-Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Kimi-K3 and MiniMax-M3 perf-sanity cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21080
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`；关联提交 `1c661a0927b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1315/-15，可读 patch 1477 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +161/-0 (161 lines); hunks: -0,0 +1,161；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` added +160/-0 (160 lines); hunks: -0,0 +1,160。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +161/-0 (161 lines); hunks: -0,0 +1,161
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` added +160/-0 (160 lines); hunks: -0,0 +1,160
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml
@@ -0,0 +1,161 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Kimi-K3 NVFP4 + DSpark decode at a fixed long context, for the gen_only_no_context
+# lane: one helix (CP16) gen worker on 4 GB300 nodes decodes 32 requests of exactly
+# 163840 input / 1024 output random tokens (10240 KV tokens per rank). This is the
+# gen-only method of the K3 GB300 optimization work (balanced ISL 163840,
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,160 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Kimi-K3 NVFP4 + DSpark decode at a fixed long context, for the gen_only_no_context
+# lane: one helix (CP8) gen worker on 2 GB300 nodes decodes 16 requests of exactly
+# 163840 input / 1024 output random tokens. This is the gen-only method of the K3
+# GB300 optimization work (balanced ISL 163840, steady-state step time), on the
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` added +161/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` added +160/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21011 - [None][fix] Kimi K3 attn_res persistent fused kernel: 64-bit candidate offsets

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21011
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py`；关联提交 `e2b1544160d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+161/-29，可读 patch 300 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` modified +121/-0 (121 lines); hunks: -2,6 +2,7; -23,6 +24,8; symbols: _has_supported_gpu, _fused_add, _persistent, _above_ceiling_tokens，涉及 `_has_supported_gpu, _fused_add, _persistent`；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +16/-18 (34 lines); hunks: -97,8 +97,10 @@ constexpr int CONSUMER_GROUPS = 2; // two 128-thread consumer...; -319,8 +321,8 @@ __global__ void __launch_bounds__(BLK, 1)；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` modified +17/-10 (27 lines); hunks: -25,15 +25,19 @@ namespace kernels::kimiK3AttnRes; -47,8 +51,11 @@ namespace kernels::kimiK3AttnRes；`cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h` modified +3/-1 (4 lines); hunks: -33,7 +33,9 @@ namespace kernels::kimiK3AttnRes。
- 代码 diff 细节:
  - `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` modified +121/-0 (121 lines); hunks: -2,6 +2,7; -23,6 +24,8; symbols: _has_supported_gpu, _fused_add, _persistent, _above_ceiling_tokens
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +16/-18 (34 lines); hunks: -97,8 +97,10 @@ constexpr int CONSUMER_GROUPS = 2; // two 128-thread consumer...; -319,8 +321,8 @@ __global__ void __launch_bounds__(BLK, 1)
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` modified +17/-10 (27 lines); hunks: -25,15 +25,19 @@ namespace kernels::kimiK3AttnRes; -47,8 +51,11 @@ namespace kernels::kimiK3AttnRes
  - `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h` modified +3/-1 (4 lines); hunks: -33,7 +33,9 @@ namespace kernels::kimiK3AttnRes
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py
@@ -2,6 +2,7 @@
+from typing import Optional
@@ -23,6 +24,8 @@
+# Largest token count trtllm::attn_res_fwd accepts (check_attn_res_contract in attnResOp.cpp).
+ATTN_RES_FWD_MAX_TOKENS = 16384
@@ -149,6 +152,26 @@ def _fused_add(
+def _persistent(
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu
@@ -97,8 +97,10 @@ constexpr int CONSUMER_GROUPS = 2;         // two 128-thread consumer groups
+// Both terms are formed in 64 bits. The candidate term, source * block_stride_r, reaches (N - 2) * T * H elements,
+// which passes INT_MAX from T = 42800 at N = 9.
-    int N, int token, int block_stride_m, int block_stride_r, int H)
+    int N, int token, int block_stride_m, long long block_stride_r, int H)
@@ -319,8 +321,8 @@ __global__ void __launch_bounds__(BLK, 1)
-        bf16_t const* __restrict__ rms_w, bf16_t* __restrict__ output, int T, int block_stride_m, int block_stride_r,
diff -- cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h
@@ -25,15 +25,19 @@ namespace kernels::kimiK3AttnRes
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py` modified +121/-0
  - runtime: `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu` modified +16/-18; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h` modified +17/-10; `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwd.h` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_rmsnorm_op.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20893 - [None][feat] Consolidate Kimi K3 native modeling work into main (#19990, #19991)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20893
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；关联提交 `b72f1c1e6fad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 269 个文件，+56234/-63，可读 patch 53793 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-6 (13 lines); hunks: -1181,16 +1181,17 @@ def test_tp_shard_loader_matches_manual_slice(tp_size):; symbols: test_tp_shard_loader_matches_manual_slice, test_tp8_sharded_forward_matches_whole_expert, test_tp_sharded_forward_matches_whole_expert，涉及 `test_tp_shard_loader_matches_manual_slice, test_tp8_sharded_forward_matches_whole_expert, test_tp_sharded_forward_matches_whole_expert`；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_kernel.py` added +3146/-0 (3146 lines)；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_kda_attn/k3_kda_attn_kernel.py` added +1691/-0 (1691 lines); hunks: -0,0 +1,1691; symbols: _mapa_u32, _st_async_v4_f32, _bf16_bits, _f32_bits，涉及 `_mapa_u32, _st_async_v4_f32, _bf16_bits`；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_ctm_gemv/k3_ctm_gemv_kernel.py` added +1681/-0 (1681 lines); hunks: -0,0 +1,1681; symbols: num_k_tiles, supports, _div_rn, _mapa_u32，涉及 `num_k_tiles, supports, _div_rn`。
- 代码 diff 细节:
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-6 (13 lines); hunks: -1181,16 +1181,17 @@ def test_tp_shard_loader_matches_manual_slice(tp_size):; symbols: test_tp_shard_loader_matches_manual_slice, test_tp8_sharded_forward_matches_whole_expert, test_tp_sharded_forward_matches_whole_expert
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_kernel.py` added +3146/-0 (3146 lines)
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_kda_attn/k3_kda_attn_kernel.py` added +1691/-0 (1691 lines); hunks: -0,0 +1,1691; symbols: _mapa_u32, _st_async_v4_f32, _bf16_bits, _f32_bits
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_ctm_gemv/k3_ctm_gemv_kernel.py` added +1681/-0 (1681 lines); hunks: -0,0 +1,1681; symbols: num_k_tiles, supports, _div_rn, _mapa_u32
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_front.py` added +1299/-0 (1299 lines); hunks: -0,0 +1,1299; symbols: head_rows, head_tiles, geometry, half_geometry
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py
@@ -1181,16 +1181,17 @@ def test_tp_shard_loader_matches_manual_slice(tp_size):
+@pytest.mark.parametrize("tp_size", [8, 16], ids=lambda n: f"tp{n}")
-def test_tp8_sharded_forward_matches_whole_expert(num_tokens):
-    """Sum of 8 TP-shard partial outputs == whole-expert reference.
+def test_tp_sharded_forward_matches_whole_expert(num_tokens, tp_size):
+    """Sum of the TP-shard partial outputs == whole-expert reference.
-    (group-32 boundaries align: 384 % 32 == 0), so the only expected error
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_kda_attn/k3_kda_attn_kernel.py
@@ -0,0 +1,1691 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_ctm_gemv/k3_ctm_gemv_kernel.py
@@ -0,0 +1,1681 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +7/-6
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_kernel.py` added +3146/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_kda_attn/k3_kda_attn_kernel.py` added +1691/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_ctm_gemv/k3_ctm_gemv_kernel.py` added +1681/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_fused_moe/k3_moe_front.py` added +1299/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_head_gemv/k3_head_gemv_kernel.py` added +1137/-0; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kernels/k3_drafter/k3_drafter_attn_kernel.py` added +969/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20941 - [None][perf] Kimi-K3 KDA prefill grid sizing and MTP-verify kernels; DWDP cross-step expert prefetch with configurable slots

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20941
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py`, `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`, `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` 等 9 个文件；关联提交 `5be3334257a4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 41 个文件，+5147/-525，可读 patch 6692 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py` added +1320/-0 (1320 lines); hunks: -0,0 +1,1320; symbols: asm_words, ld_global_b32x2, ld_global_b32x4, ld_shared_f32x4，涉及 `asm_words, ld_global_b32x2, ld_global_b32x4`；`tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py` added +1246/-0 (1246 lines); hunks: -0,0 +1,1246; symbols: _cp_async_8, _cp_async_16, _cp_async_commit, _cp_async_wait_all，涉及 `_cp_async_8, _cp_async_16, _cp_async_commit`；`tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +565/-182 (747 lines); hunks: -50,11 +50,26; -71,21 +86,172; symbols: _VerifyMmaAtoms, _verify_mma_atoms, mma, _StateTmaAtoms，涉及 `_VerifyMmaAtoms, _verify_mma_atoms, mma`；`tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +210/-0 (210 lines); hunks: -1321,6 +1321,216 @@ def small(*shape, scale):; symbols: small, _packed_fused_norm_inputs, _run_with_verify_kernel, forced，涉及 `small, _packed_fused_norm_inputs, _run_with_verify_kernel`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py` added +1320/-0 (1320 lines); hunks: -0,0 +1,1320; symbols: asm_words, ld_global_b32x2, ld_global_b32x4, ld_shared_f32x4
  - `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py` added +1246/-0 (1246 lines); hunks: -0,0 +1,1246; symbols: _cp_async_8, _cp_async_16, _cp_async_commit, _cp_async_wait_all
  - `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +565/-182 (747 lines); hunks: -50,11 +50,26; -71,21 +86,172; symbols: _VerifyMmaAtoms, _verify_mma_atoms, mma, _StateTmaAtoms
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +210/-0 (210 lines); hunks: -1321,6 +1321,216 @@ def small(*shape, scale):; symbols: small, _packed_fused_norm_inputs, _run_with_verify_kernel, forced
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +93/-0 (93 lines); hunks: -487,6 +487,99 @@ def test_kda_mixer_empty_prefill_preserves_initial_conv_sta...; symbols: test_kda_mixer_empty_prefill_preserves_initial_conv_state, test_kda_prefill_op_sm_reserve_keeps_results, bf16, call
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py
@@ -0,0 +1,1320 @@
+# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py
@@ -0,0 +1,1246 @@
+# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py
@@ -50,11 +50,26 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_v2.py` added +1320/-0; `tensorrt_llm/_torch/attention/kernels/blackwell/kimi_k3_kda/kda_mtp_decode_2cta.py` added +1246/-0; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py` modified +565/-182; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +10/-1; `tensorrt_llm/_torch/modules/kimi_kda/_kda_kernels.py` modified +5/-0
  - tests: `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py` modified +210/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py` modified +93/-0; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +64/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/kimi_kda/test_kda_mtp_decode_cute_parity.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_prefill_op.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20888 - [None][feat] Kimi K3: support NVFP4 KV cache (FP4 MLA) with the hybrid KV cache manager

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20888
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py`, `tensorrt_llm/_torch/kimi_k3_cache_policy.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/integration/defs/accuracy/test_kimi3.py` 等 8 个文件；关联提交 `c50ea882ef2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+4532/-355，可读 patch 6483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-2 (24 lines); hunks: -120,6 +120,7; -2059,11 +2060,30 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +305/-1 (306 lines); hunks: -14,12 +14,21; -187,3 +196,298 @@ def test_k3_mla_matches_huggingface(fp8: bool, gate: bool)...; symbols: test_k3_mla_matches_huggingface, _k3_mla_test_config, _relative_l2, _load_mla_checkpoint_every_layer，涉及 `test_k3_mla_matches_huggingface, _k3_mla_test_config, _relative_l2`；`tensorrt_llm/_torch/kimi_k3_cache_policy.py` modified +136/-21 (157 lines); hunks: -5,8 +5,24; -16,64 +32,163 @@ def _get_kimi_k3_text_config(pretrained_config: object) ->...; symbols: _get_kimi_k3_text_config, get_kimi_k3_bf16_kv_layer_ids, is_kimi_k3, _get_raw_fp8_kv_layer_ids，涉及 `_get_kimi_k3_text_config, get_kimi_k3_bf16_kv_layer_ids, is_kimi_k3`；`tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +134/-0 (134 lines); hunks: -0,0 +1,134。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-2 (24 lines); hunks: -120,6 +120,7; -2059,11 +2060,30 @@ def __init__(; symbols: __init__
  - `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +305/-1 (306 lines); hunks: -14,12 +14,21; -187,3 +196,298 @@ def test_k3_mla_matches_huggingface(fp8: bool, gate: bool)...; symbols: test_k3_mla_matches_huggingface, _k3_mla_test_config, _relative_l2, _load_mla_checkpoint_every_layer
  - `tensorrt_llm/_torch/kimi_k3_cache_policy.py` modified +136/-21 (157 lines); hunks: -5,8 +5,24; -16,64 +32,163 @@ def _get_kimi_k3_text_config(pretrained_config: object) ->...; symbols: _get_kimi_k3_text_config, get_kimi_k3_bf16_kv_layer_ids, is_kimi_k3, _get_raw_fp8_kv_layer_ids
  - `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +134/-0 (134 lines); hunks: -0,0 +1,134
  - `tests/unittest/_torch/modules/kimi_kda/test_kda_flashinfer_prefill.py` modified +68/-0 (68 lines); hunks: -99,6 +99,74 @@ def sample(shape: tuple[int, ...]) -> torch.Tensor:; symbols: sample, test_auto_prefill_stays_finite_on_repeated_token_with_mixed_decay, small_bh_must_not_run
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -120,6 +120,7 @@
+from ..kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV, get_kimi_k3_fp8_kv_layer_ids
@@ -2059,11 +2060,30 @@ def __init__(
-        attention_config.quant_config = QuantConfig(
-            kv_cache_quant_algo=model_config.quant_config.kv_cache_quant_algo
+        kv_quant_algo = (
+            model_config.quant_config.kv_cache_quant_algo
diff -- tests/unittest/_torch/modeling/test_kimi_k3_mla.py
@@ -14,12 +14,21 @@
-from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
+import tensorrt_llm.bindings
+from tensorrt_llm._torch.attention.backends.fp4_mla import (
+    FP4_MLA_TOKENS_PER_BLOCK,
+    _cutedsl_backend_available,
+)
diff -- tensorrt_llm/_torch/kimi_k3_cache_policy.py
@@ -5,8 +5,24 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +22/-2; `tensorrt_llm/_torch/kimi_k3_cache_policy.py` modified +136/-21; `tensorrt_llm/_torch/custom_ops/cute_dsl_kimi_k3_custom_ops.py` modified +8/-8
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +305/-1; `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` added +134/-0; `tests/unittest/_torch/modules/kimi_kda/test_kda_flashinfer_prefill.py` modified +68/-0; `tests/integration/defs/accuracy/test_kimi3.py` modified +21/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`, `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`, `tests/unittest/_torch/modules/kimi_kda/test_kda_flashinfer_prefill.py`, `tests/integration/defs/accuracy/test_kimi3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21200 - [None][refactor] Adopt per-family native libraries for K3 modeling v2

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21200
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py`；关联提交 `54da997a306a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 172 个文件，+783/-553，可读 patch 3251 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_k3_family_native_ops，涉及 `test_k3_family_native_ops`；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt` modified +27/-6 (33 lines); hunks: -1,11 +1,32；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlCommOp.cpp` modified +15/-13 (28 lines); hunks: -14,11 +14,13; -27,7 +29,7；`tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlFusionOp.cpp` modified +13/-10 (23 lines); hunks: -14,10 +14,12; -28,7 +30,7。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_k3_family_native_ops
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt` modified +27/-6 (33 lines); hunks: -1,11 +1,32
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlCommOp.cpp` modified +15/-13 (28 lines); hunks: -14,11 +14,13; -27,7 +29,7
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlFusionOp.cpp` modified +13/-10 (23 lines); hunks: -14,10 +14,12; -28,7 +30,7
  - `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3AttnResOp.cpp` modified +9/-7 (16 lines); hunks: -13,7 +13,9; -25,7 +27,7
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py
@@ -0,0 +1,51 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Exercise K3 family packaging, both target declarations, dispatch and fake registration."""
+import importlib
+import pytest
+import torch
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt
@@ -1,11 +1,32 @@
+#
+#
+# Licensed under the Apache License, Version 2.0 (the "License"); you may not
+# use this file except in compliance with the License. You may obtain a copy of
+# the License at
+#
diff -- tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlCommOp.cpp
@@ -14,11 +14,13 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py` added +51/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt` modified +27/-6; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlCommOp.cpp` modified +15/-13; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3MnnvlFusionOp.cpp` modified +13/-10; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/csrc/k3AttnResOp.cpp` modified +9/-7; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/modeling.py` modified +5/-10; `tensorrt_llm/_torch/_experimental/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/modeling.py` modified +5/-10
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_k3_native.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21391 - [None][fix] Kimi-K3: honour the thinking and effort settings of Anthropic and chat requests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21391
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `tensorrt_llm/serve/extensions/kimi_k3.py`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`；关联提交 `55e55b9e2d22`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+292/-27，可读 patch 381 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` modified +148/-0 (148 lines); hunks: -388,6 +388,154 @@ def test_response_format_json_schema_wrapper_validation(se...; symbols: test_response_format_json_schema_wrapper_validation, k3_thinking_kwargs, TestKimiGenericThinkingKwargs, apply，涉及 `test_response_format_json_schema_wrapper_validation, k3_thinking_kwargs, TestKimiGenericThinkingKwargs`；`tensorrt_llm/serve/extensions/kimi_k3.py` modified +66/-26 (92 lines); hunks: -73,6 +73,23 @@ def enforce_kimi_param_policy(request: ChatCompletionRequest)...; -124,6 +141,8 @@ def validate_kimi_dynamic_tools(request: ChatCompletionReque...; symbols: enforce_kimi_param_policy, _derive_from_reasoning_effort, dynamic_tool_dicts, validate_kimi_dynamic_tools，涉及 `enforce_kimi_param_policy, _derive_from_reasoning_effort, dynamic_tool_dicts`；`docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -213,7 +213,7 @@ These options are set within the YAML file passed to `trtllm...。
- 代码 diff 细节:
  - `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` modified +148/-0 (148 lines); hunks: -388,6 +388,154 @@ def test_response_format_json_schema_wrapper_validation(se...; symbols: test_response_format_json_schema_wrapper_validation, k3_thinking_kwargs, TestKimiGenericThinkingKwargs, apply
  - `tensorrt_llm/serve/extensions/kimi_k3.py` modified +66/-26 (92 lines); hunks: -73,6 +73,23 @@ def enforce_kimi_param_policy(request: ChatCompletionRequest)...; -124,6 +141,8 @@ def validate_kimi_dynamic_tools(request: ChatCompletionReque...; symbols: enforce_kimi_param_policy, _derive_from_reasoning_effort, dynamic_tool_dicts, validate_kimi_dynamic_tools
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -213,7 +213,7 @@ These options are set within the YAML file passed to `trtllm...
- 关键代码摘录:

```diff
diff -- tests/unittest/llmapi/apps/test_kimi_serve_extensions.py
@@ -388,6 +388,154 @@ def test_response_format_json_schema_wrapper_validation(self, wrapper: dict, msg
+def k3_thinking_kwargs(req: ChatCompletionRequest) -> dict:
+    """The K3 template's own thinking controls in the request's merged kwargs."""
+    kwargs = req.chat_template_kwargs or {}
+    return {key: kwargs[key] for key in ("thinking", "thinking_effort") if key in kwargs}
+class TestKimiGenericThinkingKwargs:
+    """``enable_thinking`` / ``reasoning_effort``: the kwargs other chat templates read."""
diff -- tensorrt_llm/serve/extensions/kimi_k3.py
@@ -73,6 +73,23 @@ def enforce_kimi_param_policy(request: ChatCompletionRequest) -> None:
+def _derive_from_reasoning_effort(kwargs: dict[str, Any], effort: object) -> None:
+    """Derive the K3 ``thinking`` / ``thinking_effort`` kwargs from a reasoning effort.
+    A no-op when ``kwargs`` turns thinking off. Otherwise ``"none"`` turns
+    thinking off unless ``kwargs`` sets it, ``"low"``, ``"high"`` and ``"max"``
+    set the effort unless ``kwargs`` sets one, and other values (e.g. harmony's
+    ``"medium"``) have no K3 equivalent and leave the template default.
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -213,7 +213,7 @@ These options are set within the YAML file passed to `trtllm-serve` via the `--c
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` modified +148/-0
  - runtime: `tensorrt_llm/serve/extensions/kimi_k3.py` modified +66/-26
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21489 - [None][fix] Kimi-K3: count Responses usage as Chat Completions does

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21489
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `tensorrt_llm/serve/extensions/kimi_k3.py`；关联提交 `b8b29cd05b83`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+725/-49，可读 patch 979 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/extensions/kimi_k3.py` modified +12/-12 (24 lines); hunks: -163,22 +163,22 @@ def dynamic_tools(self, messages: Optional[List[ChatComple...; symbols: dynamic_tools, prompt_tokens_excluded_from_usage，涉及 `dynamic_tools, prompt_tokens_excluded_from_usage`；`docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -215,7 +215,7 @@ When the served model is Kimi K3, `trtllm-serve` applies Kim...。
- 代码 diff 细节:
  - `tensorrt_llm/serve/extensions/kimi_k3.py` modified +12/-12 (24 lines); hunks: -163,22 +163,22 @@ def dynamic_tools(self, messages: Optional[List[ChatComple...; symbols: dynamic_tools, prompt_tokens_excluded_from_usage
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -215,7 +215,7 @@ When the served model is Kimi K3, `trtllm-serve` applies Kim...
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/extensions/kimi_k3.py
@@ -163,22 +163,22 @@ def dynamic_tools(self, messages: Optional[List[ChatCompletionMessageParam]]) ->
-    def prompt_tokens_excluded_from_usage(self, request: ChatCompletionRequest) -> int:
+    def prompt_tokens_excluded_from_usage(
+        self,
+        *,
+        add_generation_prompt: bool,
+        pre_tokenized: bool,
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -215,7 +215,7 @@ When the served model is Kimi K3, `trtllm-serve` applies Kimi/Moonshot API seman
-* **Prompt-token accounting:** reported `usage.prompt_tokens` excludes the trailing 3-token generation channel opener, matching Kimi's reference accounting; the model still consum
+* **Prompt-token accounting:** reported `usage.prompt_tokens` excludes the trailing 3-token generation channel opener, matching Kimi's reference accounting; the model still consum
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/extensions/kimi_k3.py` modified +12/-12
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/extensions/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21505 - [None][test] Add coverage for KimiK3ForConditionalGeneration

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21505
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py`；关联提交 `8b502a8218d3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+137/-0，可读 patch 161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +137/-0 (137 lines); hunks: -13,17 +13,32; -157,5 +172,127 @@ def test_text_only_kimi_linear_checkpoint_flattens(self) -...; symbols: _composite_config, test_text_only_kimi_linear_checkpoint_flattens, test_kimi_k3_forward_with_attached_embeddings，涉及 `_composite_config, test_text_only_kimi_linear_checkpoint_flattens, test_kimi_k3_forward_with_attached_embeddings`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +137/-0 (137 lines); hunks: -13,17 +13,32; -157,5 +172,127 @@ def test_text_only_kimi_linear_checkpoint_flattens(self) -...; symbols: _composite_config, test_text_only_kimi_linear_checkpoint_flattens, test_kimi_k3_forward_with_attached_embeddings
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py
@@ -13,17 +13,32 @@
+import weakref
+import pytest
+import torch
+from _torch.attention.multi_gpu.helix_test_utils import CACHE_TYPE_SELFKONLY, setup_kv_and_metadata
+from tensorrt_llm._torch.configs.kimi_k3 import KimiK3Config
+from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py` modified +137/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_config_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21504 - [None][test] Add coverage for KimiK25ForConditionalGeneration

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21504
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py`；关联提交 `8dc9ef5c2b88`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+131/-6，可读 patch 177 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +130/-6 (136 lines); hunks: -28,11 +28,9; -50,7 +48,10; symbols: _build_hf_config, test_kimi_k25_forward_with_attached_embeddings, forward_attached, TestKimiK25Structure，涉及 `_build_hf_config, test_kimi_k25_forward_with_attached_embeddings, forward_attached`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +130/-6 (136 lines); hunks: -28,11 +28,9; -50,7 +48,10; symbols: _build_hf_config, test_kimi_k25_forward_with_attached_embeddings, forward_attached, TestKimiK25Structure
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_kimi_k25.py
@@ -28,11 +28,9 @@
-NOTE: TestKimiK25Structure does not include forward-pass tests because
-DeepSeek-V3's MLA attention uses fused CUDA kernels with hard-coded tile
-sizes that require production-scale dimensions (hidden_size=7168, 64 heads).
-A model this large cannot be instantiated with random weights in a
-unit-test context without risking C++ kernel aborts.
+The focused forward test retains production MLA dimensions but reduces the
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py` modified +130/-6
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_kimi_k25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21503 - [None][fix] Kimi K2 tool parser: release the arguments of a call that ends the stream

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21503
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；关联提交 `ddc94409bd4b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+472/-96，可读 patch 628 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +176/-89 (265 lines); hunks: -1,4 +1,6; -41,6 +43,9 @@ def __init__(self):; symbols: __init__, detect_and_parse, parse_streaming_increment, _parse_buffered_tool_call，涉及 `__init__, detect_and_parse, parse_streaming_increment`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +176/-89 (265 lines); hunks: -1,4 +1,6; -41,6 +43,9 @@ def __init__(self):; symbols: __init__, detect_and_parse, parse_streaming_increment, _parse_buffered_tool_call
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py
@@ -1,4 +1,6 @@
+# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
@@ -41,6 +43,9 @@ def __init__(self):
+        # Set once the stream reaches its first tool-call token. Like
+        # detect_and_parse, streaming sends no text after that token.
+        self._tool_calls_started = False
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +176/-89
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21399 - [TRTLLM-14978][perf] Kimi-K3 decode attention-residual kernel: CuTe DSL PDL mix with the MoE residual folded in, MXFP8 hand-off to KDA, gated/sigmoid low-M G...

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21399
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.cu`, `cpp/tensorrt_llm/kernels/kimiK3AttnRes/attnResFwdPersistentFused.h`, `tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` 等 14 个文件；关联提交 `c8d72931196a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+4873/-446，可读 patch 6362 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +598/-218 (816 lines); hunks: -82,6 +82,8; -98,6 +100,7; symbols: _is_mla_layer, _read_attn_res_topology, _read_persistent_attn_res, _read_fused_attn_res_max_tokens，涉及 `_is_mla_layer, _read_attn_res_topology, _read_persistent_attn_res`；`tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py` added +1010/-0 (1010 lines); hunks: -0,0 +1,1010; symbols: _f32_immediate, _asm, _asm_se, _iv，涉及 `_f32_immediate, _asm, _asm_se`；`tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py` added +447/-0 (447 lines); hunks: -0,0 +1,447; symbols: _kernel, _inputs, rn, _weights，涉及 `_kernel, _inputs, rn`；`tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_decode_dispatch.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: _max_tokens, _modules, _rows, _close_to_cpp，涉及 `_max_tokens, _modules, _rows`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +598/-218 (816 lines); hunks: -82,6 +82,8; -98,6 +100,7; symbols: _is_mla_layer, _read_attn_res_topology, _read_persistent_attn_res, _read_fused_attn_res_max_tokens
  - `tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py` added +1010/-0 (1010 lines); hunks: -0,0 +1,1010; symbols: _f32_immediate, _asm, _asm_se, _iv
  - `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py` added +447/-0 (447 lines); hunks: -0,0 +1,447; symbols: _kernel, _inputs, rn, _weights
  - `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_decode_dispatch.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: _max_tokens, _modules, _rows, _close_to_cpp
  - `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +80/-8 (88 lines); hunks: -21,7 +21,7; -294,6 +294,10 @@ def projection(name: str, in_features: int, out_features: i...; symbols: projection, _build_decode_kernel_constants, accept_prequantized_qkvg_input, qkvg_takes_prequantized
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -82,6 +82,8 @@
+import enum
+import functools
@@ -98,6 +100,7 @@
+    Sequence,
@@ -112,6 +115,7 @@
+from ..cute_dsl_utils import sm_reserve
diff -- tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py
@@ -0,0 +1,1010 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi-K3 decode attention-residual mix + RMSNorm (+ residual add) with a PDL prologue.
+Runs on SM100, SM103 and SM107: the kernel uses no tensor-core instructions and portable cluster
+sizes.
+For ``M`` tokens of hidden size ``H``, ``N - 1`` snapshot rows ``block[n]`` and the layer row
diff -- tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py
@@ -0,0 +1,447 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +598/-218; `tensorrt_llm/_torch/kernels/blackwell/kimi_k3_attn_res.py` added +1010/-0; `tensorrt_llm/_torch/modules/kimi_kda/kimi_kda_mixer.py` modified +80/-8
  - tests: `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py` added +447/-0; `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_decode_dispatch.py` added +445/-0; `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_persistent_sm_reserve.py` added +87/-0; `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py` modified +60/-5; `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_op.py` modified +58/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_decode_dispatch.py`, `tests/unittest/_torch/modules/kimi_k3_attn_res/test_attn_res_persistent_sm_reserve.py`, `tests/unittest/_torch/modeling/test_kimi_k3_helix_a2a.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21012 - [None][feat] Dense DWDP for Kimi-K3 context servers and a balanced DWDP expert partition

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21012
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` 等 9 个文件；关联提交 `abb78b8afdfd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 94 个文件，+16233/-1308，可读 patch 19910 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +133/-1 (134 lines); hunks: -126,6 +126,7; -2376,13 +2377,66 @@ def forward(; symbols: forward, KimiLinearDecoderLayer, __init__, dense_dwdp_roots，涉及 `forward, KimiLinearDecoderLayer, __init__`；`tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2 (15 lines); hunks: -1729,8 +1729,19 @@ def mm_token_ids(self) -> torch.Tensor:; symbols: mm_token_ids, load_weights，涉及 `mm_token_ids, load_weights`；`tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py` added +410/-0 (410 lines); hunks: -0,0 +1,410; symbols: _kimi_config, _model_config, _CpuMlaMixer, __init__，涉及 `_kimi_config, _model_config, _CpuMlaMixer`；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +3/-1 (4 lines); hunks: -57,7 +57,7 @@ environment:; -124,7 +124,9 @@ worker_config:。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +133/-1 (134 lines); hunks: -126,6 +126,7; -2376,13 +2377,66 @@ def forward(; symbols: forward, KimiLinearDecoderLayer, __init__, dense_dwdp_roots
  - `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2 (15 lines); hunks: -1729,8 +1729,19 @@ def mm_token_ids(self) -> torch.Tensor:; symbols: mm_token_ids, load_weights
  - `tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py` added +410/-0 (410 lines); hunks: -0,0 +1,410; symbols: _kimi_config, _model_config, _CpuMlaMixer, __init__
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +3/-1 (4 lines); hunks: -57,7 +57,7 @@ environment:; -124,7 +124,9 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` modified +3/-1 (4 lines); hunks: -58,7 +58,7 @@ environment:; -125,7 +125,9 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -126,6 +126,7 @@
+from ..modules.dwdp.dense.manager import get_global_dense_dwdp_manager
@@ -2376,13 +2377,66 @@ def forward(
+# ---------------------------------------------------------------------------
+# Dense DWDP: the tables its setup reads off every decoder layer.
+# ---------------------------------------------------------------------------
+# Plain attributes (a tensor, or a tuple of tensors) under the dense roots that dense DWDP may
diff -- tensorrt_llm/_torch/models/modeling_kimi_k25.py
@@ -1729,8 +1729,19 @@ def mm_token_ids(self) -> torch.Tensor:
-    def load_weights(self, weights) -> None:
-        """Load vision + projector + LLM weights from checkpoint."""
+    def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
+        """Load vision + projector + LLM weights from checkpoint.
+        Raises:
+            RuntimeError: Dense DWDP is active on the text model; nothing is loaded.
diff -- tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py
@@ -0,0 +1,410 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +133/-1; `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +13/-2
  - tests: `tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py` added +410/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +3/-1; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` modified +3/-1; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +3/-1; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con220_ctx16_dwdp16_gen1_helix16_bs128_dspark6_ccb-NIXL.yaml` modified +3/-1; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con63_ctx16_dwdp16_gen3_helix16_bs4_dspark7_ccb-NIXL.yaml` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modules/dwdp/test_dense_kimi_hooks.py`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_agentx_con138_ctx16_dwdp16_gen3_helix8_bs16_dspark5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21400 - [TRTLLM-14978][perf] Kimi-K3 MoE decode front: routing + moe_sort in one launch, CuTe router logits, router-first order, NVFP4 latent_down epilogue

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21400
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_router_logits.py` 等 9 个文件；关联提交 `2f528b21d8b2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+5381/-908，可读 patch 7707 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +355/-32 (387 lines); hunks: -90,12 +90,13; -144,7 +145,7; symbols: _cublas_sm_limit, _MoEFrontPlan, KimiK3MoEGate, __init__，涉及 `_cublas_sm_limit, _MoEFrontPlan, KimiK3MoEGate`；`tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` added +1142/-0 (1142 lines); hunks: -0,0 +1,1142; symbols: _low_bits_mask, _bit, _max_u32, _warp_inclusive_sum，涉及 `_low_bits_mask, _bit, _max_u32`；`tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py` added +436/-0 (436 lines); hunks: -0,0 +1,436; symbols: _mma_bf16, _st_async_v4_f32, _ldg_v4_b32_if, KimiK3RouterLogitsKernel，涉及 `_mma_bf16, _st_async_v4_f32, _ldg_v4_b32_if`；`tests/unittest/_torch/moe/test_kimi_k3_route_sort.py` added +316/-0 (316 lines); hunks: -0,0 +1,316; symbols: _module, _logits, _route, _noaux，涉及 `_module, _logits, _route`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +355/-32 (387 lines); hunks: -90,12 +90,13; -144,7 +145,7; symbols: _cublas_sm_limit, _MoEFrontPlan, KimiK3MoEGate, __init__
  - `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` added +1142/-0 (1142 lines); hunks: -0,0 +1,1142; symbols: _low_bits_mask, _bit, _max_u32, _warp_inclusive_sum
  - `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py` added +436/-0 (436 lines); hunks: -0,0 +1,436; symbols: _mma_bf16, _st_async_v4_f32, _ldg_v4_b32_if, KimiK3RouterLogitsKernel
  - `tests/unittest/_torch/moe/test_kimi_k3_route_sort.py` added +316/-0 (316 lines); hunks: -0,0 +1,316; symbols: _module, _logits, _route, _noaux
  - `tests/unittest/_torch/kernels/parallel/test_kimi_k3_router_logits.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: _capability, _kernel_module, _hidden, _gate
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -90,12 +90,13 @@
-from contextlib import ExitStack
+from contextlib import ExitStack, contextmanager
+    Iterator,
@@ -144,7 +145,7 @@
-from ..utils import AuxStreamType
+from ..utils import AuxStreamType, Fp4QuantizedTensor
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py
@@ -0,0 +1,1142 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Ungrouped ``noaux_tc`` top-16 routing + ``moe_sort`` in one launch (SM100/SM103/SM107).
+:class:`NoauxTcRouteSortKernel` replaces ``noaux_tc_op`` (one group) -> ``moe_sort`` for decode
+batches by one launch on a cluster of eight small CTAs, so the routing occupies few SMs next to
+the side-stream kernels it runs with.
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py
@@ -0,0 +1,436 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +355/-32; `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` added +1142/-0; `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_router_logits.py` added +436/-0
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_route_sort.py` added +316/-0; `tests/unittest/_torch/kernels/parallel/test_kimi_k3_router_logits.py` added +175/-0; `tests/unittest/_torch/modeling/test_kimi_k3_moe_front.py` added +166/-0; `tests/unittest/_torch/moe/test_kimi_k3_mlp.py` modified +80/-8; `tests/unittest/_torch/moe/test_kimi_k3_moe_gate.py` modified +45/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_kimi_k3_route_sort.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_router_logits.py`, `tests/unittest/_torch/modeling/test_kimi_k3_moe_front.py`, `tests/unittest/_torch/moe/test_kimi_k3_mlp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21911 - [None][test] Place the Kimi K3 unit tests by scope

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21911
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_construction.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_step.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/_k3_source_checks.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3_ctm_gemv/test_k3_ctm_gemv.py` 等 90 个文件；关联提交 `00b59a491841`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 141 个文件，+3885/-3820，可读 patch 9266 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py` renamed +48/-385 (433 lines); hunks: -1,13 +1,12; -20,16 +19,12; symbols: _err, STEPS, load, _decode_moe_layer，涉及 `_err, STEPS, load`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py` removed +0/-422 (422 lines); hunks: -1,422 +0,0; symbols: _metadata, test_pure_decode_steps, test_short_steps_are_small_only, test_other_steps_take_the_generic_path，涉及 `_metadata, test_pure_decode_steps, test_short_steps_are_small_only`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py` added +394/-0 (394 lines); hunks: -0,0 +1,394; symbols: _decode_moe_layer, zeros, check_decode_moe_from_model_parameters, _rand_mxfp4，涉及 `_decode_moe_layer, zeros, check_decode_moe_from_model_parameters`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_tp16_moetp16ep1_decode_gemv.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _weight, _rows, _check_product, _rel_err，涉及 `_weight, _rows, _check_product`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py` renamed +48/-385 (433 lines); hunks: -1,13 +1,12; -20,16 +19,12; symbols: _err, STEPS, load, _decode_moe_layer
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py` removed +0/-422 (422 lines); hunks: -1,422 +0,0; symbols: _metadata, test_pure_decode_steps, test_short_steps_are_small_only, test_other_steps_take_the_generic_path
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py` added +394/-0 (394 lines); hunks: -0,0 +1,394; symbols: _decode_moe_layer, zeros, check_decode_moe_from_model_parameters, _rand_mxfp4
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_tp16_moetp16ep1_decode_gemv.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: _weight, _rows, _check_product, _rel_err
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_step.py` added +307/-0 (307 lines); hunks: -0,0 +1,307; symbols: step_metadata, check_pure_decode_step, check_short_step_is_small_only, check_step_takes_the_generic_path
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py
@@ -1,13 +1,12 @@
-"""The Kimi K3 target's decode-path collectives (``decode_comm.py`` of ``kimi_k3_mxfp4__sm_100__tp16_moetp4ep4``)
-against its built-in path, at W ranks of one GB200 tray (default 4), at the TP16 per-rank shapes.
+"""The Kimi K3 targets' decode-path collective checks (a target's ``decode_comm.py``) against the built-in path, at W
+ranks of one GB200 tray (default 4), at the TP16 per-rank shapes. Each target's launcher,
+``<target test dir>/_kimi_k3_decode_comm_<target>_op_matrix.py``, runs them on its own ``modeling`` module (which
+binds the target's ``decode_comm``, ``decode_moe`` and ``spec_worker``) with the steps and checks the target serves:
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py
@@ -1,422 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-"""How the Kimi K3 target classifies a step for its decode kernels (host-side, no GPU): ``decode_step`` of
-``kimi_k3_mxfp4__sm_100__tp16_moetp4ep4``, the attention-residual epilogue ceiling it sets, and the one path each
-route target's text model runs for a step."""
-import types
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py
@@ -0,0 +1,394 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py` renamed +48/-385; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py` removed +0/-422; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py` added +394/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_tp16_moetp16ep1_decode_gemv.py` added +341/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_step.py` added +307/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_head_gemv.py` removed +0/-266
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_decode_comm_checks.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_modeling_v2_kimi_k3_decode_step.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/_kimi_k3_decode_comm_tp16_moetp4ep4_op_matrix.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/test_tp16_moetp16ep1_decode_gemv.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21832 - [None][test] Remove GLM-5, Qwen3 and DSV4-Pro gen_only perf-sanity cases; add MiniMax-M3, Kimi-K3 and GLM-5.3-Flash cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21832
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`；关联提交 `c4f5a1685c27`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+528/-276，可读 patch 1171 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +4/-3 (7 lines); hunks: -1,8 +1,8; -12,7 +12,8；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,8 +1,8; -13,7 +13,7。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml` added +102/-0 (102 lines); hunks: -0,0 +1,102
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +4/-3 (7 lines); hunks: -1,8 +1,8; -12,7 +12,8
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` modified +3/-3 (6 lines); hunks: -1,8 +1,8; -13,7 +13,7
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml
@@ -0,0 +1,102 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Kimi K3 (MXFP4) modeling_v2 low-latency decode on 16 GB200 GPUs (4 nodes, one
+# NVLink domain), 1k1k. Two cases, one per kimi_k3_vl modeling_v2 target:
+# TP16 attention with MoE TP4xEP4 and DSpark 7 drafts (6 accepted, forced), and
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml
@@ -1,8 +1,8 @@
-# Kimi-K3 NVFP4 + DSpark decode at a fixed long context, for the gen_only_no_context
-# lane: one helix (CP8) gen worker on 2 GB300 nodes decodes 16 requests of exactly
+# Kimi-K3 NVFP4 + DSpark decode at a fixed long context. In the gen_only_no_context
+# lane, one helix (CP8) gen worker on 2 GB300 nodes decodes 16 requests of exactly
@@ -12,7 +12,8 @@
-# gen_only_no_context.
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml
@@ -1,8 +1,8 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml` added +102/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml` modified +4/-3; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/aggregated/kimi_k3_mxfp4_mv2_4_nodes_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con16_ctx16_dwdp16_gen1_helix8_bs16_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k3-fp4-dspark_160k1k_con32_ctx16_dwdp16_gen1_helix16_bs32_dspark6_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21625 - [None][fix] Kimi-K3 tool parser: warn only when a call names no declared tool

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21625
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`；关联提交 `8ce63652ff86`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+74/-1，可读 patch 96 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +14/-1 (15 lines); hunks: -51,6 +51,19 @@ def _parse_attrs(header: str) -> Dict[str, str]:; -250,7 +263,7 @@ def _parse_tools_section(self, section: str, tools: List[Too...; symbols: _parse_attrs, _names_declared_tool, KimiK3ToolParser, _parse_tools_section，涉及 `_parse_attrs, _names_declared_tool, KimiK3ToolParser`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +14/-1 (15 lines); hunks: -51,6 +51,19 @@ def _parse_attrs(header: str) -> Dict[str, str]:; -250,7 +263,7 @@ def _parse_tools_section(self, section: str, tools: List[Too...; symbols: _parse_attrs, _names_declared_tool, KimiK3ToolParser, _parse_tools_section
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -51,6 +51,19 @@ def _parse_attrs(header: str) -> Dict[str, str]:
+def _names_declared_tool(name: str, tool_indices: Dict[str, int]) -> bool:
+    """Whether ``name`` is a declared tool's name or the bare name of exactly one.
+    A namespaced tool is declared qualified (``functions.exec``) and called by
+    its bare name (``exec``) too, which identifies it as long as no other
+    declared tool has that bare name.
+    """
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +14/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22168 - [None][test] Add coverage for KimiLinearForCausalLM

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22168
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`；关联提交 `6ccd7b1ca4a0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+122/-0，可读 patch 133 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +122/-0 (122 lines); hunks: -26,6 +26,7; -496,3 +497,124 @@ def test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefi...; symbols: test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefix_matches_huggingface, test_kimi_linear_forward_matches_reference, normalize，涉及 `test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefix_matches_huggingface, test_kimi_linear_forward_matches_reference, normalize`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +122/-0 (122 lines); hunks: -26,6 +26,7; -496,3 +497,124 @@ def test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefi...; symbols: test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefix_matches_huggingface, test_kimi_linear_forward_matches_reference, normalize
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_kimi_k3_mla.py
@@ -26,6 +26,7 @@
+from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
@@ -496,3 +497,124 @@ def test_k3_mla_nvfp4_kv_chunked_prefill_with_cached_prefix_matches_huggingface(
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
+@torch.no_grad()
+def test_kimi_linear_forward_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
+    monkeypatch.setenv("TLLM_FMHA_LIBS", "fallback")
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +122/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21959 - [None][feat] Run Kimi K3 shared experts through the SM107 MXFP8 FC12 kernel

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21959
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `examples/kimi_k3/run_eval_kimi_k3.sbatch`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py`；关联提交 `b9a6b5b5040c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+8815/-10，可读 patch 2628 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +71/-6 (77 lines); hunks: -139,6 +139,7; -180,6 +181,10; symbols: _has_weights, _convert_shared_experts_to_mxfp8, _convert_moe_mlps_to_fp8_weight_read, _shared_sms_now，涉及 `_has_weights, _convert_shared_experts_to_mxfp8, _convert_moe_mlps_to_fp8_weight_read`；`tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py` modified +32/-1 (33 lines); hunks: -16,9 +16,10; -118,3 +119,33 @@ def test_situ_and_mul_cuda_graph_capture():; symbols: test_situ_and_mul_cuda_graph_capture, test_situ_kernel_reads_interleaved_gate_up，涉及 `test_situ_and_mul_cuda_graph_capture, test_situ_kernel_reads_interleaved_gate_up`；`docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +2/-0 (2 lines); hunks: -218,6 +218,8 @@ When the served model is Kimi K3, `trtllm-serve` applies Kim...；`examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +2/-0 (2 lines); hunks: -349,6 +349,8 @@ srun --mpi=pmix \。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +71/-6 (77 lines); hunks: -139,6 +139,7; -180,6 +181,10; symbols: _has_weights, _convert_shared_experts_to_mxfp8, _convert_moe_mlps_to_fp8_weight_read, _shared_sms_now
  - `tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py` modified +32/-1 (33 lines); hunks: -16,9 +16,10; -118,3 +119,33 @@ def test_situ_and_mul_cuda_graph_capture():; symbols: test_situ_and_mul_cuda_graph_capture, test_situ_kernel_reads_interleaved_gate_up
  - `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +2/-0 (2 lines); hunks: -218,6 +218,8 @@ When the served model is Kimi K3, `trtllm-serve` applies Kim...
  - `examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +2/-0 (2 lines); hunks: -349,6 +349,8 @@ srun --mpi=pmix \
  - `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +1/-0 (1 lines); hunks: -309,6 +309,7 @@ def _model(; symbols: _model
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -139,6 +139,7 @@
+from ..modules.mxfp8_fused_mlp import Mxfp8SharedExpertMLP
@@ -180,6 +181,10 @@
+# On SM107 with the CuTe DSL Rubin package, runs the replicated (attention-DP)
+# shared experts on packed MXFP8 weights (fused FC12 for large eager batches,
+# two MXFP8 GEMMs otherwise). Experts it cannot take keep their previous path.
+_KIMI_K3_MXFP8_SHARED_EXPERT_ENV = "KIMI_K3_MXFP8_SHARED_EXPERT"
diff -- tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py
@@ -16,9 +16,10 @@
+import triton
-from tensorrt_llm._torch.modules.situ import SituAndMul
+from tensorrt_llm._torch.modules.situ import SituAndMul, situ_and_mul_kernel
@@ -118,3 +119,33 @@ def test_situ_and_mul_cuda_graph_capture():
+@requires_cuda
+@pytest.mark.parametrize("num_tokens,intermediate_size", [(1, 64), (7, 3072)])
diff -- docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md
@@ -218,6 +218,8 @@ When the served model is Kimi K3, `trtllm-serve` applies Kimi/Moonshot API seman
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +71/-6
  - tests: `tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py` modified +32/-1; `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +1/-0
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +2/-0; `examples/kimi_k3/run_eval_kimi_k3.sbatch` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/moe/test_kimi_k3_situ_and_mul.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22078 - [https://nvbugs/7023200][fix] Enable FP4 MLA on SM100/SM103, preserve Kimi KV policy and fixed cache budget

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22078
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py`, `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`；关联提交 `268643600212`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 51 个文件，+2387/-1669，可读 patch 6193 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +58/-16 (74 lines); hunks: -15,11 +15,12; -233,6 +234,44 @@ def _k3_mla_test_config(gate: bool, num_mla_layers: int = 1...; symbols: _k3_mla_test_config, test_mla_layerwise_weight_config_preserves_kv_precision, _relative_l2, _load_mla_checkpoint_every_layer，涉及 `_k3_mla_test_config, test_mla_layerwise_weight_config_preserves_kv_precision, _relative_l2`；`tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +5/-0 (5 lines); hunks: -185,6 +185,11 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +58/-16 (74 lines); hunks: -15,11 +15,12; -233,6 +234,44 @@ def _k3_mla_test_config(gate: bool, num_mla_layers: int = 1...; symbols: _k3_mla_test_config, test_mla_layerwise_weight_config_preserves_kv_precision, _relative_l2, _load_mla_checkpoint_every_layer
  - `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +5/-0 (5 lines); hunks: -185,6 +185,11 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling/test_kimi_k3_mla.py
@@ -15,11 +15,12 @@
-from tensorrt_llm._torch.attention.backends.fp4_mla import (
-    FP4_MLA_TOKENS_PER_BLOCK,
-    _cutedsl_backend_available,
-)
+from tensorrt_llm._torch.attention.backends.fp4_mla import FP4_MLA_TOKENS_PER_BLOCK
+from tensorrt_llm._torch.attention.backends.fp4_mla.config import (
diff -- tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py
@@ -185,6 +185,11 @@ def __init__(
+        # Keep this layer's KV-cache precision: a layer-wise quant config would
+        # replace it with its projection's config, and exclude_modules with the
+        # global kv_cache_quant_algo (apply_quant_config_exclude_modules).
+        self._skip_layerwise_quant_config = True
+        self._preserve_kv_cache_quant_algo = True
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_mla.py` modified +58/-16
  - runtime: `tensorrt_llm/_torch/modules/kimi_k3_mla/kimi_k3_mla_attention.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22330 - [None][fix] Kimi-K3: stop skipping the decode-kernel prewarm

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22330
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py`, `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`；关联提交 `41a68be78d4b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+38/-2，可读 patch 65 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +1/-1 (2 lines); hunks: -3213,7 +3213,7 @@ def _prewarm_k3_moe_front_kernels(self) -> int:; symbols: _prewarm_k3_moe_front_kernels, prewarm_decode_kernels，涉及 `_prewarm_k3_moe_front_kernels, prewarm_decode_kernels`；`tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` modified +36/-0 (36 lines); hunks: -1,6 +1,8; -86,3 +88,37 @@ def test_kimi_k3_routed_expert_exclusion_outranks_the_checkpo...; symbols: test_kimi_k3_routed_expert_exclusion_outranks_the_checkpoint_entry, test_kimi_k3_moe_front_prewarm_compiles_sort_routing_for_the_moe_runtime, compile_routing，涉及 `test_kimi_k3_routed_expert_exclusion_outranks_the_checkpoint_entry, test_kimi_k3_moe_front_prewarm_compiles_sort_routing_for_the_moe_runtime, compile_routing`；`tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` modified +1/-1 (2 lines); hunks: -1046,7 +1046,7 @@ def precompile(num_experts: int, use_pdl: bool = TRTLLM_EN...; symbols: precompile，涉及 `precompile`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +1/-1 (2 lines); hunks: -3213,7 +3213,7 @@ def _prewarm_k3_moe_front_kernels(self) -> int:; symbols: _prewarm_k3_moe_front_kernels, prewarm_decode_kernels
  - `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` modified +36/-0 (36 lines); hunks: -1,6 +1,8; -86,3 +88,37 @@ def test_kimi_k3_routed_expert_exclusion_outranks_the_checkpo...; symbols: test_kimi_k3_routed_expert_exclusion_outranks_the_checkpoint_entry, test_kimi_k3_moe_front_prewarm_compiles_sort_routing_for_the_moe_runtime, compile_routing
  - `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` modified +1/-1 (2 lines); hunks: -1046,7 +1046,7 @@ def precompile(num_experts: int, use_pdl: bool = TRTLLM_EN...; symbols: precompile
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -3213,7 +3213,7 @@ def _prewarm_k3_moe_front_kernels(self) -> int:
-            compiled += kimi_k3_routing.precompile(self.num_experts)
+            compiled += kimi_k3_routing.precompile(runtime.num_experts)
diff -- tests/unittest/_torch/modeling/test_kimi_linear_modeling.py
@@ -1,6 +1,8 @@
+from types import SimpleNamespace
@@ -86,3 +88,37 @@ def test_kimi_k3_routed_expert_exclusion_outranks_the_checkpoint_entry() -> None
+def test_kimi_k3_moe_front_prewarm_compiles_sort_routing_for_the_moe_runtime(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
+    """The decode-kernel prewarm compiles the sorting-routing kernels for the routed-expert
diff -- tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py
@@ -1046,7 +1046,7 @@ def precompile(num_experts: int, use_pdl: bool = TRTLLM_ENABLE_PDL) -> int:
-    if not supports_device(torch.cuda.current_device()):
+    if not _is_supported_device(torch.cuda.current_device()):
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +1/-1; `tensorrt_llm/_torch/moe/kernels/blackwell/kimi_k3_routing.py` modified +1/-1
  - tests: `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py` modified +36/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_linear_modeling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21996 - [None][feat] Kimi K3 NVFP4 on Rubin (SM107): four modeling_v2 targets

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21996
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/kda_metadata.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/multi_stream.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/parallel.py` 等 278 个文件；关联提交 `134e90552fbb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 301 个文件，+77515/-108，可读 patch 55260 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_mufu16.py` added +9003/-0 (9003 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/k3_fp8w_lowm_gemm.py` added +4493/-0 (4493 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` added +3972/-0 (3972 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` added +2644/-0 (2644 lines)。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_mufu16.py` added +9003/-0 (9003 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/k3_fp8w_lowm_gemm.py` added +4493/-0 (4493 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` added +3972/-0 (3972 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` added +2644/-0 (2644 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/drafter.py` added +2595/-0 (2595 lines)
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py
@@ -0,0 +1,2048 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""KV-only FP4 MLA generation cache update of K3's fused query.
+:func:`fp4_mla_kv_append_generation` is the FP4 MLA backend's fused generation cache update
+(RoPE on the new K tail, FP4 tiles, HP ring, V scales and packed V) without the query rows: it
+prepares the packed-Q buffers of a query of ``num_q_heads`` heads on ``metadata.fp4_mla_state``
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_packed_reduce.py
@@ -0,0 +1,1887 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CuTe DSL task plan and split reduction of K3's packed FP4 MLA decode.
+The plan and reduction of the packed decode kernel in ``fp4_mla_mufu16`` (same directory): the
+kernel stores partials by plan slot (ordered plans) and optionally as normalized FP16, so its plan
+and reduction are these and not the FP4 MLA backend's.
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail.py
@@ -0,0 +1,1818 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_mufu16.py` added +9003/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/k3_fp8w_lowm_gemm.py` added +4493/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` added +3972/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` added +2644/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/drafter.py` added +2595/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py` added +2048/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_mufu16.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/k3_fp8w_lowm_gemm.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22545 - [None][fix] Kimi K3 Modeling V2: follow the FP4 MLA backend API on main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22545
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_fp4_mla_decode.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` 等 8 个文件；关联提交 `927978a3fd91`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+46/-565，可读 patch 814 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` modified +4/-298 (302 lines); hunks: -2,16 +2,15; -2349,296 +2348,3 @@ def _fp4_mla_generation_fused_qk_rope_cache_update_kernel(; symbols: _fp4_mla_generation_fused_qk_rope_cache_update_kernel, _fp4_pack_low_nibbles, _fp4_pack_high_nibbles, _fp4_mla_attention_v_repack_kernel，涉及 `_fp4_mla_generation_fused_qk_rope_cache_update_kernel, _fp4_pack_low_nibbles, _fp4_pack_high_nibbles`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py` modified +2/-233 (235 lines); hunks: -7,7 +7,8; -16,7 +17,6; symbols: scatter_fp4_mla_kv_cache, load_fp4_mla_chunked_kv_cache, _select_triton_block_v，涉及 `scatter_fp4_mla_kv_cache, load_fp4_mla_chunked_kv_cache, _select_triton_block_v`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py` modified +28/-14 (42 lines); hunks: -5,8 +5,9; -32,12 +33,7; symbols: test_copied_definitions_match_their_sources，涉及 `test_copied_definitions_match_their_sources`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py` modified +0/-19 (19 lines); hunks: -43,7 +43,6; -57,7 +56,6; symbols: _scatter_generation_kv_only，涉及 `_scatter_generation_kv_only`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` modified +4/-298 (302 lines); hunks: -2,16 +2,15; -2349,296 +2348,3 @@ def _fp4_mla_generation_fused_qk_rope_cache_update_kernel(; symbols: _fp4_mla_generation_fused_qk_rope_cache_update_kernel, _fp4_pack_low_nibbles, _fp4_pack_high_nibbles, _fp4_mla_attention_v_repack_kernel
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py` modified +2/-233 (235 lines); hunks: -7,7 +7,8; -16,7 +17,6; symbols: scatter_fp4_mla_kv_cache, load_fp4_mla_chunked_kv_cache, _select_triton_block_v
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py` modified +28/-14 (42 lines); hunks: -5,8 +5,9; -32,12 +33,7; symbols: test_copied_definitions_match_their_sources
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py` modified +0/-19 (19 lines); hunks: -43,7 +43,6; -57,7 +56,6; symbols: _scatter_generation_kv_only
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_fp4_mla_decode.py` modified +5/-0 (5 lines); hunks: -238,6 +238,7 @@ def packed_plan_geometry(; -338,6 +339,7 @@ def backend_plan_geometry(; symbols: packed_plan_geometry, backend_plan_geometry, _run_packed_decode
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py
@@ -2,16 +2,15 @@
-Contents: Triton kernels and JIT helpers of the FP4 MLA cache update, chunked gather, FP8 context block table
-and V-packed cache repack.
+Contents: Triton kernels and JIT helpers of the FP4 MLA cache update, chunked gather and FP8
+context block table.
-``test_modeling_v2_k3_fp4_mla_copies.py`` checks each definition against its source.
+``test_modeling_v2_k3_fp4_mla_copies.py`` checks each definition against its source, except the
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py
@@ -7,7 +7,8 @@
-``test_modeling_v2_k3_fp4_mla_copies.py`` checks each definition against its source.
+``test_modeling_v2_k3_fp4_mla_copies.py`` checks each definition against its source, except the
+definitions the family owns (listed there).
@@ -16,7 +17,6 @@
-import triton.language as tl
@@ -44,7 +44,6 @@
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py
@@ -5,8 +5,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_kernels.py` modified +4/-298; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_k3_fp4_mla_cache.py` modified +2/-233; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kv_append.py` modified +0/-19; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/_fp4_mla_decode.py` modified +5/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py` modified +28/-14; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +3/-1; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py` modified +2/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_plan_splits.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_modeling_v2_k3_fp4_mla_copies.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_plan_splits.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22615 - [https://nvbugs/7088415][fix] Raise Kimi K3 NVFP4 DEP8 memory gate

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22615
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `3e7b8b7c893a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+3/-4，可读 patch 35 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_kimi3.py` modified +2/-2 (4 lines); hunks: -216,7 +216,7 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:; -227,7 +227,7 @@ def test_gsm8k_nvfp4_dep8(self, monkeypatch: pytest.MonkeyPa...; symbols: test_gpqa_diamond_w4a16_mxfp4, memory, test_gsm8k_nvfp4_dep8, test_gsm8k_nvfp4_kv_dep8，涉及 `test_gpqa_diamond_w4a16_mxfp4, memory, test_gsm8k_nvfp4_dep8`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_kimi3.py` modified +2/-2 (4 lines); hunks: -216,7 +216,7 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:; -227,7 +227,7 @@ def test_gsm8k_nvfp4_dep8(self, monkeypatch: pytest.MonkeyPa...; symbols: test_gpqa_diamond_w4a16_mxfp4, memory, test_gsm8k_nvfp4_dep8, test_gsm8k_nvfp4_kv_dep8
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -216,7 +216,7 @@ def test_gpqa_diamond_w4a16_mxfp4(self) -> None:
-    @pytest.mark.skip_less_device_memory(250000)
+    @pytest.mark.skip_less_device_memory(270000)
@@ -227,7 +227,7 @@ def test_gsm8k_nvfp4_dep8(self, monkeypatch: pytest.MonkeyPatch) -> None:
-    @pytest.mark.skip_less_device_memory(250000)
+    @pytest.mark.skip_less_device_memory(270000)
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/accuracy/test_kimi3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22247 - [TRTLLM-17793][chore] Build the Kimi K3 Modeling V2 targets without Modeling V1 model code

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22247
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/attn_res.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/csrc/CMakeLists.txt`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/csrc/k3AttnResDecode.cu`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/csrc/k3AttnResDecode.h` 等 232 个文件；关联提交 `e6ecd280fd1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 262 个文件，+32536/-10121，可读 patch 41054 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/modeling.py` modified +191/-2618 (2809 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/modeling.py` modified +212/-2534 (2746 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/drafter.py` added +1718/-0 (1718 lines); hunks: -0,0 +1,1718; symbols: resolve_attention_backend, DraftRope, __init__, _read，涉及 `resolve_attention_backend, DraftRope, __init__`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/spec_worker.py` removed +0/-1350 (1350 lines); hunks: -1,1350 +0,0; symbols: _takes_ctx_rows_start_cls, _takes_ctx_rows_start, dflash_ctx_rows_kwargs, capture_view，涉及 `_takes_ctx_rows_start_cls, _takes_ctx_rows_start, dflash_ctx_rows_kwargs`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/modeling.py` modified +191/-2618 (2809 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/modeling.py` modified +212/-2534 (2746 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/drafter.py` added +1718/-0 (1718 lines); hunks: -0,0 +1,1718; symbols: resolve_attention_backend, DraftRope, __init__, _read
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/spec_worker.py` removed +0/-1350 (1350 lines); hunks: -1,1350 +0,0; symbols: _takes_ctx_rows_start_cls, _takes_ctx_rows_start, dflash_ctx_rows_kwargs, capture_view
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/mla.py` added +1295/-0 (1295 lines); hunks: -0,0 +1,1295; symbols: _core_inplace, _IdentityRope, __init__, get
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/drafter.py
@@ -0,0 +1,1718 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The DSpark drafter from a standalone GQA checkpoint (a Qwen3-shaped backbone, e.g. RadixArk-Kimi-K3-DSpark), built
+from operations.
+Per layer: RMSNorm, the fused q / k / v projection, the q / k RMSNorm with NeoX RoPE, block attention over the request's
+paged context and its own block, the output projection and its TP all-reduce, RMSNorm, the SiLU-and-mul MLP and its
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/spec_worker.py
@@ -1,1350 +0,0 @@
-# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-# SPDX-License-Identifier: Apache-2.0
-import functools
-import inspect
-from typing import Optional
-import torch
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/mla.py
@@ -0,0 +1,1295 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/modeling.py` modified +191/-2618; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/modeling.py` modified +212/-2534; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/drafter.py` added +1718/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp16ep1/spec_worker.py` removed +0/-1350; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/mla.py` added +1295/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/csrc/k3AttnResPersistent.cu` added +1186/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_kimi_k3_routing.py` added +1168/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_kimi_k3_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22689 - [https://nvbugs/7125857][fix] Update K3 Helix probe for the shared KV gate

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22689
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`；关联提交 `1a4d62cd9f39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +1/-1 (2 lines); hunks: -370,7 +370,7 @@ def test_dspark_latent_cache_helix_mapping():; symbols: test_dspark_latent_cache_helix_mapping，涉及 `test_dspark_latent_cache_helix_mapping`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +1/-1 (2 lines); hunks: -370,7 +370,7 @@ def test_dspark_latent_cache_helix_mapping():; symbols: test_dspark_latent_cache_helix_mapping
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py
@@ -370,7 +370,7 @@ def test_dspark_latent_cache_helix_mapping():
-            KvCacheCreator._dflash_unify_blocker
+            KvCacheCreator._dflash_shared_unify_blocker
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22685 - [https://nvbugs/7125691][fix] Restore the Kimi K3 KDA reference helpers used by test_kda_prefill.py

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22685
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py`；关联提交 `0f88f9f82b10`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+51/-1，可读 patch 72 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py` modified +51/-1 (52 lines); hunks: -1,6 +1,13; -10,6 +17,26; symbols: kimi_k3_inputs, unit, cu_seqlens_of, recurrent_reference，涉及 `kimi_k3_inputs, unit, cu_seqlens_of`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py` modified +51/-1 (52 lines); hunks: -1,6 +1,13; -10,6 +17,26; symbols: kimi_k3_inputs, unit, cu_seqlens_of, recurrent_reference
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py
@@ -1,6 +1,13 @@
-"""Kimi K3's KDA prefill constants and comparison helpers, for the ``ssm/kda_prefill`` entry test."""
+"""Kimi K3's KDA prefill inputs and an fp64 token-by-token reference, for the ssm/ prefill entry tests.
+``test_modeling_v2_kda_prefill.py`` uses the constants and comparison helpers; ``test_kda_prefill.py`` also uses
+``kimi_k3_inputs`` and ``recurrent_reference``.
+"""
+import math
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py` modified +51/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/ssm/_kda_reference.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22793 - [https://nvbugs/7135748][fix] Declare helix_global_kv_lens in K3 spec-head test metadata

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22793
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py`；关联提交 `46b9a5897a72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py` modified +2/-0 (2 lines); hunks: -49,6 +49,7 @@ def buffer(dtype, fill):; -188,6 +189,7 @@ def _step_metadata(num_ctx, num_ctx_tokens, num_gen, num_chu...; symbols: buffer, _step_metadata，涉及 `buffer, _step_metadata`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py` modified +2/-0 (2 lines); hunks: -49,6 +49,7 @@ def buffer(dtype, fill):; -188,6 +189,7 @@ def _step_metadata(num_ctx, num_ctx_tokens, num_gen, num_chu...; symbols: buffer, _step_metadata
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py
@@ -49,6 +49,7 @@ def buffer(dtype, fill):
+        helix_global_kv_lens=None,
@@ -188,6 +189,7 @@ def _step_metadata(num_ctx, num_ctx_tokens, num_gen, num_chunked, helix, gen_pos
+    md.helix_global_kv_lens = None
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_spec/test_k3_spec_decode_head.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22322 - [None][fix] Preserve FP32 split-K accumulation for Kimi SM107

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22322
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py`；关联提交 `82a96dae7223`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+363/-157，可读 patch 850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py` modified +11/-16 (27 lines); hunks: -16,9 +16,6; -38,6 +35,7; symbols: kernel_impl，涉及 `kernel_impl`；`tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py` modified +190/-0 (190 lines); hunks: -24,6 +24,7; -80,6 +81,195 @@ def test_forward_matches_bf16(m, out_features, in_features):; symbols: test_forward_matches_bf16, test_fine_grained_mxfp8_preserves_cancellation, test_fine_grained_mxfp8_tactics_match_reference, run_direct，涉及 `test_forward_matches_bf16, test_fine_grained_mxfp8_preserves_cancellation, test_fine_grained_mxfp8_tactics_match_reference`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py` modified +11/-16 (27 lines); hunks: -16,9 +16,6; -38,6 +35,7; symbols: kernel_impl
  - `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py` modified +190/-0 (190 lines); hunks: -24,6 +24,7; -80,6 +81,195 @@ def test_forward_matches_bf16(m, out_features, in_features):; symbols: test_forward_matches_bf16, test_fine_grained_mxfp8_preserves_cancellation, test_fine_grained_mxfp8_tactics_match_reference, run_direct
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py
@@ -16,9 +16,6 @@
-``tests/.../ops/gemm/test_k3_mxfp8_gemm_fp8_out_source.py`` checks that the two copied methods are
-the shared ones apart from those changes.
@@ -38,6 +35,7 @@
+    _retire_tmem_loads,
@@ -616,6 +614,8 @@ def kernel_impl(
+        # Initialize the allocator before the warp roles diverge.
diff -- tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py
@@ -24,6 +24,7 @@
+from tensorrt_llm._torch.autotuner import AutoTuner, NvMMHConfig
@@ -80,6 +81,195 @@ def test_forward_matches_bf16(m, out_features, in_features):
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
+@RUBIN
+@pytest.mark.parametrize(
+    "m,n,k",
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_gemm/mxfp8_fp8_out_gemm.py` modified +11/-16
  - tests: `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py` modified +190/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22570 - [None][test] Fix the Kimi K3 tests that follow the hybrid manager push-down

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22570
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py`；关联提交 `dca8ae5c61ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+30/-28，可读 patch 109 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +13/-15 (28 lines); hunks: -304,34 +304,32 @@ def test_dspark_unified_draft_cache_probes_on_the_k3_hybri...; symbols: test_dspark_unified_draft_cache_probes_on_the_k3_hybrid_manager, test_kda_inforward_snapshot_plan_on_the_private_metadata，涉及 `test_dspark_unified_draft_cache_probes_on_the_k3_hybrid_manager, test_kda_inforward_snapshot_plan_on_the_private_metadata`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py` modified +12/-12 (24 lines); hunks: -309,31 +309,31 @@ def test_fp4_mla_probe_on_the_family_mla_state():; symbols: test_fp4_mla_probe_on_the_family_mla_state, test_kda_inforward_snapshot_plan_on_the_private_metadata，涉及 `test_fp4_mla_probe_on_the_family_mla_state, test_kda_inforward_snapshot_plan_on_the_private_metadata`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py` modified +5/-1 (6 lines); hunks: -151,11 +151,15 @@ def test_inforward_split():; symbols: test_inforward_split, _fake_mamba_prepare，涉及 `test_inforward_split, _fake_mamba_prepare`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +13/-15 (28 lines); hunks: -304,34 +304,32 @@ def test_dspark_unified_draft_cache_probes_on_the_k3_hybri...; symbols: test_dspark_unified_draft_cache_probes_on_the_k3_hybrid_manager, test_kda_inforward_snapshot_plan_on_the_private_metadata
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py` modified +12/-12 (24 lines); hunks: -309,31 +309,31 @@ def test_fp4_mla_probe_on_the_family_mla_state():; symbols: test_fp4_mla_probe_on_the_family_mla_state, test_kda_inforward_snapshot_plan_on_the_private_metadata
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py` modified +5/-1 (6 lines); hunks: -151,11 +151,15 @@ def test_inforward_split():; symbols: test_inforward_split, _fake_mamba_prepare
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py
@@ -304,34 +304,32 @@ def test_dspark_unified_draft_cache_probes_on_the_k3_hybrid_manager():
-    """In-forward KDA snapshots (context, block reuse): ``KimiK3HybridCacheManager`` plans them
-    whenever main's KDA kernels are present, whatever the model, and
-    ``finish_inforward_snapshots`` then commits the prefix from the live slot and copies the
-    staging rows back. ``Mamba2Metadata.prepare`` hands the plan to
-    ``_prepare_inforward_split``, which the family's step metadata (``common/kda_metadata``, the
-    ``mamba_metadata_cls`` of every target) turns into a ``kda_snapshot`` plan on the live slots
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py
@@ -309,31 +309,31 @@ def test_fp4_mla_probe_on_the_family_mla_state():
-    """In-forward KDA snapshots (context, block reuse): ``Mamba2Metadata.prepare`` hands the plan
-    to ``_prepare_inforward_split``, which the step metadata of the dep16 model
-    (``K3MambaMetadata``) turns into a ``kda_snapshot`` plan on the live slots with the plan's
-    staging rows; the KDA layers read those rows through ``inforward_snapshot_stage_views``."""
+    """In-forward KDA snapshots (context, block reuse): ``GDNMambaMetadata.prepare`` hands the
+    plan of main's in-forward snapshots to ``_prepare_inforward_split``, which the step metadata
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py
@@ -151,11 +151,15 @@ def test_inforward_split():
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py` modified +13/-15; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py` modified +12/-12; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/test_dep16_k3_engine_probes.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/common/test_k3_kda_metadata.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21111 - [None][fix] serve: take Kimi-K3 chat prompt ids from its renderer; count_tokens matches usage

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21111
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/extensions/kimi_k3.py`；关联提交 `dc684099db20`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+675/-38，可读 patch 954 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/extensions/kimi_k3.py` modified +1/-1 (2 lines); hunks: -141,7 +141,7 @@ def validate_kimi_dynamic_tools(request: ChatCompletionReque...; symbols: validate_kimi_dynamic_tools, KimiK3ServingExtension，涉及 `validate_kimi_dynamic_tools, KimiK3ServingExtension`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/extensions/kimi_k3.py` modified +1/-1 (2 lines); hunks: -141,7 +141,7 @@ def validate_kimi_dynamic_tools(request: ChatCompletionReque...; symbols: validate_kimi_dynamic_tools, KimiK3ServingExtension
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/extensions/kimi_k3.py
@@ -141,7 +141,7 @@ def validate_kimi_dynamic_tools(request: ChatCompletionRequest) -> None:
-    render_version = 2
+    render_version = 3
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/extensions/kimi_k3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/extensions/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22660 - [TRTLLM-17818][feat] Kimi K3.1 Pro modeling_v2: MXFP4 and NVFP4 targets for GB300 and Vera Rubin

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22660
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md`, `examples/configs/curated/kimi-k3.1-pro-dep16-dflash2.yaml`, `tensorrt_llm/_torch/configs/kimi_k31.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/config.py` 等 705 个文件；关联提交 `aae8e8c5a139`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 774 个文件，+164770/-249，可读 patch 117330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` added +7210/-0 (7210 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_10x__default/modeling.py` added +6620/-0 (6620 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` added +6427/-0 (6427 lines)；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` added +5161/-0 (5161 lines)。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` added +7210/-0 (7210 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_10x__default/modeling.py` added +6620/-0 (6620 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` added +6427/-0 (6427 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` added +5161/-0 (5161 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/gvr_topk_decode.py` added +5026/-0 (5026 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` added +7210/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_10x__default/modeling.py` added +6620/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` added +6427/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` added +5161/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/gvr_topk_decode.py` added +5026/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/modeling.py` added +4848/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22736 - [#22735][fix] Kimi K2 tool parser: skip a call to an undeclared function in streaming too

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22736
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；关联提交 `57e1f30de8a8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+51/-0，可读 patch 77 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +13/-0 (13 lines); hunks: -170,6 +170,19 @@ def _parse_buffered_tool_call(self) -> List[ToolCallItem]:; symbols: _parse_buffered_tool_call，涉及 `_parse_buffered_tool_call`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +13/-0 (13 lines); hunks: -170,6 +170,19 @@ def _parse_buffered_tool_call(self) -> List[ToolCallItem]:; symbols: _parse_buffered_tool_call
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py
@@ -170,6 +170,19 @@ def _parse_buffered_tool_call(self) -> List[ToolCallItem]:
+        if not self.current_tool_name_sent and function_name not in self._tool_indices:
+            # Use the same call boundary as the whole-text parser, including
+            # recovery when a malformed call precedes a complete call.
+            complete = self.tool_call_regex.search(current_text, match.start())
+            if complete is None:
+                return []
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py` modified +13/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/tool_parser/kimi_k2_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21588 - [TRTLLM-16731][perf] Read Kimi-Linear expert shards with pread into pinned host buffers

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21588
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `fe3b5ddcbb48`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+759/-7，可读 patch 817 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-7 (20 lines); hunks: -107,7 +107,6; -146,6 +145,7; symbols: load_weights, _validate_checkpoint_keys, load_experts_from_weights, load_expert_file，涉及 `load_weights, _validate_checkpoint_keys, load_experts_from_weights`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-7 (20 lines); hunks: -107,7 +107,6; -146,6 +145,7; symbols: load_weights, _validate_checkpoint_keys, load_experts_from_weights, load_expert_file
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -107,7 +107,6 @@
-from safetensors import safe_open
@@ -146,6 +145,7 @@
+from .checkpoints.hf.pinned_safetensors import PinnedSafetensorsFile
@@ -4006,6 +4006,14 @@ def load_weights(self, weights: Dict[str, torch.Tensor]) -> None:
+            # With the copies done, return the expert stream's cached pinned
+            # blocks to the OS so the rank does not keep its peak page-locked
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +13/-7
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22932 - [None][test] Retire Kimi-K2.5 & Ministral-8B tests, move Mistral-Large-3 to post-merge, and deduplicate Kimi K3 suites

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22932
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/test_kimi_k3_specdec.py`；关联提交 `6199456c0e1a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+33/-484，可读 patch 761 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/test_kimi_k3_specdec.py` modified +2/-2 (4 lines); hunks: -13,7 +13,7; -73,7 +73,7 @@ def _find_lfs_pointer_files(ckpt):; symbols: _find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity，涉及 `_find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity`。
- 代码 diff 细节:
  - `tests/integration/defs/test_kimi_k3_specdec.py` modified +2/-2 (4 lines); hunks: -13,7 +13,7; -73,7 +73,7 @@ def _find_lfs_pointer_files(ckpt):; symbols: _find_lfs_pointer_files, test_kimi_k3_sa_specdec_logits_parity
- 关键代码摘录:

```diff
diff -- tests/integration/defs/test_kimi_k3_specdec.py
@@ -13,7 +13,7 @@
-checkpoint is absent: the test is CI-listed (GB300 post-merge), and a
+checkpoint is absent: the test is CI-listed (GB300 pre-merge, B200 post-merge), and a
@@ -73,7 +73,7 @@ def _find_lfs_pointer_files(ckpt):
-    # Hard failure, not a skip: on the post-merge stage a skip is
+    # Hard failure, not a skip: on CI stages a skip is
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/test_kimi_k3_specdec.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/test_kimi_k3_specdec.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22400 - [None][feat] Support DSpark confidence scheduling for Kimi K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22400
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `examples/kimi_k3/README.md`, `examples/kimi_k3/dspark_confidence_tep8.yaml`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py`, `tensorrt_llm/_torch/models/modeling_kimi_k25.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` 等 11 个文件；关联提交 `df16faeaaf1b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+2156/-687，可读 patch 3745 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `examples/models/core/deepseek_v4/README.md` modified +7/-4 (11 lines); hunks: -564,10 +564,13 @@ attention DP it raised throughput in 14 of 16 settings at...；`tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +9/-0 (9 lines); hunks: -471,6 +471,15 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalG...; symbols: KimiK3ForConditionalGeneration, supports_ragged_verification, get_recurrent_state_spec，涉及 `KimiK3ForConditionalGeneration, supports_ragged_verification, get_recurrent_state_spec`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py` modified +7/-1 (8 lines); hunks: -209,7 +209,13 @@ def test_weight_load_matches_main(pair):; symbols: test_weight_load_matches_main，涉及 `test_weight_load_matches_main`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py` modified +2/-5 (7 lines); hunks: -27,11 +27,8。
- 代码 diff 细节:
  - `examples/models/core/deepseek_v4/README.md` modified +7/-4 (11 lines); hunks: -564,10 +564,13 @@ attention DP it raised throughput in 14 of 16 settings at...
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +9/-0 (9 lines); hunks: -471,6 +471,15 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalG...; symbols: KimiK3ForConditionalGeneration, supports_ragged_verification, get_recurrent_state_spec
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py` modified +7/-1 (8 lines); hunks: -209,7 +209,13 @@ def test_weight_load_matches_main(pair):; symbols: test_weight_load_matches_main
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py` modified +2/-5 (7 lines); hunks: -27,11 +27,8
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_drafter.py` modified +5/-1 (6 lines); hunks: -356,7 +356,11 @@ def test_weight_load_matches_stock(drafters, name):; symbols: test_weight_load_matches_stock
- 关键代码摘录:

```diff
diff -- examples/models/core/deepseek_v4/README.md
@@ -564,10 +564,13 @@ attention DP it raised throughput in 14 of 16 settings at batch sizes 8 to 64, b
-Confidence scheduling requires the embedded DeepSeek-V4 DSpark drafter, padded CUDA graphs,
-PP=1 and CP=1. Guided decoding, LoRA, per-request logits post-processors, per-layer dynamic EPLB,
-heuristic sparse top-k, the acceptance-rate gate (`acceptance_rate_window_size` /
-`acceptance_rate_threshold`) and non-greedy rejection draft sampling are rejected.
+Confidence scheduling requires a target validated for it: DeepSeek-V4 with its embedded DSpark
+drafter, or Kimi K3 with a standalone drafter (see the
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py
@@ -471,6 +471,15 @@ class KimiK3ForConditionalGeneration(KimiK25ForConditionalGeneration):
+    @classmethod
+    def supports_ragged_verification(cls, model_config: ModelConfig[PretrainedConfig]) -> bool:
+        """Validated with the standalone DSpark drafter.
+        Declared on this wrapper rather than on the text backbone, so a target that
+        subclasses the backbone and brings its own speculative worker does not inherit it.
+        """
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py
@@ -209,7 +209,13 @@ def test_weight_load_matches_main(pair):
```

- 提取文件（未人工审阅）:
  - docs: `examples/models/core/deepseek_v4/README.md` modified +7/-4
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +9/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py` modified +2/-5; `tensorrt_llm/_torch/models/modeling_kimi_k25.py` modified +4/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py` modified +7/-1; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_drafter.py` modified +5/-1; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +201/-1; `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py` modified +74/-9
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_mla_drafter.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_mxfp4__sm_100__tp16_moetp4ep4/test_modeling_v2_kimi_k3_drafter.py`, `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py`, `tests/unittest/_torch/speculative/hw_agnostic/test_kimi_k3_dspark_semantics.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22953 - [https://nvbugs/7125714][fix] Align the K3 FP4 MLA test fixture with the current Fp4MlaState

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22953
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py`；关联提交 `1ac0cc000938`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+5/-11，可读 patch 47 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py` modified +4/-1 (5 lines); hunks: -307,7 +307,10 @@ def _assert_close_rows(got, ref):; symbols: _assert_close_rows，涉及 `_assert_close_rows`；`tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py` modified +1/-0 (1 lines); hunks: -239,6 +239,7 @@ def _fp4_case(n, kv, seed):; symbols: _fp4_case，涉及 `_fp4_case`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py` modified +4/-1 (5 lines); hunks: -307,7 +307,10 @@ def _assert_close_rows(got, ref):; symbols: _assert_close_rows
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py` modified +1/-0 (1 lines); hunks: -239,6 +239,7 @@ def _fp4_case(n, kv, seed):; symbols: _fp4_case
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py
@@ -307,7 +307,10 @@ def _assert_close_rows(got, ref):
-    assert float(relative.max()) < 0.05, float(relative.max())
+    # The two kernels quantize the softmax probabilities to FP4 and sum them at different
+    # precisions: over random inputs the worst row of a case is up to ~6% apart, the median
+    # row about 1%.
+    assert float(relative.max()) < 0.08, float(relative.max())
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py
@@ -239,6 +239,7 @@ def _fp4_case(n, kv, seed):
+    state.generation_max_pages = stride
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py` modified +4/-1; `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_decode.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_mla_q/test_k3_mla_q_fused.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23164 - [None][fix] Fix Kimi K3.1 draft history under overlap

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23164
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`；关联提交 `27907c44e70e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+92/-19，可读 patch 204 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +58/-11 (69 lines); hunks: -15,6 +15,9; -73,17 +76,11 @@ def test_draft_history_refuses_invalid_ranges(valid_length,...; symbols: test_draft_history_refuses_invalid_ranges, _FakeManager, __init__, set_draft_history，涉及 `test_draft_history_refuses_invalid_ranges, _FakeManager, __init__`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py` modified +28/-7 (35 lines); hunks: -12,8 +12,8; -71,6 +71,8 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _store_prefill_context, _drop_overflowing_chunk, _after_context_chunk，涉及 `__init__, _store_prefill_context, _drop_overflowing_chunk`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +6/-1 (7 lines); hunks: -137,14 +137,19 @@ def is_ready(self) -> bool:; symbols: is_ready, publish，涉及 `is_ready, publish`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +58/-11 (69 lines); hunks: -15,6 +15,9; -73,17 +76,11 @@ def test_draft_history_refuses_invalid_ranges(valid_length,...; symbols: test_draft_history_refuses_invalid_ranges, _FakeManager, __init__, set_draft_history
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py` modified +28/-7 (35 lines); hunks: -12,8 +12,8; -71,6 +71,8 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, _store_prefill_context, _drop_overflowing_chunk, _after_context_chunk
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +6/-1 (7 lines); hunks: -137,14 +137,19 @@ def is_ready(self) -> bool:; symbols: is_ready, publish
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py
@@ -15,6 +15,9 @@
+from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.unified_draft_cache_worker import (
+    UnifiedDraftCacheWorkerMixin,
+)
@@ -73,17 +76,11 @@ def test_draft_history_refuses_invalid_ranges(valid_length, position, match):
-class _FakeManager:
-    def __init__(self, request_ids):
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py
@@ -12,8 +12,8 @@
-* after each step, queues the histories on the manager, which publishes them once the step's forward is done
-  (``snapshot_managed_draft_history``);
+* after each step, publishes context-chunk histories on the host and queues the device histories for publication
+  once the forward is done (``snapshot_managed_draft_history``);
@@ -71,6 +71,8 @@ def __init__(self, *args, **kwargs) -> None:
+        # Per-forward context histories, cleared at prepare and consumed at snapshot.
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py
@@ -137,14 +137,19 @@ def is_ready(self) -> bool:
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +58/-11
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py` modified +28/-7; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23084 - [None][fix] Support canonical image placeholder on tokenized Kimi K3 / K3.1 prompts

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23084
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py`, `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py`, `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py`；关联提交 `3b9cc67dcf9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+770/-21，可读 patch 893 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` added +253/-0 (253 lines); hunks: -0,0 +1,253; symbols: as_pil_image, _unwrap_tokenizer, _image_placeholder_str, _added_vocab，涉及 `as_pil_image, _unwrap_tokenizer, _image_placeholder_str`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py` modified +236/-0 (236 lines); hunks: -245,3 +245,239 @@ def test_media_token_without_image_is_rejected():; symbols: test_media_token_without_image_is_rejected, _fake_kimi_processor, encode, decode，涉及 `test_media_token_without_image_is_rejected, _fake_kimi_processor, encode`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py` modified +10/-12 (22 lines); hunks: -24,13 +24,15; -48,21 +50,11; symbols: _as_pil_image, moonvit_max_image_grid, K31InputProcessor，涉及 `_as_pil_image, moonvit_max_image_grid, K31InputProcessor`；`tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +5/-1 (6 lines); hunks: -55,6 +55,7; -421,7 +422,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, KimiK3InputProcessor，涉及 `__init__, KimiK3InputProcessor`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` added +253/-0 (253 lines); hunks: -0,0 +1,253; symbols: as_pil_image, _unwrap_tokenizer, _image_placeholder_str, _added_vocab
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py` modified +236/-0 (236 lines); hunks: -245,3 +245,239 @@ def test_media_token_without_image_is_rejected():; symbols: test_media_token_without_image_is_rejected, _fake_kimi_processor, encode, decode
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py` modified +10/-12 (22 lines); hunks: -24,13 +24,15; -48,21 +50,11; symbols: _as_pil_image, moonvit_max_image_grid, K31InputProcessor
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +5/-1 (6 lines); hunks: -55,6 +55,7; -421,7 +422,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, KimiK3InputProcessor
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/kimi_k3_processor_utils.py
@@ -0,0 +1,253 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py
@@ -245,3 +245,239 @@ def test_media_token_without_image_is_rejected():
+# ---------------------------------------------------------------------------
+# Tokenized prompt <|media_pad|> and <|kimi_image_placeholder|> expansion
+# ---------------------------------------------------------------------------
+_KIMI_TOKENS = {
+    "<|begin_of_text|>": 163584,
+    "<|sep|>": 163588,
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py
@@ -24,13 +24,15 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` added +253/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py` modified +10/-12; `tensorrt_llm/_torch/models/modeling_kimi_k3_vl.py` modified +5/-1
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py` modified +236/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_input_processor.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23279 - [TRTLLM-18378][fix] Import TransformersTokenizer from tensorrt_llm.tokenizer in kimi_k3_processor_utils

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23279
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py`；关联提交 `e9be04b4f482`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` modified +1/-1 (2 lines); hunks: -23,8 +23,8。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` modified +1/-1 (2 lines); hunks: -23,8 +23,8
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/kimi_k3_processor_utils.py
@@ -23,8 +23,8 @@
-from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
+from tensorrt_llm.tokenizer import TransformersTokenizer
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/kimi_k3_processor_utils.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #20717 - [TRTLLM-16725][refactor] Move Kimi K3 weight loading into modeling_kimi_k3_loader.py

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20717
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py`, `tensorrt_llm/_torch/models/modeling_kimi_linear.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py`, `tests/unittest/_torch/kernels/parallel/test_kimi_k3_fp8_weight_read_linear.py`, `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` 等 9 个文件；关联提交 `8396088c460a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+1863/-1684，可读 patch 3975 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-1632 (1653 lines); hunks: -84,32 +84,26; -127,15 +121,10; symbols: _apply_attn_res_add_and_rmsnorm, _gate_up_ckpt_keys, _shard_head_major_param, _helix_cp_v_b_shard，涉及 `_apply_attn_res_add_and_rmsnorm, _gate_up_ckpt_keys, _shard_head_major_param`；`tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py` added +1387/-0 (1387 lines); hunks: -0,0 +1,1387; symbols: _has_weights, _convert_shared_experts_to_mxfp8, _gate_up_ckpt_keys, _shard_head_major_param，涉及 `_has_weights, _convert_shared_experts_to_mxfp8, _gate_up_ckpt_keys`；`tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` modified +35/-6 (41 lines); hunks: -12,6 +12,7; -68,19 +69,31 @@ def _config(; symbols: _config, load_mla_checkpoint, _weights, test_checkpoint_loads_fp8_mla_values，涉及 `_config, load_mla_checkpoint, _weights`；`tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +14/-10 (24 lines); hunks: -13,14 +13,18; -379,7 +383,7 @@ def test_kda_load_preserves_checkpoint_shards_and_fused_outp...; symbols: test_kda_load_preserves_checkpoint_shards_and_fused_outputs, test_mla_load_preserves_checkpoint_and_absorption_pairs, test_checkpoint_projection_gemms_use_checkpoint_scales，涉及 `test_kda_load_preserves_checkpoint_shards_and_fused_outputs, test_mla_load_preserves_checkpoint_and_absorption_pairs, test_checkpoint_projection_gemms_use_checkpoint_scales`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-1632 (1653 lines); hunks: -84,32 +84,26; -127,15 +121,10; symbols: _apply_attn_res_add_and_rmsnorm, _gate_up_ckpt_keys, _shard_head_major_param, _helix_cp_v_b_shard
  - `tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py` added +1387/-0 (1387 lines); hunks: -0,0 +1,1387; symbols: _has_weights, _convert_shared_experts_to_mxfp8, _gate_up_ckpt_keys, _shard_head_major_param
  - `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` modified +35/-6 (41 lines); hunks: -12,6 +12,7; -68,19 +69,31 @@ def _config(; symbols: _config, load_mla_checkpoint, _weights, test_checkpoint_loads_fp8_mla_values
  - `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +14/-10 (24 lines); hunks: -13,14 +13,18; -379,7 +383,7 @@ def test_kda_load_preserves_checkpoint_shards_and_fused_outp...; symbols: test_kda_load_preserves_checkpoint_shards_and_fused_outputs, test_mla_load_preserves_checkpoint_and_absorption_pairs, test_checkpoint_projection_gemms_use_checkpoint_scales
  - `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` modified +5/-5 (10 lines); hunks: -246,7 +246,7 @@ def fake_repurpose(self_mapping):; -273,8 +273,8 @@ def parameters(self):; symbols: fake_repurpose, _capture_run_concurrently, parameters
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -84,32 +84,26 @@
-import gc
-import json
-import threading
-import weakref
-from contextlib import ExitStack, contextmanager
+from contextlib import contextmanager
diff -- tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py
@@ -0,0 +1,1387 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Weight loading for the Kimi K3 text model, `KimiLinearForCausalLM`.
+`KimiLinearForCausalLM` inherits the methods of `KimiK3WeightLoaderMixin`.
+``modeling_kimi_linear.py`` keeps the model structure and the forward pass,
+and this file keeps the code that turns checkpoint tensors into the model's
diff -- tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py
@@ -12,6 +12,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +21/-1632; `tensorrt_llm/_torch/models/modeling_kimi_k3_loader.py` added +1387/-0
  - tests: `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py` modified +35/-6; `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py` modified +14/-10; `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py` modified +5/-5; `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py` modified +6/-4; `tests/unittest/_torch/kernels/parallel/test_kimi_k3_attn_res_decode.py` modified +4/-2; `tests/unittest/_torch/modules/kimi_kda/test_kimi_kda_fused_verify_parity.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_kimi_k3_checkpoint.py`, `tests/unittest/_torch/modeling/test_kimi_linear_checkpoint.py`, `tests/unittest/_torch/modeling/test_kimi_linear_helix_mappings.py`, `tests/unittest/_torch/moe/test_kimi_k3_situ_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23350 - [None][test] Remove hard-coded Kimi K3 DSpark pytest timeout

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23350
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_kimi3.py`；关联提交 `900e20d1ad94`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+0/-1，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_kimi3.py` modified +0/-1 (1 lines); hunks: -602,7 +602,6 @@ def _assert_logits_processor(llm: LLM) -> None:; symbols: _assert_logits_processor，涉及 `_assert_logits_processor`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_kimi3.py` modified +0/-1 (1 lines); hunks: -602,7 +602,6 @@ def _assert_logits_processor(llm: LLM) -> None:; symbols: _assert_logits_processor
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_kimi3.py
@@ -602,7 +602,6 @@ def _assert_logits_processor(llm: LLM) -> None:
-@pytest.mark.timeout(3600)
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_kimi3.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/accuracy/test_kimi3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23243 - [None][perf] Make Kimi K3.1 large-bucket MegaMoE tactics opt-in

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23243
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py`；关联提交 `fc4f3b584755`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+134/-9，可读 patch 346 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py` modified +63/-4 (67 lines); hunks: -11,6 +11,7; -21,6 +22,9; symbols: _Engine, __init__, module, query，涉及 `_Engine, __init__, module`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py` modified +41/-1 (42 lines); hunks: -19,11 +19,13; -42,6 +44,21; symbols: megamoe_ep_group, rubin_megamoe_workspace, megamoe_bucket，涉及 `megamoe_ep_group, rubin_megamoe_workspace, megamoe_bucket`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py` modified +10/-1 (11 lines); hunks: -31,7 +31,7; -58,6 +58,7 @@ class MegaMoeBucket(NamedTuple):; symbols: MegaMoeBucket, MegaMoeWorkspace, build_workspace，涉及 `MegaMoeBucket, MegaMoeWorkspace, build_workspace`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py` modified +63/-4 (67 lines); hunks: -11,6 +11,7; -21,6 +22,9; symbols: _Engine, __init__, module, query
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py` modified +41/-1 (42 lines); hunks: -19,11 +19,13; -42,6 +44,21; symbols: megamoe_ep_group, rubin_megamoe_workspace, megamoe_bucket
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py` modified +10/-1 (11 lines); hunks: -31,7 +31,7; -58,6 +58,7 @@ class MegaMoeBucket(NamedTuple):; symbols: MegaMoeBucket, MegaMoeWorkspace, build_workspace
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py
@@ -11,6 +11,7 @@
+import ast
@@ -21,6 +22,9 @@
+from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.ops.moe.rubin_megamoe import (
+    rubin_megamoe_workspace,
+)
@@ -45,21 +49,27 @@ class _Engine:
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py
@@ -19,11 +19,13 @@
+import os
+from tensorrt_llm.logger import logger
@@ -42,6 +44,21 @@
+_LARGE_TACTIC_ENV = "TRTLLM_K31_MEGAMOE_LARGE_TACTIC"
+_LARGE_BUCKET_TACTIC = (
+    [256, 256, 256],
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py
@@ -31,7 +31,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py` modified +63/-4
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py` modified +41/-1; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py` modified +10/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_megamoe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23309 - [None][test] Replace Kimi K3 SM107 GSM8K entries with VR200 8k1k QA perf configs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23309
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con20_ctx16_dwdp16_gen1_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con8_ctx16_dwdp16_gen1_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` 等 7 个文件；关联提交 `e48813e30eec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+382/-417，可读 patch 1070 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py` modified +22/-13 (35 lines); hunks: -2,8 +2,8; -24,21 +24,32; symbols: test_each_recipe_role_routes_to_its_target, test_context_servers_of_a_dwdp12_recipe_route_to_tp1, test_other_layouts_get_no_target, test_fp8_kv_no_spec_and_non_nvfp4_experts_get_no_target，涉及 `test_each_recipe_role_routes_to_its_target, test_context_servers_of_a_dwdp12_recipe_route_to_tp1, test_other_layouts_get_no_target`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md` modified +11/-4 (15 lines); hunks: -85,7 +85,14 @@ Kimi K3 SM107 constants: kimi_k3_nvfp4__sm_107__ ( ): = ,；`tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +181/-0 (181 lines); hunks: -0,0 +1,181；`tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` renamed +46/-31 (77 lines); hunks: -1,44 +1,66; -63,24 +85,20 @@ worker_config:。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py` modified +22/-13 (35 lines); hunks: -2,8 +2,8; -24,21 +24,32; symbols: test_each_recipe_role_routes_to_its_target, test_context_servers_of_a_dwdp12_recipe_route_to_tp1, test_other_layouts_get_no_target, test_fp8_kv_no_spec_and_non_nvfp4_experts_get_no_target
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md` modified +11/-4 (15 lines); hunks: -85,7 +85,14 @@ Kimi K3 SM107 constants: kimi_k3_nvfp4__sm_107__ ( ): = ,
  - `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +181/-0 (181 lines); hunks: -0,0 +1,181
  - `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` renamed +46/-31 (77 lines); hunks: -1,44 +1,66; -63,24 +85,20 @@ worker_config:
  - `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con8_ctx16_dwdp16_gen1_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` renamed +46/-30 (76 lines); hunks: -1,44 +1,67; -63,24 +86,20 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py
@@ -2,8 +2,8 @@
-The layouts come from the perf-sanity deployments of the SM107 targets
-(``tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_gsm8k_*.yaml``): each
+The layouts come from the QA multi-node disaggregated deployments of the SM107 targets
+(``tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_*.yaml``): each
@@ -24,21 +24,32 @@
-_RECIPES = _REPO / "tests/scripts/perf-sanity/disaggregated"
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md
@@ -85,7 +85,14 @@ Kimi K3 SM107 constants: kimi_k3_nvfp4__sm_107__<layout> (<n>): <field>=<value>,
-- **Accuracy.** `tests/integration/defs/accuracy/modeling_v2/kimi_k3_vl/<target>/`: full GSM8K
-  through the disaggregated perf-sanity harness, one deployment per case (context servers on the
-  tp1 target, generation on one of the other three), listed in
-  `tests/integration/test_lists/qa/llm_perf_multinode.txt`.
+- **Multi-node disaggregated perf.** QA runs 8k1k disaggregated deployments under
+  `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_*.yaml` (context servers on
diff -- tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,181 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py` modified +22/-13; `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +181/-0; `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` renamed +46/-31; `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con8_ctx16_dwdp16_gen1_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` renamed +46/-30; `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con20_ctx16_dwdp16_gen1_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` renamed +46/-29; `tests/scripts/perf/disaggregated/gb300_kimi-k3-fp4-nvfp4kv_8k1k_con512_ctx1_dep16_gen1_dep16_eplb0_mtp0_ccb-NIXL.yaml` modified +6/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md` modified +11/-4
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_con8_ctx16_dwdp16_gen1_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23209 - [None][fix] Order all math warps' TMEM loads before the dealloc in the Kimi K3.1 Rubin paged MQA-logits kernel

- 状态/时间: merged / 2026-12-07T17:03:39Z

Kimi K3.1 Rubin FP8 分页 MQA logits 内核可能在其他 math warp 尚未完成读取时由 warp 0 释放 TMEM。现在各线程先 fence 自己的异步读取，再让 256 个 math 线程汇合后释放。验证应在 SM107 对同一批分页形状重复计算并比对 logits。

`tmem_dealloc_barrier.arrive_and_wait()` · [改动源码: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/rubin_fp8_paged_mqa_logits.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/446547a9fb598edd1e16907cefb4a0fc888ac155/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/rubin_fp8_paged_mqa_logits.py) · [完整补丁 32 行，1 个文件，+13/−1](https://github.com/NVIDIA/TensorRT-LLM/pull/23209/files)

### PR #23210 - [None][fix] Acquire at cluster scope on the DSMEM mailbox waits of the Kimi K3.1 Rubin router and push GEMMs

- 状态/时间: merged / 2026-12-07T17:03:39Z

对端 CTA 在 cluster 作用域完成 DSMEM 邮箱写入，接收端也要在相同作用域获取数据。Kimi Rubin 路由、主模型和草稿模型的 push GEMM 以 cluster 作用域轮询屏障，再对共享 cluster 内存执行 acquire fence。验证须同时重复运行主模型和草稿专家路径并对齐输出。

`prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)` · [改动源码: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_router_exact.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/1630830bc18bf952a77743fbdc3358b31adeb128/tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_router_exact.py) · [完整补丁 114 行，3 个文件，+43/−3](https://github.com/NVIDIA/TensorRT-LLM/pull/23210/files)

### PR #23405 - [None][feat] Kimi K3.1 SM107 DEP16: static expert placement from moe_config.load_balancer

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23405
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`；关联提交 `4f036f4957bd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+384/-24，可读 patch 589 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py` modified +158/-0 (158 lines); hunks: -12,6 +12,7; -280,3 +281,160 @@ def test_dep16_keeps_target_and_draft_projections_bf16(mon...; symbols: test_dep16_keeps_target_and_draft_projections_bf16, _shifted_placement, _experts, _sources，涉及 `test_dep16_keeps_target_and_draft_projections_bf16, _shifted_placement, _experts`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py` modified +102/-16 (118 lines); hunks: -9,6 +9,11; -21,15 +26,16; symbols: Dims, dims, expert_placement, _w1_mxfp8，涉及 `Dims, dims, expert_placement`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +59/-8 (67 lines); hunks: -45,7 +45,8; -604,6 +605,39 @@ def static_placement_mismatch(config, num_experts: int) ->...; symbols: static_placement_mismatch, _dep16_placement_mismatch, _dep_perf_mismatch, _draft_schedule_mismatch，涉及 `static_placement_mismatch, _dep16_placement_mismatch, _dep_perf_mismatch`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +59/-0 (59 lines); hunks: -47,6 +47,7; -1062,6 +1063,53 @@ def test_an_aggregated_server_takes_the_generation_role(r...; symbols: test_an_aggregated_server_takes_the_generation_role, test_specialized_refusals, test_dep16_takes_a_static_expert_placement，涉及 `test_an_aggregated_server_takes_the_generation_role, test_specialized_refusals, test_dep16_takes_a_static_expert_placement`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py` modified +158/-0 (158 lines); hunks: -12,6 +12,7; -280,3 +281,160 @@ def test_dep16_keeps_target_and_draft_projections_bf16(mon...; symbols: test_dep16_keeps_target_and_draft_projections_bf16, _shifted_placement, _experts, _sources
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py` modified +102/-16 (118 lines); hunks: -9,6 +9,11; -21,15 +26,16; symbols: Dims, dims, expert_placement, _w1_mxfp8
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +59/-8 (67 lines); hunks: -45,7 +45,8; -604,6 +605,39 @@ def static_placement_mismatch(config, num_experts: int) ->...; symbols: static_placement_mismatch, _dep16_placement_mismatch, _dep_perf_mismatch, _draft_schedule_mismatch
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +59/-0 (59 lines); hunks: -47,6 +47,7; -1062,6 +1063,53 @@ def test_an_aggregated_server_takes_the_generation_role(r...; symbols: test_an_aggregated_server_takes_the_generation_role, test_specialized_refusals, test_dep16_takes_a_static_expert_placement
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` modified +6/-0 (6 lines); hunks: -4777,6 +4777,12 @@ def __init__(self, model_config: ModelConfig, vision_conf...; symbols: __init__
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py
@@ -12,6 +12,7 @@
+import re
@@ -280,3 +281,160 @@ def test_dep16_keeps_target_and_draft_projections_bf16(monkeypatch, role):
+def _shifted_placement(layers=_LAYERS["moe"], shift: int = 7, placed=None):
+    """A static expert placement of ``layers``: slot ``s`` of a ``placed`` layer ``i`` (all by
+    default) holds expert ``(s + shift * i) % 896``, the other layers keep the identity."""
+    from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py
@@ -9,6 +9,11 @@
+A static expert placement (``moe_config.load_balancer``) names the checkpoint expert of every
+global expert slot of a MoE layer; rank ``r`` holds slots ``[56 r, 56 r + 56)``. The router's
+weight rows and score-correction bias are read in slot order, so the routing names slots and
+the kernels run unchanged.
@@ -21,15 +26,16 @@
-from dataclasses import dataclass
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py
@@ -45,7 +45,8 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py` modified +158/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +59/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/weights.py` modified +102/-16; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +59/-8; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` modified +6/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23611 - [None][perf] Kimi K3.1: key-sharded decode Top-K on the general Helix path

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23611
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/rubin_dsa_key_shard.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__helix8/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/cute_dsl_fp8_paged_mqa_logits.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py` 等 12 个文件；关联提交 `8a57235d3fa8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+676/-45，可读 patch 1035 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: _group_step, _owned, _paged_cache, _rank_step，涉及 `_group_step, _owned, _paged_cache`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py` modified +219/-4 (223 lines); hunks: -8,7 +8,9; -29,9 +31,16; symbols: K31HelixDSAMetadata, __post_init__, on_update_kv_lens, _apply_helix_gen_ownership，涉及 `K31HelixDSAMetadata, __post_init__, on_update_kv_lens`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py` modified +95/-1 (96 lines); hunks: -4,7 +4,8; -257,3 +258,96 @@ def allgather(t, mapping, dim):; symbols: allgather, _key_shard_decided, test_key_shard_serves_even_generation_rows_of_its_deployment, test_key_shard_is_not_served_to_other_deployments，涉及 `allgather, _key_shard_decided, test_key_shard_serves_even_generation_rows_of_its_deployment`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py` modified +46/-1 (47 lines); hunks: -5,12 +5,16; -86,3 +90,44 @@ def test_pdl_certified_cells(cell, certifying): # noqa: F811; symbols: test_pdl_certified_cells, test_native_tile_scores_every_row_over_all_the_request_keys，涉及 `test_pdl_certified_cells, test_native_tile_scores_every_row_over_all_the_request_keys`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py` added +232/-0 (232 lines); hunks: -0,0 +1,232; symbols: _group_step, _owned, _paged_cache, _rank_step
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py` modified +219/-4 (223 lines); hunks: -8,7 +8,9; -29,9 +31,16; symbols: K31HelixDSAMetadata, __post_init__, on_update_kv_lens, _apply_helix_gen_ownership
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py` modified +95/-1 (96 lines); hunks: -4,7 +4,8; -257,3 +258,96 @@ def allgather(t, mapping, dim):; symbols: allgather, _key_shard_decided, test_key_shard_serves_even_generation_rows_of_its_deployment, test_key_shard_is_not_served_to_other_deployments
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py` modified +46/-1 (47 lines); hunks: -5,12 +5,16; -86,3 +90,44 @@ def test_pdl_certified_cells(cell, certifying): # noqa: F811; symbols: test_pdl_certified_cells, test_native_tile_scores_every_row_over_all_the_request_keys
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/rubin_dsa_key_shard.py` renamed +22/-5 (27 lines); hunks: -1,6 +1,7; -11,8 +12,9; symbols: rubin_dsa_key_shard_ws, rubin_dsa_key_shard_sync
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py
@@ -0,0 +1,232 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU test of the general targets' key-sharded decode Top-K under Helix (``ops/attention/helix.py``) on one tray
+of four GPUs.
+Four MPI ranks of a Helix CP 4 group run decode steps as a Helix generation server does. Every rank rebuilds the
+whole group's index keys, queries and weights from one seed, keeps the keys of its own pages (page ``g`` of a
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py
@@ -8,7 +8,9 @@
-(:func:`_take_helix_decode_top_k`). Only a deployment with Helix CP (``mapping.has_cp_helix()``) imports this module.
+(:func:`_take_helix_decode_top_k`): the key-sharded merge where the deployment and the step allow it
+(:func:`_helix_key_shard_top_k`), else an all-gather of the ranks' candidate scores. Only a deployment with Helix CP
+(``mapping.has_cp_helix()``) imports this module.
@@ -29,9 +31,16 @@
+from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.rubin_dsa_key_shard import (
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py
@@ -4,7 +4,8 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py` added +232/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py` modified +95/-1; `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py` modified +46/-1; `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_rubin_dsa_key_shard.py` renamed +19/-7
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/helix.py` modified +219/-4; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/rubin_dsa_key_shard.py` renamed +22/-5; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/rubin_dsa_key_shard.py` renamed +10/-6; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_metadata.py` modified +12/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_key_shard.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_helix_dsa_metadata.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_rubin_dsa_key_shard.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22512 - [None][feat] Kimi K3 NVFP4 on Rubin (SM107): ultra-low-latency Helix16 modeling_v2 target

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22512
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/helix_kv_mask.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/spec_positions.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/SOURCE.json`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py` 等 147 个文件；关联提交 `01c608696a40`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 158 个文件，+27718/-92，可读 patch 28809 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py` added +2443/-0 (2443 lines); hunks: -0,0 +1,2443; symbols: _fp8_mla_context_block_table_kernel, _fp4_mla_q_sf_offset, _fp4_mla_q_sf_offset_h128, _fp4_mla_pack_e2m1x2_rne，涉及 `_fp8_mla_context_block_table_kernel, _fp4_mla_q_sf_offset, _fp4_mla_q_sf_offset_h128`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py` added +2008/-0 (2008 lines); hunks: -0,0 +1,2008; symbols: _ceil_div, _lds_v4, _lds_b32, _sts_b32，涉及 `_ceil_div, _lds_v4, _lds_b32`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py` added +1831/-0 (1831 lines); hunks: -0,0 +1,1831; symbols: _asm, _asm_se, _iv, _lv，涉及 `_asm, _asm_se, _iv`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_kda/ull/head.py` added +1537/-0 (1537 lines); hunks: -0,0 +1,1537; symbols: store_bf16_canonical, _acquire_load, _fetch_add, _store_zero，涉及 `store_bf16_canonical, _acquire_load, _fetch_add`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py` added +2443/-0 (2443 lines); hunks: -0,0 +1,2443; symbols: _fp8_mla_context_block_table_kernel, _fp4_mla_q_sf_offset, _fp4_mla_q_sf_offset_h128, _fp4_mla_pack_e2m1x2_rne
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py` added +2008/-0 (2008 lines); hunks: -0,0 +1,2008; symbols: _ceil_div, _lds_v4, _lds_b32, _sts_b32
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py` added +1831/-0 (1831 lines); hunks: -0,0 +1,1831; symbols: _asm, _asm_se, _iv, _lv
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_kda/ull/head.py` added +1537/-0 (1537 lines); hunks: -0,0 +1,1537; symbols: store_bf16_canonical, _acquire_load, _fetch_add, _store_zero
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_common/ull/primitives.py` added +963/-0 (963 lines); hunks: -0,0 +1,963; symbols: ptx, asm, wrap, op
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py
@@ -0,0 +1,2443 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Triton kernels for MLA FP4 KV-cache helpers."""
+import triton
+import triton.language as tl
+@triton.jit(
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py
@@ -0,0 +1,2008 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi-K3 Helix generation tail in one kernel: split-KV fold, V up-projection, exchange, combine.
+Under Helix every CP rank decodes all ``H`` MLA heads over its ``1 / P`` slice of the KV cache, and
+each rank then needs, for its ``H / P`` heads, the partial outputs and softmax statistics of all
+``P`` ranks. With the V up-projection before the exchange, one
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py
@@ -0,0 +1,1831 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py` added +2443/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py` added +2008/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py` added +1831/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_kda/ull/head.py` added +1537/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_common/ull/primitives.py` added +963/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/SOURCE.json` added +890/-0
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_fp4_mla/fp4_mla_kernels.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_helix/k3_helix_tail_ull.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_attn_res/k3_attn_res_ull.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23679 - [None][fix] Bound the K3.1 draft page check by the committed window

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23679
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`；关联提交 `c4da8b7131f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+29/-6，可读 patch 56 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +24/-1 (25 lines); hunks: -140,7 +140,7 @@ def test_draft_cost_charges_history_and_scratch():; -214,6 +214,29 @@ def test_overlapping_context_history_survives_page_release_...; symbols: test_draft_cost_charges_history_and_scratch, _manager, test_overlapping_context_history_survives_page_release_and_late_readback, test_a_history_behind_the_committed_cache_needs_only_the_kept_window，涉及 `test_draft_cost_charges_history_and_scratch, _manager, test_overlapping_context_history_survives_page_release_and_late_readback`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +5/-5 (10 lines); hunks: -955,11 +955,11 @@ def get_draft_block_indices(; symbols: get_draft_block_indices，涉及 `get_draft_block_indices`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +24/-1 (25 lines); hunks: -140,7 +140,7 @@ def test_draft_cost_charges_history_and_scratch():; -214,6 +214,29 @@ def test_overlapping_context_history_survives_page_release_...; symbols: test_draft_cost_charges_history_and_scratch, _manager, test_overlapping_context_history_survives_page_release_and_late_readback, test_a_history_behind_the_committed_cache_needs_only_the_kept_window
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +5/-5 (10 lines); hunks: -955,11 +955,11 @@ def get_draft_block_indices(; symbols: get_draft_block_indices
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py
@@ -140,7 +140,7 @@ def test_draft_cost_charges_history_and_scratch():
-    manager.kv_cache_map = {7: SimpleNamespace(is_active=True, capacity=capacity)}
+    manager.kv_cache_map = {7: SimpleNamespace(is_active=True, capacity=capacity, history_length=0)}
@@ -214,6 +214,29 @@ def test_overlapping_context_history_survives_page_release_and_late_readback(
+def test_a_history_behind_the_committed_cache_needs_only_the_kept_window(
+    monkeypatch: pytest.MonkeyPatch,
+) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py
@@ -955,11 +955,11 @@ def get_draft_block_indices(
-                history_start = (
-                    history.position - history.valid_length
-                    if history is not None
-                    else max(0, cache.history_length - self.draft_window_size)
-                )
+                # The pool keeps the window behind the committed tokens; a published history can
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +24/-1
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/unified_draft_cache.py` modified +5/-5
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23637 - [None][test] Add VR200 Kimi K3 NVFP4 AgentX Pareto disaggregated perf recipes

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23637
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con102_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con348_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` 等 6 个文件；关联提交 `fdc96cd4d520`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1074/-0，可读 patch 1080 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml` added +184/-0 (184 lines); hunks: -0,0 +1,184；`tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180；`tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180；`tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con102_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` added +179/-0 (179 lines); hunks: -0,0 +1,179。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml` added +184/-0 (184 lines); hunks: -0,0 +1,184
  - `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180
  - `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0 (180 lines); hunks: -0,0 +1,180
  - `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con102_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` added +179/-0 (179 lines); hunks: -0,0 +1,179
  - `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con348_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` added +179/-0 (179 lines); hunks: -0,0 +1,179
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml
@@ -0,0 +1,184 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# VR200 (Vera Rubin, SM107) disaggregated AgentX Pareto point #1 (IBPL 55a2219f):
+# kimi_k3_nvfp4__sm_107__tp1 (12 one-GPU DWDP context servers, 3 nodes) feeding
+# kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 (1 Helix CP16 ULL generation server,
+# 4 nodes, MoE TP16, CUTEDSL_FC12, batch 4, DSpark 7). 28 GPUs / 7 Rubin nodes.
diff -- tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,180 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# VR200 (Vera Rubin, SM107) disaggregated AgentX Pareto point #5 (IBPL 47ee9990):
+# kimi_k3_nvfp4__sm_107__tp1 (12 one-GPU DWDP context servers, 3 nodes) feeding
+# kimi_k3_nvfp4__sm_107__helix8_moetp2ep4 (4 Helix CP8 generation servers, 8 nodes,
+# MoE TP2 x EP4, CUTEDSL_FC12, batch 20, DSpark 5). 44 GPUs / 11 Rubin nodes.
diff -- tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml
@@ -0,0 +1,180 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml` added +184/-0; `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0; `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml` added +180/-0; `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con102_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` added +179/-0; `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con348_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml` added +179/-0; `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con660_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL.yaml` added +172/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con1_ctx12_dwdp12_gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con448_ctx12_dwdp12_gen4_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con640_ctx16_dwdp16_gen5_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/vr200_kimi-k3-nvfp4-dspark_agentx_con102_ctx16_dwdp16_gen6_helix8_moeep8_eplb0_dspark7_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23355 - [None][test] Add Kimi K3.1 Pro MXFP4 GB300 post-merge perf-sanity cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23355
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/gb300_kimi_k31_pro_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_kimi_k31_pro_mxfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_8k1k_con128_ctx2_tep8_gen1_dep16_eplb0_dflash2w5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml` 等 7 个文件；关联提交 `147134635130`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+1051/-0，可读 patch 1005 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml` added +158/-0 (158 lines); hunks: -0,0 +1,158；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml` added +150/-0 (150 lines); hunks: -0,0 +1,150；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147；`tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_8k1k_con128_ctx2_tep8_gen1_dep16_eplb0_dflash2w5_ccb-NIXL.yaml` added +139/-0 (139 lines); hunks: -0,0 +1,139。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml` added +158/-0 (158 lines); hunks: -0,0 +1,158
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml` added +150/-0 (150 lines); hunks: -0,0 +1,150
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml` added +147/-0 (147 lines); hunks: -0,0 +1,147
  - `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_8k1k_con128_ctx2_tep8_gen1_dep16_eplb0_dflash2w5_ccb-NIXL.yaml` added +139/-0 (139 lines); hunks: -0,0 +1,139
  - `tests/scripts/perf-sanity/aggregated/gb300_kimi_k31_pro_grace_blackwell.yaml` added +129/-0 (129 lines); hunks: -0,0 +1,129
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml
@@ -0,0 +1,158 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Kimi K3.1 Pro MXFP4, GB300 AgentX replay: high-concurrency (max-throughput) Pareto point.
+# 2 x DEP16 ctx + 1 x DEP16 gen (48 GPUs across 12 4-GPU nodes), concurrency 540,
+# DFlash2 verify width 5 (max_draft_len 4) with block verification and static DEP16 EPLB.
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml
@@ -0,0 +1,150 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Kimi K3.1 Pro MXFP4, GB300 AgentX replay: medium-concurrency balanced Pareto point.
+# 1 x TEP8 (EP8) ctx + 3 x TEP8 (MoE TP4 x EP2) gen (32 GPUs across 8 4-GPU nodes),
+# concurrency 56, DFlash2 verify width 5 (max_draft_len 4) with block verification.
diff -- tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml
@@ -0,0 +1,147 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml` added +158/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml` added +150/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml` added +147/-0; `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_8k1k_con128_ctx2_tep8_gen1_dep16_eplb0_dflash2w5_ccb-NIXL.yaml` added +139/-0; `tests/scripts/perf-sanity/aggregated/gb300_kimi_k31_pro_grace_blackwell.yaml` added +129/-0; `tests/scripts/perf-sanity/disaggregated/kimi-k31-pro-eplb/k31_dep16_eplb.yaml` added +98/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con540_ctx2_dep16_gen1_dep16_eplb896_dflash2w5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con56_ctx1_tep8_gen3_tep8_eplb0_dflash2w5_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_agentx_con1_ctx1_tep8_gen1_tep32_eplb0_dflash2w8_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_kimi-k31-pro-mxfp4_8k1k_con128_ctx2_tep8_gen1_dep16_eplb0_dflash2w5_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21112 - [None][fix] Kimi-K3 tool parser: read calls whose close tags are missing

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21112
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`；关联提交 `8295cd500245`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+387/-12，可读 patch 470 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +151/-12 (163 lines); hunks: -24,20 +24,27; -73,6 +80,8 @@ class KimiK3ToolParser(BaseToolParser):; symbols: _unescape_attr, KimiK3ToolParser, __init__, _parse_call_arguments，涉及 `_unescape_attr, KimiK3ToolParser, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +151/-12 (163 lines); hunks: -24,20 +24,27; -73,6 +80,8 @@ class KimiK3ToolParser(BaseToolParser):; symbols: _unescape_attr, KimiK3ToolParser, __init__, _parse_call_arguments
- 关键代码摘录:

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -24,20 +24,27 @@
-is seen.
+is seen. A call whose close tags the model left out is still read where its
+end is not in doubt (see ``KimiK3ToolParser._read_calls``).
-from typing import Any, Dict, List
+from typing import Any, Dict, Iterator, List, Tuple
+# Close tags that can only end structure, and the end-of-message token. A run
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +151/-12
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23237 - [TRTLLM-18406][feat] Support dspark for Kimi K3.1 Pro

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23237
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dflash2_draft_pages.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_config.py` 等 13 个文件；关联提交 `55d6e25e3c2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+2341/-47，可读 patch 2753 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: dspark_head_config, rms_norm_rope, _one_rank_groups, DSparkAttention，涉及 `dspark_head_config, rms_norm_rope, _one_rank_groups`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +299/-2 (301 lines); hunks: -130,8 +130,56 @@ def _dflash2(; -474,7 +522,6 @@ def test_k31_admitted_deployments(monkeypatch, case):; symbols: _dflash2, _dspark, test_k31_admitted_deployments, test_routing_rejects_unsupported_execution_settings，涉及 `_dflash2, _dspark, test_k31_admitted_deployments`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: dspark_window_rows, gqa_window_attention, gqa_window_attention_reference, helix_gqa_window_plan，涉及 `dspark_window_rows, gqa_window_attention, gqa_window_attention_reference`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +208/-15 (223 lines); hunks: -16,7 +16,9; -33,8 +35,8; symbols: _dflash2_settings_mismatch, _dspark_mismatch, _dspark_ring_mismatch, _draft_heads_mismatch，涉及 `_dflash2_settings_mismatch, _dspark_mismatch, _dspark_ring_mismatch`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: dspark_head_config, rms_norm_rope, _one_rank_groups, DSparkAttention
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +299/-2 (301 lines); hunks: -130,8 +130,56 @@ def _dflash2(; -474,7 +522,6 @@ def test_k31_admitted_deployments(monkeypatch, case):; symbols: _dflash2, _dspark, test_k31_admitted_deployments, test_routing_rejects_unsupported_execution_settings
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py` added +288/-0 (288 lines); hunks: -0,0 +1,288; symbols: dspark_window_rows, gqa_window_attention, gqa_window_attention_reference, helix_gqa_window_plan
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +208/-15 (223 lines); hunks: -16,7 +16,9; -33,8 +35,8; symbols: _dflash2_settings_mismatch, _dspark_mismatch, _dspark_ring_mismatch, _draft_heads_mismatch
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_config.py` added +204/-0 (204 lines); hunks: -0,0 +1,204; symbols: is_standalone_dspark, _read_config, dspark_checkpoint_config, dspark_backbone_config
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py
@@ -0,0 +1,817 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The Kimi K3.1 DSpark drafter: a standalone GQA drafter with the DSpark heads.
+The drafter is a stack of Qwen3-style layers (per-head RMSNorm of Q and K, RoPE, grouped-query attention, a SwiGLU
+MLP) that decodes a block with one causal sliding window, the projection of the captured target features (``fc`` +
+``hidden_norm``) and the DSpark heads: the ``shift_label`` slot convention and the vanilla Markov head. The
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py
@@ -130,8 +130,56 @@ def _dflash2(
+def _dspark(max_draft_len=5, changes=None, layer=None, **top) -> DSparkDecodingConfig:
+    """One-engine DSpark over a drafter directory holding the speculators-format config.json of a
+    GQA drafter with a causal 2048-token sliding window (``layer`` backbone entries and ``top``
+    top-level entries on top; a None value drops the entry). The config reads the checkpoint as
+    argument validation does (the mask token and the Markov rank); ``changes`` are config fields set
+    after that."""
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py
@@ -0,0 +1,288 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py` added +817/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py` added +288/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +208/-15; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_config.py` added +204/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` modified +141/-12; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_worker.py` added +126/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +299/-2; `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py` added +135/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23751 - [None][feat] Support new TP layouts for K3.1

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23751
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` 等 8 个文件；关联提交 `4b604a2ad763`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+371/-60，可读 patch 664 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: _target_mapping, test_dspark_helix_layout_covers_every_head_once, test_dspark_helix_mapping_keeps_the_moe_split, test_dspark_has_no_helix_mapping_without_helix，涉及 `_target_mapping, test_dspark_helix_layout_covers_every_head_once, test_dspark_helix_mapping_keeps_the_moe_split`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +67/-8 (75 lines); hunks: -197,13 +197,14 @@ def _dep(size: int) -> dict:; -661,6 +662,14 @@ def test_k31_near_misses_do_not_match(monkeypatch, case, mo...; symbols: _dep, _helix, test_k31_near_misses_do_not_match, test_k31_refuses_what_the_mxfp4_targets_refuse_at_load，涉及 `_dep, _helix, test_k31_near_misses_do_not_match`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py` modified +72/-0 (72 lines); hunks: -133,3 +133,75 @@ def test_helix_rank_partials_merge_to_dense_attention(cp_si...; symbols: test_helix_rank_partials_merge_to_dense_attention, test_helix_tp_ranks_merge_their_heads_over_their_cp_group, test_helix_partial_refuses_heads_that_do_not_group，涉及 `test_helix_rank_partials_merge_to_dense_attention, test_helix_tp_ranks_merge_their_heads_over_their_cp_group, test_helix_partial_refuses_heads_that_do_not_group`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` modified +37/-18 (55 lines); hunks: -84,9 +84,9; -101,9 +101,11; symbols: helix_mapping_for_kv_heads, dspark_helix_mapping，涉及 `helix_mapping_for_kv_heads, dspark_helix_mapping`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: _target_mapping, test_dspark_helix_layout_covers_every_head_once, test_dspark_helix_mapping_keeps_the_moe_split, test_dspark_has_no_helix_mapping_without_helix
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +67/-8 (75 lines); hunks: -197,13 +197,14 @@ def _dep(size: int) -> dict:; -661,6 +662,14 @@ def test_k31_near_misses_do_not_match(monkeypatch, case, mo...; symbols: _dep, _helix, test_k31_near_misses_do_not_match, test_k31_refuses_what_the_mxfp4_targets_refuse_at_load
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py` modified +72/-0 (72 lines); hunks: -133,3 +133,75 @@ def test_helix_rank_partials_merge_to_dense_attention(cp_si...; symbols: test_helix_rank_partials_merge_to_dense_attention, test_helix_tp_ranks_merge_their_heads_over_their_cp_group, test_helix_partial_refuses_heads_that_do_not_group
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` modified +37/-18 (55 lines); hunks: -84,9 +84,9; -101,9 +101,11; symbols: helix_mapping_for_kv_heads, dspark_helix_mapping
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py` modified +30/-14 (44 lines); hunks: -17,10 +17,11; -129,9 +130,10 @@ class DSparkAttention(nn.Module):; symbols: DSparkAttention, __init__, dflash_forward
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py
@@ -0,0 +1,103 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""The DSpark drafter's layout on a Helix TP x CP deployment: its context pages follow the target's CP groups and
+its query and KV heads split over the TP ranks, so every rank's share of the heads is the one ``o_proj`` takes on the
+flattened TP x CP group. CPU only: the attention holders are built without their sharded projections."""
+from types import SimpleNamespace
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py
@@ -197,13 +197,14 @@ def _dep(size: int) -> dict:
-def _helix(cp: int) -> dict:
+def _helix(cp: int, tp: int = 1) -> dict:
+    """Helix TP ``tp`` x CP ``cp``, the experts EP-only over the tp x cp ranks."""
-        world_size=cp,
-        tp_size=1,
+        world_size=tp * cp,
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py
@@ -133,3 +133,75 @@ def test_helix_rank_partials_merge_to_dense_attention(cp_size, window):
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py` added +103/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +67/-8; `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py` modified +72/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py` modified +37/-18; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/dspark_drafter.py` modified +30/-14; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +33/-9; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dspark_window.py` modified +28/-10
  - docs: `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_10x__default/test_modeling_v2_modeling_dspark_helix_layout.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dspark_window.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22100 - [None][feat] Adaptive EPLB: replicate hot experts and re-route tokens while decoding, with DSv4 + Kimi K3.1 on MegaMoE

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22100
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_route_slots.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_megamoe.py` 等 16 个文件；关联提交 `ce45a0387fa4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 127 个文件，+21803/-539，可读 patch 23889 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py` added +906/-0 (906 lines); hunks: -0,0 +1,906; symbols: are, _load, _Logger, __init__，涉及 `are, _load, _Logger`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py` added +523/-0 (523 lines); hunks: -0,0 +1,523; symbols: adaptive_balancer, local_slots, K31Dep16AdaptiveBackend, __init__，涉及 `adaptive_balancer, local_slots, K31Dep16AdaptiveBackend`；`tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +402/-9 (411 lines); hunks: -15,10 +15,12; -31,10 +33,12; symbols: _checkpoint_quant_config, test_k31_admitted_deployments, _export_args, bodies，涉及 `_checkpoint_quant_config, test_k31_admitted_deployments, _export_args`；`tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_route_slots.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: K3RouteWideAdaptiveKernel, __init__, __call__, SharedStorage，涉及 `K3RouteWideAdaptiveKernel, __init__, __call__`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py` added +906/-0 (906 lines); hunks: -0,0 +1,906; symbols: are, _load, _Logger, __init__
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py` added +523/-0 (523 lines); hunks: -0,0 +1,523; symbols: adaptive_balancer, local_slots, K31Dep16AdaptiveBackend, __init__
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +402/-9 (411 lines); hunks: -15,10 +15,12; -31,10 +33,12; symbols: _checkpoint_quant_config, test_k31_admitted_deployments, _export_args, bodies
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_route_slots.py` added +246/-0 (246 lines); hunks: -0,0 +1,246; symbols: K3RouteWideAdaptiveKernel, __init__, __call__, SharedStorage
  - `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py` modified +242/-0 (242 lines); hunks: -438,3 +438,245 @@ def test_dep16_expert_placement_refuses_a_dynamic_load_bal...; symbols: test_dep16_expert_placement_refuses_a_dynamic_load_balancer, _bridge_stub, test_dep16_generation_server_takes_an_adaptive_load_balancer_as_no_placement, test_dep16_context_server_refuses_an_adaptive_load_balancer
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py
@@ -0,0 +1,906 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CPU tests of the Kimi K3.1 dep16 target's adaptive EPLB bridge (``adaptive_eplb.py``).
+The functions and the backend class are read from the source by name and run on stand-in objects, so
+the tests need neither a GPU nor the compiled extensions. They cover which balancer the target
+follows (through the catalog's EPLB entry, whose adaptive functions are read from its source the
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py
@@ -0,0 +1,523 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Adaptive EPLB of the dep16 generation server: its MoE layers registered with the engine's balancer, and the
+adaptive route handed to MegaMoE's dispatch router.
+DeepSeek-V4 gets this from the generic MoE stack (``create_moe`` + MEGAMOE_CUTEDSL). This target launches MegaMoE
+itself (``kernels/moe/rubin_megamoe.py``) from its own weight table, so it supplies the same three pieces:
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py
@@ -15,10 +15,12 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py` added +906/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +402/-9; `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py` modified +242/-0; `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_route_slot_map_equivalence.py` added +145/-0
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py` added +523/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_route_slots.py` added +246/-0; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py` modified +120/-18; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/routing.py` modified +115/-10
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__tep8/test_modeling_v2_weights_modelopt.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_route_slot_map_equivalence.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21265 - [None][perf] Kimi K3: start shared expert at MoE A2A dispatch for small batches

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21265
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_kimi_linear.py`；关联提交 `4d763fe07e73`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+340/-1，可读补丁 517 行。

- `tensorrt_llm/_torch/models/modeling_kimi_linear.py` modified +56/-0 (56 lines); hunks: -481,6 +481,39 @@ def _read_fused_attn_res_max_tokens() -> int:; -1208,6 +1241,7 @@ def __init__(; symbols: _read_fused_attn_res_max_tokens, _read_shared_expert_at_dispatch_max_tokens, _AttnResKernel, __init__

```diff
diff -- tensorrt_llm/_torch/models/modeling_kimi_linear.py
@@ -481,6 +481,39 @@ def _read_fused_attn_res_max_tokens() -> int:
+KIMI_K3_SHARED_EXPERT_AT_DISPATCH_MAX_TOKENS_ENV = "KIMI_K3_SHARED_EXPERT_AT_DISPATCH_MAX_TOKENS"
+"""Largest token count, over all ranks when ``all_rank_num_tokens`` is given,
+at which the shared expert is held back until the routed MoE issues its
+expert-parallel dispatch, so its GEMMs fill the low-occupancy dispatch/routing
+window instead of contending with the router and latent-down GEMMs. Above it
+(default 32) the shared expert starts right after the router as before,
```

### PR #23843 - [https://nvbugs/7169034][fix] Test the Kimi K3.1 KDA metadata against values worked out from the batch

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23843
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/kda_metadata.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_kda_metadata.py`；关联提交 `f5da3c7288fb`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+96/-55，可读补丁 199 行。

- `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_kda_metadata.py` modified +91/-52 (143 lines); hunks: -2,11 +2,12; -41,7 +42,9 @@ def get_state_indices(self, request_ids: list[int], is_padding...; symbols: get_state_indices, _make_mixed_batch, _assert_same_tensor
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/kda_metadata.py` modified +5/-2 (7 lines); hunks: -3,8 +3,11; symbols: the, a

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_kda_metadata.py
@@ -2,11 +2,12 @@
-An equivalence check against the engine's Kimi K3 Mamba metadata on random mixed batches: the same fields, buffers
-and 16-byte aligned generation state indices.
+On random mixed batches, the fields the K3.1 targets read hold the values worked out from the batch, and the
+generation state indices are 16-byte aligned.
+from itertools import accumulate
@@ -41,7 +42,9 @@ def get_state_indices(self, request_ids: list[int], is_padding: list[bool]) -> t
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/ssm/kda_metadata.py
@@ -3,8 +3,11 @@
-the targets' KDA operations read ``kda_seq_order``, ``kda_cu_chunks``, ``kda_max_seqlen``,
-``generation_state_indices`` and ``generation_replay_state_indices``.
+the targets read ``state_indices``, ``has_initial_states``, ``query_start_loc``, ``query_start_loc_long``,
+``kda_seq_order``, ``kda_cu_chunks``, ``kda_max_seqlen`` and ``generation_state_indices``.
+This is the family's copy of the engine's ``KimiK3MambaMetadata`` without the KDA MTP replay slot pairs, because the
+targets run their own KDA verify.
```

### PR #23855 - [#23712][perf] Kimi K3.1: map adaptive slots across 1..2048 rows in Rubin routing and prime adaptive variants

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23855
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_route_topk_out.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py` 等 7 个文件；关联提交 `630d88d25469`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+1298/-634，可读补丁 2619 行。

- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py` modified +201/-79 (280 lines); hunks: -1,17 +1,25; -24,10 +32,57; symbols: _aligned, _outputs, _route_table, _slot_map
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py` modified +205/-19 (224 lines); hunks: -35,6 +35,7; -45,6 +46,10; symbols: _bit, K3RouteTailKernel, __init__
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py` modified +153/-24 (177 lines); hunks: -107,6 +107,7 @@ def _bridge(_register_names=False, **extra):; -120,7 +121,6 @@ def _bridge(_register_names=False, **extra):; symbols: _bridge, test_a_launch_in_its_bucket_gets_expert_ids_and_the_route_or_mapped_slots, _SlotHandle, __init__
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_route_slot_map_equivalence.py` modified +86/-45 (131 lines); hunks: -1,19 +1,24; -27,14 +32,32; symbols: _tail_defs, _module, modules, _table
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/kernels/moe/rubin_megamoe.py` modified +78/-32 (110 lines); hunks: -2,10 +2,10; -42,7 +42,7; symbols: _launch, _prime_adaptive_kwargs, _prime, bucket_for
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/rubin_route_topk_out.py` modified +51/-22 (73 lines); hunks: -10,13 +10,13; -33,7 +33,9 @@ class RubinRouteTopkOut(OpWrapper):; symbols: RubinRouteTopkOut, __call__, reference
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py` modified +13/-17 (30 lines); hunks: -11,9 +11,11; -50,6 +52,7; symbols: router_kwargs, RouteSlotMap, route_slot_map
- `tests/unittest/_torch/moe/test_megamoe_adaptive_eplb.py` modified +188/-0 (188 lines); hunks: -483,3 +483,191 @@ def route_quant(*args, staged=None, slot_of_expert=None, *...; symbols: route_quant, test_prime_ladder_warms_adaptive_router_buckets_with_zero_rows_and_distinct_key, make_backend, acquire_buffers

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py
@@ -1,17 +1,25 @@
-"""The rubin_route_topk_out entry: a sample of its cells writes noaux_tc_op's bits into the caller's rows on
-SM107, and nothing past them."""
+"""The rubin_route_topk_out entry: its cells write noaux_tc_op's bits (or adaptive EPLB slot ids)
+into the caller's rows across 1..2048 tokens on SM107, and nothing past them."""
+import inspect
+from types import SimpleNamespace
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py
@@ -35,6 +35,7 @@
+from typing import Any, Optional
@@ -45,6 +46,10 @@
+from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.adaptive_route import (
+    AdaptiveRouteMixin,
+)
@@ -590,7 +595,7 @@ def _bit(n, *, loc=None, ip=None):
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/test_modeling_v2_adaptive_eplb_bridge.py
@@ -107,6 +107,7 @@ def _bridge(_register_names=False, **extra):
```

### PR #23623 - [None][feat] Handle Kimi K3.1 recurrent state and snapshots

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23623
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/kimi_k31.py`, `tensorrt_llm/_torch/modules/kimi_kda/cache_manager.py`, `tensorrt_llm/_torch/modules/kimi_kda/midchunk_snapshots.py`, `tensorrt_llm/_torch/modules/kimi_kda/replay_region.py`, `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_budget.py` 等 6 个文件；关联提交 `524d6b4e62cc`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+896/-20，可读补丁 1013 行。

- `tensorrt_llm/_torch/configs/kimi_k31.py` modified +102/-8 (110 lines); hunks: -1,23 +1,117; symbols: KimiK31TextConfig, __init__, __setattr__, is_dsa_layer
- `tests/unittest/_torch/modules/kimi_kda/test_kda_midchunk_snapshots.py` added +339/-0 (339 lines); hunks: -0,0 +1,339; symbols: _CacheManagerStub, __init__, prepare_resources, free_resources
- `tensorrt_llm/_torch/modules/kimi_kda/midchunk_snapshots.py` added +287/-0 (287 lines); hunks: -0,0 +1,287; symbols: _KDAMidchunkSnapshot, KDAMidchunkSnapshotMixin, __init__, _get_kda_midchunk_snapshot_alignment
- `tests/unittest/_torch/modules/kimi_kda/test_kda_cache_budget.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_kda_cache_budget_charges_explicit_draft_scratch_per_request
- `tensorrt_llm/_torch/modules/kimi_kda/replay_region.py` modified +12/-1 (13 lines); hunks: -255,6 +255,17 @@ def estimate_fixed_bytes(; -267,7 +278,7 @@ def estimate_fixed_bytes(; symbols: estimate_fixed_bytes, estimate_slot_count
- `tensorrt_llm/_torch/modules/kimi_kda/cache_manager.py` modified +5/-6 (11 lines); hunks: -1722,13 +1722,12 @@ def get_cache_size_per_token(cls, model_config, mapping:...; symbols: get_cache_size_per_token

```diff
diff -- tensorrt_llm/_torch/configs/kimi_k31.py
@@ -1,23 +1,117 @@
-"""Kimi K3.1 config: Kimi K3's composite config under K3.1's ``model_type: kimi_k31``.
+"""Kimi K3.1's composite config and its sparse-attention text config.
-The text config is K3's ``KimiLinearConfig`` (model_type ``kimi_linear``), so the engine's Kimi KDA hybrid-cache paths
-serve K3.1 as K3; K3.1's ``dsa_config`` stays a plain attribute of it.
+The text config keeps the ``kimi_linear`` model type so the engine selects the
+Kimi KDA hybrid cache manager.
diff -- tests/unittest/_torch/modules/kimi_kda/test_kda_midchunk_snapshots.py
@@ -0,0 +1,339 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Exercise the shared KDA snapshot lifecycle with an in-memory request and a mock page."""
+from unittest.mock import Mock, call
+import pytest
+from tensorrt_llm._torch.modules.kimi_kda.midchunk_snapshots import KDAMidchunkSnapshotMixin
diff -- tensorrt_llm/_torch/modules/kimi_kda/midchunk_snapshots.py
@@ -0,0 +1,287 @@
```

### PR #23831 - [TRTLLM-18361][fix] Kimi K3.1: size the Helix drafter context store by the ledger block

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23831
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py`；关联提交 `2b7ae509a62e`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+29/-0，可读补丁 50 行。

- `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py` modified +20/-0 (20 lines); hunks: -37,6 +37,7; -237,6 +238,25 @@ def test_a_history_behind_the_committed_cache_needs_only_th...; symbols: test_a_history_behind_the_committed_cache_needs_only_the_kept_window, _StoringWorker, test_a_helix_ctx_alloc_counts_a_ledger_block_in_global_positions, test_a_dummy_requests_draft_table_lists_the_pages_it_holds
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py` modified +9/-0 (9 lines); hunks: -233,6 +233,15 @@ def _store_prefill_context(; symbols: _store_prefill_context, _ctx_alloc_tokens, _drop_overflowing_chunk

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/ssm/test_modeling_v2_unified_draft_cache.py
@@ -37,6 +37,7 @@
+from tensorrt_llm._torch.speculative.dflash import DFlashWorker
@@ -237,6 +238,25 @@ def test_a_history_behind_the_committed_cache_needs_only_the_kept_window(
+class _StoringWorker(UnifiedDraftCacheWorkerMixin, DFlashWorker):
+    """The mixin over the engine worker, built without its constructor."""
+@pytest.mark.parametrize("cp_size", [1, 8])
+def test_a_helix_ctx_alloc_counts_a_ledger_block_in_global_positions(cp_size: int) -> None:
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/spec/unified_draft_cache_worker.py
@@ -233,6 +233,15 @@ def _store_prefill_context(
+    def _ctx_alloc_tokens(self, attn_metadata, num_contexts: int) -> list[int]:
+        """The engine's per-row allocation, in global positions under Helix: a table entry is one ledger block,
+        whose ``cp_size`` rank-local pages cover ``cp_size`` times the positions of this rank's page."""
+        alloc = super()._ctx_alloc_tokens(attn_metadata, num_contexts)
+        shard = self._helix_shard() if self._has_unified_draft_cache() else None
+        if shard is None:
```

### PR #23807 - [TRTLLM-17818][perf] Massive merge back of Kimi K3.1 Pro GB300 MXFP4 + NVFP4 perf optimizations

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23807
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/config.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/input_processor.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/activation/situ_and_mul_mxfp8.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/_tvm_ffi_build.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/decode_copy_prologue.py` 等 420 个文件；关联提交 `a06f7f7d8654`
- 自动提取（不是人工审计）: GitHub files API，449 个文件，+82516/-6673，可读补丁 76247 行。

- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` modified +2526/-2059 (4585 lines)
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/dsa_key_shard_prune.py` modified +4131/-386 (4517 lines)
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/gemm/mxfp8_lowm_gemm.py` added +3877/-0 (3877 lines)
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_103__dep/test_modeling_v2_pp4_dep.py` added +3381/-0 (3381 lines)
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_103__tep/test_modeling_v2_tep_nvfp4.py` added +2521/-0 (2521 lines)
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/gvr_topk_decode_regclus.py` modified +2060/-196 (2256 lines)
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp4_paged_mqa_logits.py` added +2176/-0 (2176 lines); hunks: -0,0 +1,2176; symbols: fp4_fast_topk_enabled, enable_short_row_early_release, short_row_early_release_enabled, logits_aligned_width
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/spec/k31_markov_cluster_push.py` added +2152/-0 (2152 lines); hunks: -0,0 +1,2152; symbols: markov_cluster_push_enabled, _asm, _iv, _lv

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/attention/fp4_paged_mqa_logits.py
@@ -0,0 +1,2176 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/spec/k31_markov_cluster_push.py
@@ -0,0 +1,2152 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Cluster-8 tcgen05 Markov W2+local-Gumbel-argmax with direct MNNVL Lamport epilogue push (SM100/SM103).
+Serves DSpark ancestral temperature-only vanilla-Markov drafting (``1 <= B <= 16``, ``K`` steps,
+``rank = 512``, ``shard_width % 1024 == 0``, ``tp_size * (shard_width // 1024) <= 256``) with a
+zero-Triton full-PDL CuTe DSL pipeline:
```

### PR #24207 - [https://nvbugs/7259053][fix] Restrict Kimi K3.1 SM103 attention unit tests to on_sm(103)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24207
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_guarded_paged_topk.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_index_front.py`；关联提交 `109bdf495c14`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+5/-4，可读补丁 28 行。

- `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_guarded_paged_topk.py` modified +3/-3 (6 lines); hunks: -12,12 +12,12; symbols: test_guarded_paged_topk
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_index_front.py` modified +2/-1 (3 lines); hunks: -20,9 +20,10

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_guarded_paged_topk.py
@@ -12,12 +12,12 @@
-__extra_import_path__ = ["../../../..", "."]
-from _k31_topk_inputs import on_sm103  # noqa: E402
+__extra_import_path__ = ["../../../..", "../.."]
+from _k31_utils import on_sm  # noqa: E402
-@on_sm103
+@on_sm(103)
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_index_front.py
@@ -20,9 +20,10 @@
+from _k31_utils import on_sm  # noqa: E402
-pytestmark = inputs.on_sm103
+pytestmark = on_sm(103)
```

### PR #24204 - [TRTLLM-18410][refactor] Share CuTe DSL MoE experts between Modeling V1 and Kimi K3

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24204
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/engine_settings.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/weights.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix8_moeep8/modeling.py` 等 24 个文件；关联提交 `7b36f8ee649a`
- 自动提取（不是人工审计）: GitHub files API，73 个文件，+5182/-2447，可读补丁 8999 行。

- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/k3r_experts.py` modified +112/-602 (714 lines); hunks: -39,32 +39,34; -93,11 +95,6 @@ class Fc12ZeroedOutput:; symbols: SortTables, Fc12ZeroedOutput, ep_partition, fc1_rows_for_kernels
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/weights.py` added +565/-0 (565 lines); hunks: -0,0 +1,565; symbols: W, K3CuteDslNvfp4WeightsSpec, intermediate_size_per_partition, __post_init__
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/test_k3r_weight_binding.py` added +548/-0 (548 lines); hunks: -0,0 +1,548; symbols: _rubin_target, _routed, _packed_state, test_k3_checkpoint_validates_projections_before_copy
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/test_modeling_v2_k3r_experts.py` modified +287/-29 (316 lines); hunks: -9,7 +9,7; -22,19 +22,36; symbols: route, reference, _family, _forward
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/cute_dsl_nvfp4_experts.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: validate_situ_expert_inputs, situ_experts_reference, CuteDslGroupedGemmNvfp4Experts, is_valid
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/k3_fc12_experts.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: K3Fc12Experts, is_valid, reference, __call__
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/_kimi_k3_streaming_experts.py` added +159/-0 (159 lines); hunks: -0,0 +1,159; symbols: _layer, _checkpoint, _stream, check_streaming_expert_bytes
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py` modified +64/-0 (64 lines); hunks: -79,9 +79,17; -170,6 +178,7 @@ def _route_name(model_config, llm_args) -> str:; symbols: _rubin_helpers, _text_config, _route_name, test_each_recipe_role_routes_to_its_target

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/k3r_experts.py
@@ -39,32 +39,34 @@
-import threading
-from typing import Callable, Dict, List, Optional, Tuple, Union
+from typing import Callable, Dict, List, Optional, Union
+from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_sort import moe_sort
+from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import (
+    CUTEDSL_FUSED_FC12_NVFP4_ID,
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/common/weights.py
@@ -0,0 +1,565 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/moe/test_k3r_weight_binding.py
@@ -0,0 +1,548 @@
```

### PR #23781 - [None][feat] Improve Kimi streaming whitespace flush and strict tool defaults

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23781
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md`, `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md`, `tensorrt_llm/serve/extensions/kimi_k31.py`, `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py`, `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py`；关联提交 `5cffd411fc34`
- 自动提取（不是人工审计）: GitHub files API，13 个文件，+617/-121，可读补丁 1051 行。

- `tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py` modified +97/-13 (110 lines); hunks: -28,6 +28,7; -45,6 +46,63; symbols: _without_negative_lower_bounds, _json_schema_compiles, _unescape_attr, KimiK3ToolParser
- `tests/unittest/llmapi/apps/test_kimi_serve_extensions.py` modified +142/-3 (145 lines); hunks: -646,11 +646,15 @@ def test_empty_tools_returns_none(self, monkeypatch: pytes...; -665,7 +669,7 @@ def test_format_shape(self, monkeypatch: pytest.MonkeyPatch)...; symbols: test_empty_tools_returns_none, test_format_shape, test_omitted_strict_defaults_on_and_false_opts_out
- `tensorrt_llm/serve/extensions/kimi_k31.py` modified +5/-59 (64 lines); hunks: -4,20 +4,22; -231,62 +233,6 @@ def rewrite(node: Any) -> Any:; symbols: _escape_attr, rewrite, _without_negative_lower_bounds, _json_schema_compiles
- `docs/source/deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md` modified +1/-1 (2 lines); hunks: -220,7 +220,7 @@ When the served model is Kimi K3, `trtllm-serve` applies Kim...
- `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md` modified +1/-1 (2 lines); hunks: -271,7 +271,7 @@ These options are set in the YAML file passed to `trtllm-ser...

```diff
diff -- tensorrt_llm/serve/tool_parser/kimi_k3_tool_parser.py
@@ -28,6 +28,7 @@
+import functools
@@ -45,6 +46,63 @@
+# JSON-schema keywords whose values are subschemas: a map of them, one, or a list.
+_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
+_SUBSCHEMA_ONE = (
+    "items",
diff -- tests/unittest/llmapi/apps/test_kimi_serve_extensions.py
@@ -646,11 +646,15 @@ def test_empty_tools_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None
+        omitted = {
+            "type": "function",
+            "function": {"name": "lookup", "parameters": {"type": "object"}},
+        }
-            "function": {"name": "search", "parameters": {"type": "object"}},
+            "function": {"name": "search", "parameters": {"type": "object"}, "strict": False},
diff -- tensorrt_llm/serve/extensions/kimi_k31.py
@@ -4,20 +4,22 @@
```

### PR #24308 - [https://nvbugs/7264364][fix] Avoid optional None defaults in Rubin K3 routing CuTe DSL launches

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24308
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py`, `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py`；关联提交 `9bd6dc9ffd07`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+290/-2，可读补丁 330 行。

- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py` modified +208/-0 (208 lines); hunks: -194,6 +194,214 @@ def test_precompile_k3_route_slot_map_covers_runtime_keys(...; symbols: test_precompile_k3_route_slot_map_covers_runtime_keys, test_compiled_route_entries_avoid_arg_rectification_and_none_lookups, bind_stats, spy_rectify
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py` modified +82/-2 (84 lines); hunks: -741,6 +741,54 @@ class SharedStorage:; -1332,6 +1380,35 @@ class SharedStorage:; symbols: SharedStorage, launch_no_slot_map, kernel

```diff
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/ops/moe/test_modeling_v2_rubin_route_topk_out.py
@@ -194,6 +194,214 @@ def test_precompile_k3_route_slot_map_covers_runtime_keys(monkeypatch):
+@pytest.mark.cpu_only
+def test_compiled_route_entries_avoid_arg_rectification_and_none_lookups(monkeypatch):
+    """Compiled ``rubin_route_tail`` runtime entries must bind exact positional arity with zero
+    argument rectifications and zero ``None`` adapter lookups, while direct ``__call__`` preserves
+    operand names, order, defaults, and cross-spelling bindings."""
+    if not IS_CUTLASS_DSL_AVAILABLE:
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/moe/rubin_route_tail.py
@@ -741,6 +741,54 @@ class SharedStorage:
+    @cute.jit
+    def launch_no_slot_map(
+        self,
+        m: Int32,
+        logits_addr: Int64,
+        bias_addr: Int64,
```

### PR #23638 - [None][refactor] Migrate Kimi K3 ULL target to device_copy.CopyPlan and clean up FP4 MLA tests/scratch

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23638
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/README.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/SOURCE.json`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_step/copy_plan_prologue.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/cache/k3_ull_cache_manager.py` 等 13 个文件；关联提交 `2b6e8ee67eb1`
- 自动提取（不是人工审计）: GitHub files API，34 个文件，+1215/-1600，可读补丁 3403 行。

- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/common/k3_ull_runtime.py` modified +61/-303 (364 lines); hunks: -1,28 +1,21; -35,12 +28,12; symbols: make_copy_plan, smt_siblings, maybe_refresh, StepFold
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_step/copy_plan_prologue.py` added +230/-0 (230 lines); hunks: -0,0 +1,230; symbols: _i64_at, _u32_at, _u8_at, _ensure_cutedsl_defs
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/test_k3_ull_copy_plan_cuda.py` added +217/-0 (217 lines); hunks: -0,0 +1,217; symbols: _dev, test_copy_plan_prologue_cuda_graph_replay_and_empty_step, test_copy_plan_prologue_epoch_and_clamped_h2d_d2d_base, test_triton_block_offsets_copy_matches_reference_on_pinned_host
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/test_k3_ull_runtime_shell.py` modified +64/-30 (94 lines); hunks: -5,10 +5,11; -17,9 +18,14; symbols: test_make_runtime_hooks_declares_the_served_shell, test_make_runtime_hooks_and_copy_plan_declare_the_served_shell, test_fold_declines_without_an_open_commit, test_commit_pack_declines_host_destinations
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +39/-26 (65 lines); hunks: -131,9 +131,9; -221,7 +221,7; symbols: forward_absorption_generation, prepare, KimiK3Helix16UllForCausalLM, copy_plan
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/attention/test_k3_fp4_mla_plan_splits.py` modified +17/-5 (22 lines); hunks: -119,24 +119,36 @@ def test_no_packed_geometry_without_packed_rows(monkeypatch):; symbols: test_no_packed_geometry_without_packed_rows, test_ull_plan_uses_its_metadata_workspace, packed_plan_length
- `tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/test_k3_sm107_routing.py` modified +17/-0 (17 lines); hunks: -47,6 +47,10; -66,6 +70,10; symbols: test_route_returns_the_ull_target, test_ull_gsm8k_recipe_runs_natural_acceptance_accuracy_only
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/SOURCE.json` modified +0/-16 (16 lines); hunks: -789,22 +789,6

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/ops/common/k3_ull_runtime.py
@@ -1,28 +1,21 @@
-"""The GEN worker's step shell of this target, declared to the engine as ``RuntimeHooks``.
-The measured deployment ran the decode-step shell ``StepShell(step_prep, step_fold, pin_executor,
-gil_switch_us=200)``. Each piece maps onto one engine hook (``make_runtime_hooks``):
-* ``pin_executor`` and ``gil_switch_us``: :class:`StepShellEvents`. Before the overlap loop starts,
-  the executor thread is pinned to one physical core of the process's CPU set, and the other threads
-  of the process are moved off that core and its SMT siblings when their affinity permits it.
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kernels/k3r_step/copy_plan_prologue.py
@@ -0,0 +1,230 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""One-launch CuTe DSL ``InGraph.prologue_op`` for ``device_copy.CopyPlan``.
+Replaces the default three-launch Triton prologue (``_graph_scatter_kernel`` H2D +
+``_graph_scatter_kernel`` D2D + ``window[:16].zero_()``) with a single 1-CTA (8-warp)
+TVM-FFI CuTe DSL launch reading from the early-copied device window.
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/test_k3_ull_copy_plan_cuda.py
@@ -0,0 +1,217 @@
```

### PR #24181 - [TRTLLM-17818][feat] Kimi K3.1: tuned GB300 MXFP4 Helix decode target (helix8)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/24181
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/moe/__init__.py` 等 21 个文件；关联提交 `287cdd419dad`
- 自动提取（不是人工审计）: GitHub files API，25 个文件，+11273/-9，可读补丁 2987 行。

- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/modeling.py` added +8444/-0 (8444 lines)
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/weights.py` added +983/-0 (983 lines); hunks: -0,0 +1,983; symbols: CheckpointWeights, strip_prefix, tp_shard, _brief
- `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/moe/moe_front.py` added +533/-0 (533 lines); hunks: -0,0 +1,533; symbols: _cell, _route_top16, _quantize_mxfp8, MoeFront
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/test_modeling_v2_helix8_moe_forward.py` added +272/-0 (272 lines); hunks: -0,0 +1,272; symbols: _order, test_unfused_forward_reduces_the_shared_expert_after_the_routed_latent, _Event, __init__
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/moe/test_modeling_v2_moe_front.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: _weights, _weight_mismatches, _rank_cell, test_certified_cells
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/test_modeling_v2_helix8_weights.py` added +175/-0 (175 lines); hunks: -0,0 +1,175; symbols: test_read_unquantized_accepts_bf16_and_fp32, test_read_unquantized_rejects_other_dtypes_with_the_key_named, test_read_unquantized_materializes_a_lazy_slice, _Lazy
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/test_modeling_v2_routing.py` modified +150/-1 (151 lines); hunks: -3,7 +3,8; -195,6 +196,7 @@ def _dspark(max_draft_len=5, changes=None, layer=None, **top...; symbols: _dspark, test_k31_helix_tp_x_cp_routes_without_a_drafter, _helix8_deployment, test_k31_helix8_picks_the_target
- `tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/test_modeling_v2_dsa_packed_proj.py` modified +113/-0 (113 lines); hunks: -215,3 +215,116 @@ def test_deferred_index_quant_matches_op1_quant_and_cache_...; symbols: test_deferred_index_quant_matches_op1_quant_and_cache_update, test_fused_index_prologue_layer_predicate, test_helix_fused_index_prologue_writes_only_owned_keys

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/weights.py
@@ -0,0 +1,983 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Weight loading: Kimi K3.1 Pro (MXFP4) / sm_103 / helix8.
+The checkpoint is the vision-language wrapper's (Moonshot's safetensors as published). Its keys split three ways:
+* ``language_model.*`` goes to the text model loader (:func:`load_text_model`) with the prefix stripped. That loader
+  streams the routed experts and keeps this rank's slice (whole experts under expert parallelism, the intermediate
diff -- tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/ops/moe/moe_front.py
@@ -0,0 +1,533 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Kimi K3.1 sharded MoE front (router + latent_down + top-16 + MXFP8, optional shared gate_up + SiTU)
+through the family's ``moe_front`` kernel.
+This file started as a copy of the ``tep`` target's ``ops/moe/moe_front.py`` and is kept separate from it: here the
+``reference`` is plain PyTorch (the router GEMM, the top-16 and the MXFP8 quantization, checked against the native
diff -- tests/unittest/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__helix8/test_modeling_v2_helix8_moe_forward.py
@@ -0,0 +1,272 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
