# SGLang Mistral Large 4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` | [#47212](https://github.com/sgl-project/sglang/pull/47212), [#58071](https://github.com/sgl-project/sglang/pull/58071) |
| `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json` | 未匹配到收录的 PR |
| `python/sglang/srt/models/mistral_large_4.py` | [#47271](https://github.com/sgl-project/sglang/pull/47271), [#56874](https://github.com/sgl-project/sglang/pull/56874), [#58069](https://github.com/sgl-project/sglang/pull/58069) |
| `test/registered/unit/models/test_mistral_large_4.py` | [#56874](https://github.com/sgl-project/sglang/pull/56874), [#58071](https://github.com/sgl-project/sglang/pull/58071) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 5
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 5
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-29 | [#47212](https://github.com/sgl-project/sglang/pull/47212) | merged | [Doc] cookbook: Add a new cookbook page (WIP) | `docs/src/snippets/configs/mistralai/mistral-large-4.jsx`, `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` |
| 2026-12-07 | [#47271](https://github.com/sgl-project/sglang/pull/47271) | merged | [Feat] Mistral-Large-4: add model support | `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-13 | [#56874](https://github.com/sgl-project/sglang/pull/56874) | merged | [Feat] mistral-large-4: Model fast paths, tiled SSMax, KV-sharing PP stages and mixed NVFP4/FP8 experts | `test/registered/unit/models/test_mistral_large_4.py`, `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-19 | [#58069](https://github.com/sgl-project/sglang/pull/58069) | merged | [Feat] mistral-large-4: DSA indexer fusions, elided KV-sharing disagg transfer, unified pool host, and PCP NoPE fix | `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-21 | [#58071](https://github.com/sgl-project/sglang/pull/58071) | merged | [Perf] mistral-large-4: DSpark MLA draft optimizations, fused QKV/RoPE/pad, draft KV ring, and static verify epilogue | `test/registered/unit/models/test_mistral_large_4.py`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx`, `python/sglang/srt/models/dspark_mla.py` |

## 逐 PR diff 审计卡

### PR #47212 - [Doc] cookbook: Add a new cookbook page (WIP)

- 状态/时间: merged / 2026-10-29T13:42:13Z

十月的 cookbook 在模型实现开发期间发布了镜像和部署命令。启动配置和成绩表按硬件、权重精度、吞吐或低延迟策略、节点数选择记录。GB300 的单机低延迟案例在四张卡上运行 NVFP4，静态显存比例为 0.85，并发请求上限为 64，使用权重自带的草稿头。

```text
--speculative-algorithm DSPARK
```

引用数值时应核对该组合的验证标记及成绩表。B300 FP8 和 GB300 NVFP4 的速度测试采用 1,024 输入和 512 输出 token。两节点 H200 配方把 PP 层数分为 35/37，目的是让 KV 提供层及使用层留在同一个 stage，这一组合在原表上标为未验证。已审阅模型文档、两份配置表、导航及 playground 注册。[完整 diff，共 939 行，六个文件，+887/−1](https://github.com/sgl-project/sglang/pull/47212/files) · [上游成绩表](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx)。

### PR #47271 - [Feat] Mistral-Large-4: add model support

- 状态/时间: merged / 2026-12-07T14:36:49Z

该模型采用 Pixtral 视觉模块、稀疏 MLA 和内置 DSpark 草稿头。SGLang 需要识别 Mistral 原生 consolidated 权重分片，并保证每个共享 latent KV 行只有一个写入者。第 35 层向第 39 至 71 层之间每隔四层的九个使用层提供 KV。使用层计算自己的 query，再读取提供层的行。本地占位张量不能覆盖这一行。显存预算和实际分配共用同一组逐层标志。

```python
if self.save_kv_cache:
    latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
```

审阅范围包括原生权重及 tokenizer 选择、Pixtral 处理器、目标与草稿权重加载、DSA、KV 池容量、后端限制及相关测试。验收时应对比冷启动和前缀命中的答案；划分 PP 时要把提供层和使用层放在同一阶段。上游 NVFP4 TP4、BF16 KV 的两轮完整 GSM8K 准确率为 96.89% 和 97.04%。该 PR 将 AMD 整模运行和 Mistral 共享 KV 的 FP8-KV ragged prefill 列为待验证项。[完整 diff，共 6,219 行，66 个文件，+3,867/−267](https://github.com/sgl-project/sglang/pull/47271/files) · [注意力与加载实现](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/models/mistral_large_4.py) · [上游测试条件](https://github.com/sgl-project/sglang/pull/47271)。

### PR #56874 - [Feat] mistral-large-4: Model fast paths, tiled SSMax, KV-sharing PP stages and mixed NVFP4/FP8 experts

- 链接: https://github.com/sgl-project/sglang/pull/56874
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/mistral_large_4.py`, `test/registered/unit/models/test_mistral_large_4.py`；关联提交 `fd7ccc000596`
- 自动提取（不是人工审计）: GitHub files API，26 个文件，+1941/-112，可读补丁 2717 行。

- `test/registered/unit/models/test_mistral_large_4.py` added +703/-0 (703 lines); hunks: -0,0 +1,703; symbols: TestMistralLarge4DPAttention, test_sharded_head_param_uses_attn_tp_group, _FakeFp8Weight, __init__
- `python/sglang/srt/models/mistral_large_4.py` modified +253/-29 (282 lines); hunks: -7,9 +7,11; -20,16 +22,21; symbols: __init__, _sharded_head_param, _apply_ssmax, prepare_q_latent_without_q_lora

```diff
diff -- test/registered/unit/models/test_mistral_large_4.py
@@ -0,0 +1,703 @@
+"""CPU unit tests for Mistral Large 4: SSMax sharding, the scoping of ML4-only
+MoE/MLP paths, and KV-sharing-aware pipeline stages."""
+import contextlib
+import os
+import unittest
+from types import SimpleNamespace
diff -- python/sglang/srt/models/mistral_large_4.py
@@ -7,9 +7,11 @@
+from sglang.kernels.ops.attention.ssmax import ssmax_scale_q
+from sglang.srt.layers.moe import get_moe_runner_backend
@@ -20,16 +22,21 @@
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch
+from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
+from sglang.srt.model_executor.runner import get_is_capture_mode
```

### PR #58069 - [Feat] mistral-large-4: DSA indexer fusions, elided KV-sharing disagg transfer, unified pool host, and PCP NoPE fix

- 链接: https://github.com/sgl-project/sglang/pull/58069
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/mistral_large_4.py`；关联提交 `b3f63304b396`
- 自动提取（不是人工审计）: GitHub files API，44 个文件，+1580/-213，可读补丁 3072 行。

- `python/sglang/srt/models/mistral_large_4.py` modified +14/-2 (16 lines); hunks: -74,6 +74,15 @@ def forward(self, positions, query, key, *args, **kwargs):; -100,6 +109,7 @@ def __init__(; symbols: forward, _kv_readers_are_nope, MistralLarge4AttentionMLA, __init__

```diff
diff -- python/sglang/srt/models/mistral_large_4.py
@@ -74,6 +74,15 @@ def forward(self, positions, query, key, *args, **kwargs):
+def _kv_readers_are_nope(config: PretrainedConfig, layer_id: int) -> bool:
+    # A provider's consumers attend through its attn_mqa, so all of them count.
+    return all(
+        layer_flag(config, "nope_layer_flags", reader)
+        for reader, source in enumerate(kv_source_layer_ids(config))
+        if source == layer_id
```

### PR #58071 - [Perf] mistral-large-4: DSpark MLA draft optimizations, fused QKV/RoPE/pad, draft KV ring, and static verify epilogue

- 链接: https://github.com/sgl-project/sglang/pull/58071
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx`, `test/registered/unit/models/test_mistral_large_4.py`；关联提交 `253cd723c95a`
- 自动提取（不是人工审计）: GitHub files API，23 个文件，+1827/-126，可读补丁 2652 行。

- `test/registered/unit/models/test_mistral_large_4.py` modified +207/-3 (210 lines); hunks: -1,5 +1,5; -9,12 +9,15; symbols: test_sharded_head_param_uses_attn_tp_group, TestMistralLarge4DSparkRNNHead, test_block_projected_steps_match_the_rnn_head, _ml4_dspark_draft
- `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` modified +1/-1 (2 lines); hunks: -123,7 +123,7 @@ Accuracy uses `sgl-eval` at temperature 1.0, top-p 0.95, at...
- `python/sglang/srt/models/dspark_mla.py` modified +677/-46 (723 lines); hunks: -4,14 +4,28; -20,8 +34,15; symbols: _attn_tp_allreduce_add_rmsnorm, _dspark_draft_fp8_available, _reuse_storage, _Fp8BlockDraftWeight
- `python/sglang/srt/models/dspark.py` modified +93/-24 (117 lines); hunks: -1,6 +1,7; -53,6 +54,16 @@ def _fp8_quant_per_row(x: torch.Tensor) -> Tuple[torch.Tensor...; symbols: _fp8_quant_per_row, _weight_cache_key, _fp8_lm_head_matmul, _mxfp8_lm_head_matmul
- `python/sglang/kernels/ops/speculative/dspark_mla_qkv_rope_pad.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: _dspark_mla_qkv_rope_pad_kernel, _next_pow2, fused_dspark_mla_context_kv, fused_dspark_mla_qkv_rope_pad
- `python/sglang/srt/arg_groups/speculative_hook.py` modified +104/-18 (122 lines); hunks: -4,13 +4,14; -865,6 +866,23 @@ def _target_checkpoint_dspark_subfolder(; symbols: _target_checkpoint_dspark_subfolder, _resolve_dspark_lm_head_dtype, _handle_dspark, _load_draft_hf_config
- `python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py` modified +63/-3 (66 lines); hunks: -36,7 +36,11; -187,6 +191,18 @@ class DSparkWorkerV2(BaseSpecWorker):; symbols: DSparkWorkerV2, weight_update_runners, refresh_weight_copies, __init__
- `python/sglang/srt/speculative/dflash_draft_ring.py` modified +42/-1 (43 lines); hunks: -1,4 +1,4; -28,6 +28,7; symbols: floor_buf_infos, build_draft_kv_ring

```diff
diff -- test/registered/unit/models/test_mistral_large_4.py
@@ -1,5 +1,5 @@
-"""CPU unit tests for Mistral Large 4: SSMax sharding, the scoping of ML4-only
-MoE/MLP paths, and KV-sharing-aware pipeline stages."""
+"""CPU unit tests for Mistral Large 4: SSMax sharding, DSpark,
+the scoping of ML4-only MoE/MLP paths, and KV-sharing-aware pipeline stages."""
@@ -9,12 +9,15 @@
+from transformers import PretrainedConfig
diff -- docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx
@@ -123,7 +123,7 @@ Accuracy uses `sgl-eval` at temperature 1.0, top-p 0.95, at most 8,192 output to
-- **DSpark.** The server loads the bundled draft from the checkpoint (3 drafted tokens, 4-token verify step); do not pass `--speculative-draft-model-path` or draft-length flags. W
+- **DSpark.** The server loads the bundled draft from the checkpoint (3 drafted tokens, 4-token verify step); do not pass `--speculative-draft-model-path` or draft-length flags. W
diff -- python/sglang/srt/models/dspark_mla.py
@@ -4,14 +4,28 @@
-from typing import Iterable, Optional, Tuple
+from typing import Callable, Iterable, NamedTuple, Optional, Tuple, Union
+from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
+from sglang.kernels.ops.speculative.inkling2_mtp import rnn_gates
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
