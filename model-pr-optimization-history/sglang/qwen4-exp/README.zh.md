# SGLang Qwen4-Exp (Qwen3.8-Flash-Next) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` | [#39614](https://github.com/sgl-project/sglang/pull/39614), [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `python/sglang/srt/configs/qwen4_exp.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `python/sglang/srt/models/qwen4_exp.py` | [#37570](https://github.com/sgl-project/sglang/pull/37570), [#38878](https://github.com/sgl-project/sglang/pull/38878), [#38900](https://github.com/sgl-project/sglang/pull/38900), [#39928](https://github.com/sgl-project/sglang/pull/39928), [#40501](https://github.com/sgl-project/sglang/pull/40501), [#42175](https://github.com/sgl-project/sglang/pull/42175), [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43032](https://github.com/sgl-project/sglang/pull/43032), [#43048](https://github.com/sgl-project/sglang/pull/43048), [#46248](https://github.com/sgl-project/sglang/pull/46248), [#46543](https://github.com/sgl-project/sglang/pull/46543), [#48648](https://github.com/sgl-project/sglang/pull/48648), ... (15 total) |
| `python/sglang/srt/models/qwen4_exp_mtp.py` | 未匹配到收录的 PR |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_prefill_cp.py` | 未匹配到收录的 PR |
| `test/registered/e2e/models/test_qwen4_exp_models.py` | [#39662](https://github.com/sgl-project/sglang/pull/39662) |
| `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` | [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43048](https://github.com/sgl-project/sglang/pull/43048) |

## PR 覆盖总览

- Git 时间线核对至 [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c)（2026-12-08）
- git 追溯 PR 数: 19
- 原文档显式引用补充 PR 数: 2
- 当前文档总 PR 数: 21
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-09-16 | [#39662](https://github.com/sgl-project/sglang/pull/39662) | merged | [qwen 3.8 next] change the testing model in test_qwen4_exp_models.py | `test/registered/e2e/models/test_qwen4_exp_models.py` |
| 2026-09-17 | [#38878](https://github.com/sgl-project/sglang/pull/38878) | merged | [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-20 | [#39928](https://github.com/sgl-project/sglang/pull/39928) | merged | [Qwen4-Exp] Build the offloaded PLE table on the meta device so --ple-offload-embedding never materialises it on the accelerator | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-22 | [#40501](https://github.com/sgl-project/sglang/pull/40501) | merged | [Qwen3.8-Next] Pipeline-parallel serving and PD-prefill MTP for Qwen4-Exp | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-09-30 | [#39614](https://github.com/sgl-project/sglang/pull/39614) | merged | [Qwen4-Exp] Optional fp8 (e4m3) storage for the compressed QSA indexer cache | `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |
| 2026-10-04 | [#42478](https://github.com/sgl-project/sglang/pull/42478) | merged | [Refactor] Build the Qwen4 experimental decoders from stage boundaries | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` |
| 2026-10-09 | [#42175](https://github.com/sgl-project/sglang/pull/42175) | merged | [Performance] Optimize Qwen3.8-Flash-Next BF16 decode on Blackwell | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-10-26 | [#46543](https://github.com/sgl-project/sglang/pull/46543) | merged | [Refactor] qwen4: Write QSA top-k and PLE batch breaks into caller-held outputs | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-05 | [#38900](https://github.com/sgl-project/sglang/pull/38900) | merged | [Fix] qwen4: Release loader parameter snapshot before quantization post-processing | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-07 | [#48689](https://github.com/sgl-project/sglang/pull/48689) | merged | [Feat] qwen4-exp: accept HMM devices for the file-backed PLE table | `test/registered/unit/models/test_qwen4_exp_ple_table.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-10 | [#43032](https://github.com/sgl-project/sglang/pull/43032) | merged | [Feat] Qwen3.8-Flash-Next: Avoid padded PLE prefill activations | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-14 | [#50318](https://github.com/sgl-project/sglang/pull/50318) | merged | [Perf] qwen4-exp: gather prefill PLE rows on the host for the file-backed table | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_ple_table.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-15 | [#43048](https://github.com/sgl-project/sglang/pull/43048) | merged | [Feat] qwen4-exp: Support GR and PLE sequence parallelism | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` |
| 2026-11-17 | [#37570](https://github.com/sgl-project/sglang/pull/37570) | merged | [Feat] [NPU] Qwen3.8-Flash-Next: Support graph replay, MTP, and Triton kernels | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-17 | [#44447](https://github.com/sgl-project/sglang/pull/44447) | merged | [Feat] KVShard: Enable KV cache sharding for Qwen3.8 Flash Next | `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` |
| 2026-11-19 | [#48249](https://github.com/sgl-project/sglang/pull/48249) | merged | [Perf] qwen4: pin the offloaded PLE table at its exact size | `python/sglang/srt/models/qwen4_exp_ple_table.py` |
| 2026-11-26 | [#46248](https://github.com/sgl-project/sglang/pull/46248) | merged | [Feat] hicache: Add unified Engram store and support Qwen4-Exp | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-28 | [#48648](https://github.com/sgl-project/sglang/pull/48648) | merged | [Perf] [AMD] Qwen4-Exp/HC: Fuse decode-sized hyper-connection norm and inject into FlyDSL mix | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-11-30 | [#51216](https://github.com/sgl-project/sglang/pull/51216) | merged | [Fix] qwen4: Align fused verify state rows with PP commit | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-03 | [#50024](https://github.com/sgl-project/sglang/pull/50024) | merged | [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-07 | [#55674](https://github.com/sgl-project/sglang/pull/55674) | merged | [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp | `python/sglang/srt/configs/qwen4_exp.py`, `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |

## 逐 PR diff 审计卡

### PR #39662 - [qwen 3.8 next] change the testing model in test_qwen4_exp_models.py

- 链接: https://github.com/sgl-project/sglang/pull/39662
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_qwen4_exp_models.py`；关联提交 `43390f63f57c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_qwen4_exp_models.py
@@ -15,7 +15,7 @@
-MODEL = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
+MODEL = "nvidia/Qwen3.8-Flash-Next-NVFP4"
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_qwen4_exp_models.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/e2e/models/test_qwen4_exp_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38878 - [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP

- 链接: https://github.com/sgl-project/sglang/pull/38878
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `11c35b8433e8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+37/-10，可读 patch 96 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +24/-2 (26 lines); hunks: -61,7 +61,9; -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, load_qwen4_exp_ple_shard，涉及 `load_weights, load_qwen4_exp_ple_shard`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +24/-2 (26 lines); hunks: -61,7 +61,9; -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, load_qwen4_exp_ple_shard
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -61,7 +61,9 @@
-from sglang.srt.utils import logger
+from sglang.srt.utils import get_bool_env_var, is_hip, logger
+_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()
@@ -1786,12 +1788,21 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+        # A fused shared expert lives in routed slot `num_experts`, so the
+        # mapping has to cover one more expert than the config declares.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +24/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #39928 - [Qwen4-Exp] Build the offloaded PLE table on the meta device so --ple-offload-embedding never materialises it on the accelerator

- 链接: https://github.com/sgl-project/sglang/pull/39928
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `e97614d10c8e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+74/-18，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +26/-18 (44 lines); hunks: -508,20 +508,32 @@ def __init__(; -771,6 +783,8 @@ class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):; symbols: __init__, _splitmix64, Qwen4ExpPinnedHostEmbedding，涉及 `__init__, _splitmix64, Qwen4ExpPinnedHostEmbedding`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +26/-18 (44 lines); hunks: -508,20 +508,32 @@ def __init__(; -771,6 +783,8 @@ class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):; symbols: __init__, _splitmix64, Qwen4ExpPinnedHostEmbedding
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -508,20 +508,32 @@ def __init__(
-        self.ngram_embedding = VocabParallelEmbedding(
-            padded_vocab_size,
-            self.head_dim_per_ngram,
-            params_dtype=(
-                torch.float8_e4m3fn
-                if _ple_table_is_fp8(config, quant_config, ngram_prefix)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +26/-18
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/embeddings/test_qwen4_ple_offload.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40501 - [Qwen3.8-Next] Pipeline-parallel serving and PD-prefill MTP for Qwen4-Exp

- 链接: https://github.com/sgl-project/sglang/pull/40501
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `6fd98c98b95f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+194/-43，可读 patch 424 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +75/-16 (91 lines); hunks: -2,7 +2,7; -46,9 +46,13; symbols: Qwen4ExpModel, _build_embed_tokens, __init__, forward，涉及 `Qwen4ExpModel, _build_embed_tokens, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +75/-16 (91 lines); hunks: -2,7 +2,7; -46,9 +46,13; symbols: Qwen4ExpModel, _build_embed_tokens, __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -2,7 +2,7 @@
-from typing import Any, Iterable, Optional, Set, Tuple
+from typing import Any, Iterable, Optional, Set, Tuple, Union
@@ -46,9 +46,13 @@
-from sglang.srt.layers.utils import get_layer_id
+from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +75/-16
- 验证与风险: diff 自带测试面 `test/registered/unit/disaggregation/test_disaggregation_wire.py`, `test/registered/unit/server_args/test_server_args.py`, `test/registered/unit/spec/test_eagle_worker_v2_topk1_fastpath.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39614 - [Qwen4-Exp] Optional fp8 (e4m3) storage for the compressed QSA indexer cache

- 链接: https://github.com/sgl-project/sglang/pull/39614
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`；关联提交 `eb9c9ee99d47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+416/-54，可读 patch 937 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0 (11 lines); hunks: -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _qwen4_exp_overrides，涉及 `_qwen4_exp_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0 (11 lines); hunks: -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _qwen4_exp_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
@@ -75,6 +75,17 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
+    if cfg.qsa_indexer_dtype == "fp8_e4m3":
+        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.
+        platform = get_platform()
+        if not (platform.is_cuda and (platform.is_sm90 or platform.is_sm100)):
+            raise ValueError(
+                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100 GPU"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +11/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py`, `test/registered/unit/disaggregation/test_disaggregation_wire.py`, `test/registered/unit/test_model_overrides.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42478 - [Refactor] Build the Qwen4 experimental decoders from stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42478
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`；关联提交 `f07c1a398efd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+857/-307，可读 patch 1453 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +176/-161 (337 lines); hunks: -26,24 +26,27; -70,6 +73,7; symbols: forward, Qwen4ExpLayerExtensionMixin, _MixStreams, __init__，涉及 `forward, Qwen4ExpLayerExtensionMixin, _MixStreams`；`test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: _residual_ops, unused, _sliced_over_attention_tp, TestQwen4ExpPleRows，涉及 `_residual_ops, unused, _sliced_over_attention_tp`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +176/-161 (337 lines); hunks: -26,24 +26,27; -70,6 +73,7; symbols: forward, Qwen4ExpLayerExtensionMixin, _MixStreams, __init__
  - `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0 (64 lines); hunks: -0,0 +1,64; symbols: _residual_ops, unused, _sliced_over_attention_tp, TestQwen4ExpPleRows
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -26,24 +26,27 @@
-    attn_tp_all_gather,
-    get_dp_global_num_tokens,
-    get_global_dp_buffer,
-    get_local_dp_buffer,
-from sglang.srt.layers.layer_boundary import get_attn_tp_context
+from sglang.srt.layers.layer_boundary import (
diff -- test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py
@@ -0,0 +1,64 @@
+"""A Qwen4-exp PLE layer reads its input on full attention rows."""
+import unittest
+from types import SimpleNamespace
+import test_declared_decoder_boundary as fixture
+from sglang.srt.layers.layer_boundary.contracts import BatchVariant
+from sglang.srt.layers.layer_boundary.layout import TokenAxis
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +176/-161
  - tests: `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` added +64/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/layer_boundary/test_gated_residual_ops.py`, `test/registered/unit/layer_boundary/test_moe_output_reduction.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`, `test/registered/unit/layer_boundary/test_stage_producers_leave_sums.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42175 - [Performance] Optimize Qwen3.8-Flash-Next BF16 decode on Blackwell

- 链接: https://github.com/sgl-project/sglang/pull/42175
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `0eb24e7d5b0b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 21 个文件，+943/-73，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +117/-11 (128 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +117/-11 (128 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +117/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46543 - [Refactor] qwen4: Write QSA top-k and PLE batch breaks into caller-held outputs

- 链接: https://github.com/sgl-project/sglang/pull/46543
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `5e420a125867`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+95/-29，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +49/-24 (73 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +49/-24 (73 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +49/-24
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38900 - [Fix] qwen4: Release loader parameter snapshot before quantization post-processing

- 链接: https://github.com/sgl-project/sglang/pull/38900
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `ab1464c8d377`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+7/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +7/-2 (9 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +7/-2 (9 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +7/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48689 - [Feat] qwen4-exp: accept HMM devices for the file-backed PLE table

- 链接: https://github.com/sgl-project/sglang/pull/48689
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp_ple_table.py`；关联提交 `bb874848bb74`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+63/-25，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6 (51 lines)；`python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12 (23 lines)。
- 代码 diff 细节:
  - `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6 (51 lines)
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12 (23 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +45/-6
  - runtime: `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +11/-12
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_qwen4_exp_ple_table.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43032 - [Feat] Qwen3.8-Flash-Next: Avoid padded PLE prefill activations

2026-11-10 合并于 [626b95d5](https://github.com/sgl-project/sglang/commit/626b95d503321e01bd145b12b2f82aac43d78fc0)。已逐文件检查[完整的 824 行 diff](https://github.com/sgl-project/sglang/pull/43032/files)，共 5 个文件，+719/−4。

- **动机。** 同一个 batch 的请求长度不等时，原先的 PLE（per-layer embedding）prefill 短卷积会将每行补齐到最长请求。新路径直接消费紧凑排列的 token，通过前缀和定位请求边界。
- **模型入口。** `qwen4_exp.py` 中的 `_prepare_ple_batch` 为 EXTEND 和 MIXED 保留前缀和。`_use_qwen4_varlen_prefill` 检查开关、平台、执行阶段和张量条件。`_short_conv` 调用新算子后仍执行 `return F.silu(conv_output)`。
- **计算与状态。** `kernels/ops/mamba/__init__.py` 注册了算子。`qwen4_short_conv.py` 的卷积从请求已有状态和当前输入读取对应时间步，另一个 kernel 写回新状态以及可选的 radix 快照，并跳过 0 号槽位。
- **回归覆盖。** `test_qwen4_short_conv.py` 使用分组卷积参考实现比对输出与状态，覆盖空请求、跟踪位置和分块输入。`test_prefill_cuda_graph_runner_helpers.py` 验证图重放能读取变化后的长度和空行。[实测示例](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md)给出后续 Qwen4 权重上的 trace 对照。

### PR #50318 - [Perf] qwen4-exp: gather prefill PLE rows on the host for the file-backed table

- 链接: https://github.com/sgl-project/sglang/pull/50318
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_ple_table.py`；关联提交 `5f9e4bb61e00`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+326/-10，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +66/-8 (74 lines)；`test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0 (73 lines)；`python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2 (65 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +66/-8 (74 lines)
  - `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0 (73 lines)
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2 (65 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +66/-8; `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +63/-2
  - tests: `test/registered/unit/models/test_qwen4_exp_ple_table.py` modified +73/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_qwen4_exp_ple_table.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43048 - [Feat] qwen4-exp: Support GR and PLE sequence parallelism

- 链接: https://github.com/sgl-project/sglang/pull/43048
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`；关联提交 `e4c3f001d6bc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+458/-51，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +118/-18 (136 lines)；`test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1 (138 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +118/-18 (136 lines)
  - `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1 (138 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +118/-18
  - tests: `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` modified +137/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37570 - [Feat] [NPU] Qwen3.8-Flash-Next: Support graph replay, MTP, and Triton kernels

- 链接: https://github.com/sgl-project/sglang/pull/37570
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `eef42710c450`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 14 个文件，+952/-76，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +45/-20 (65 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +45/-20 (65 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +45/-20
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44447 - [Feat] KVShard: Enable KV cache sharding for Qwen3.8 Flash Next

- 链接: https://github.com/sgl-project/sglang/pull/44447
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`；关联提交 `09185be8f9d1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 22 个文件，+1404/-56，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0 (260 lines)；`test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0 (27 lines)；`python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15 (75 lines)；`python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3 (12 lines)。
- 代码 diff 细节:
  - `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0 (260 lines)
  - `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0 (27 lines)
  - `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15 (75 lines)
  - `python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3 (12 lines)
  - `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +3/-2 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` added +260/-0; `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` added +27/-0
  - runtime: `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +60/-15; `python/sglang/srt/model_executor/pool_configurator.py` modified +9/-3; `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +3/-2; `python/sglang/srt/layers/attention/kv_shard_hooks.py` modified +4/-0; `python/sglang/srt/disaggregation/common/conn.py` modified +60/-9; `python/sglang/srt/disaggregation/mooncake/conn.py` modified +51/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py`, `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48249 - [Perf] qwen4: pin the offloaded PLE table at its exact size

- 链接: https://github.com/sgl-project/sglang/pull/48249
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp_ple_table.py`；关联提交 `f29cc397a29a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+84/-8，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1 (24 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1 (24 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp_ple_table.py` modified +23/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp_ple_table.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46248 - [Feat] hicache: Add unified Engram store and support Qwen4-Exp

- 链接: https://github.com/sgl-project/sglang/pull/46248
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `dd87c5fd0b19`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 11 个文件，+779/-2，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +8/-2 (10 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +8/-2 (10 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +8/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48648 - [Perf] [AMD] Qwen4-Exp/HC: Fuse decode-sized hyper-connection norm and inject into FlyDSL mix

- 链接: https://github.com/sgl-project/sglang/pull/48648
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `84d6cf2b22fa`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 7 个文件，+813/-27，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +20/-19 (39 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +20/-19 (39 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +20/-19
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51216 - [Fix] qwen4: Align fused verify state rows with PP commit

- 链接: https://github.com/sgl-project/sglang/pull/51216
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `faa190e24a93`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+371/-49，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +40/-45 (85 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +40/-45 (85 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +40/-45
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50024 - [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/50024
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `37c6b4cf167b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+50/-13，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +5/-0 (5 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +5/-0 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55674 - [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp

- 状态/时间: merged / 2026-12-07T22:34:16Z

公开的稠密与 MoE 检查点类别不同于实验版运行时名称。加载器复制配置后转换架构和嵌套文本、视觉配置，并保留来源类型，稠密模型没有专家时清空相应字段。配置测试覆盖两个别名，稠密模型还会拒绝 layernorm 序列并行。

`normalized = copy.deepcopy(config_dict)` · [改动源码: `python/sglang/srt/configs/qwen4_exp.py`](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/python/sglang/srt/configs/qwen4_exp.py) · [完整补丁 383 行，6 个文件，+232/−10](https://github.com/sgl-project/sglang/pull/55674/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
