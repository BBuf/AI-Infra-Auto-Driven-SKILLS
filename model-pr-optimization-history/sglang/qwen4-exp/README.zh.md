# SGLang Qwen4-Exp (Qwen3.8-Flash-Next) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` | [#39614](https://github.com/sgl-project/sglang/pull/39614), [#52107](https://github.com/sgl-project/sglang/pull/52107), [#55674](https://github.com/sgl-project/sglang/pull/55674), [#55684](https://github.com/sgl-project/sglang/pull/55684) |
| `python/sglang/srt/configs/qwen4_exp.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `python/sglang/srt/models/qwen4_exp.py` | [#37570](https://github.com/sgl-project/sglang/pull/37570), [#38878](https://github.com/sgl-project/sglang/pull/38878), [#38900](https://github.com/sgl-project/sglang/pull/38900), [#39928](https://github.com/sgl-project/sglang/pull/39928), [#40501](https://github.com/sgl-project/sglang/pull/40501), [#42175](https://github.com/sgl-project/sglang/pull/42175), [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43032](https://github.com/sgl-project/sglang/pull/43032), [#43048](https://github.com/sgl-project/sglang/pull/43048), [#46248](https://github.com/sgl-project/sglang/pull/46248), [#46421](https://github.com/sgl-project/sglang/pull/46421), [#46543](https://github.com/sgl-project/sglang/pull/46543), ... (26 total) |
| `python/sglang/srt/models/qwen4_exp_mtp.py` | [#55468](https://github.com/sgl-project/sglang/pull/55468), [#55681](https://github.com/sgl-project/sglang/pull/55681), [#60336](https://github.com/sgl-project/sglang/pull/60336) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_kv_cache_sharding_nixl.py` | [#44447](https://github.com/sgl-project/sglang/pull/44447) |
| `test/registered/e2e/disaggregation/test_qwen4_exp_pd_prefill_cp.py` | 未匹配到收录的 PR |
| `test/registered/e2e/models/test_qwen4_exp_models.py` | [#39662](https://github.com/sgl-project/sglang/pull/39662) |
| `test/registered/unit/layer_boundary/test_qwen4_exp_ple_rows.py` | [#42478](https://github.com/sgl-project/sglang/pull/42478), [#43048](https://github.com/sgl-project/sglang/pull/43048) |
| `test/registered/unit/models/test_qwen4_exp_language_model_only.py` | [#51663](https://github.com/sgl-project/sglang/pull/51663), [#58663](https://github.com/sgl-project/sglang/pull/58663) |
| `test/registered/unit/models/test_qwen4_exp_short_conv_split.py` | [#46421](https://github.com/sgl-project/sglang/pull/46421) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 32
- 原文档显式引用补充 PR 数: 2
- 当前文档总 PR 数: 34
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
| 2026-12-09 | [#54948](https://github.com/sgl-project/sglang/pull/54948) | merged | [Fix] qwen4_exp: Drop pending PLE prefetches when a forward aborts | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-09 | [#55193](https://github.com/sgl-project/sglang/pull/55193) | merged | [Perf] [AMD] qwen4-exp: Qwen4 Day0-4 Pack the BF16 GDN input projections and take tuned row-major small-M GEMMs on gfx950 | `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py`, `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-09 | [#56689](https://github.com/sgl-project/sglang/pull/56689) | merged | [Fix] qwen4_exp: Read the AITER switch through use_aiter() | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-09 | [#55681](https://github.com/sgl-project/sglang/pull/55681) | merged | [Feat] qwen4: Capture aux hidden states for EAGLE3 and DFlash drafts | `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_mtp.py` |
| 2026-12-12 | [#55888](https://github.com/sgl-project/sglang/pull/55888) | merged | [Perf] startup: Read the checkpoint into the page cache during startup and slim the Qwen4 weight load | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-14 | [#55468](https://github.com/sgl-project/sglang/pull/55468) | merged | [Feat] spec: DMTP (native MTP T1 + dual-anchor DFlash2) for Qwen4 | `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_mtp.py` |
| 2026-12-15 | [#55684](https://github.com/sgl-project/sglang/pull/55684) | merged | [Feat] kv-cache: Add the fp4_e4m3_block16 KV cache for Qwen4 QSA | `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |
| 2026-12-17 | [#47673](https://github.com/sgl-project/sglang/pull/47673) | merged | [Feat] qwen4-exp: Add local and auto/manual remote Engram storage | `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-20 | [#46421](https://github.com/sgl-project/sglang/pull/46421) | merged | [Fix] [AMD] qwen4_exp: Split the PLE prefill short conv under the int32 limit | `test/registered/unit/models/test_qwen4_exp_short_conv_split.py`, `python/sglang/srt/models/qwen4_exp.py` |
| 2026-12-20 | [#51663](https://github.com/sgl-project/sglang/pull/51663) | merged | [Feat] qwen4_exp: Support --language-model-only | `test/registered/unit/models/test_qwen4_exp_language_model_only.py`, `python/sglang/srt/server_args.py` |
| 2026-12-22 | [#52107](https://github.com/sgl-project/sglang/pull/52107) | merged | [Perf] [NPU] qwen3.8-flash-next: Optimize sparse attention and prefill on A3 | `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` |
| 2026-12-23 | [#60336](https://github.com/sgl-project/sglang/pull/60336) | merged | [Fix] qwen: Pass M-RoPE positions in multimodal Qwen 3.5 and Qwen 4 MTP | `python/sglang/srt/models/qwen4_exp_mtp.py` |
| 2026-12-24 | [#58663](https://github.com/sgl-project/sglang/pull/58663) | merged | [Feat] qwen4: Support Cloudflare Clef-2 decision model and cookbook | `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_language_model_only.py` |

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

- 链接: https://github.com/sgl-project/sglang/pull/43032
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `626b95d50332`；保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+719/-4，可读 patch 803 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +77/-0 (77 lines); hunks: -182,6 +182,7 @@ class _PLEBatch(msgspec.Struct, frozen=True):; -285,6 +286,7 @@ def _prepare_ple_batch(; symbols: _PLEBatch, _prepare_ple_batch, _pad_token_rows，涉及 `_PLEBatch, _prepare_ple_batch, _pad_token_rows`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +77/-0 (77 lines); hunks: -182,6 +182,7 @@ class _PLEBatch(msgspec.Struct, frozen=True):; -285,6 +286,7 @@ def _prepare_ple_batch(; symbols: _PLEBatch, _prepare_ple_batch, _pad_token_rows
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -182,6 +182,7 @@ class _PLEBatch(msgspec.Struct, frozen=True):
+    query_start_loc: torch.Tensor | None
@@ -285,6 +286,7 @@ def _prepare_ple_batch(
+    packed_query_start_loc = None
@@ -333,6 +335,11 @@ def _prepare_ple_batch(
+        if mode in (
+            ForwardMode.EXTEND,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +77/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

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

### PR #54948 - [Fix] qwen4_exp: Drop pending PLE prefetches when a forward aborts

- 链接: https://github.com/sgl-project/sglang/pull/54948
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `b9903537f848`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+107/-35，可读 patch 167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +49/-34 (83 lines); hunks: -1531,6 +1531,13 @@ def _consume_prefetched_embeddings(; -2382,41 +2389,49 @@ def forward(; symbols: _consume_prefetched_embeddings, drop_prefetch, forward，涉及 `_consume_prefetched_embeddings, drop_prefetch, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +49/-34 (83 lines); hunks: -1531,6 +1531,13 @@ def _consume_prefetched_embeddings(; -2382,41 +2389,49 @@ def forward(; symbols: _consume_prefetched_embeddings, drop_prefetch, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -1531,6 +1531,13 @@ def _consume_prefetched_embeddings(
+    def drop_prefetch(self) -> None:
+        if self._prefetch_state is not None:
+            torch.get_device_module().current_stream().wait_stream(
+                self._prefetch_stream
+            )
+            self._prefetch_state = None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +49/-34
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55193 - [Perf] [AMD] qwen4-exp: Qwen4 Day0-4 Pack the BF16 GDN input projections and take tuned row-major small-M GEMMs on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/55193
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py`；关联提交 `8e172904b779`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+103/-11，可读 patch 181 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py` added +50/-0 (50 lines); hunks: -0,0 +1,50; symbols: TestQwen4ExpPackedInProjGfx950, test_qwen4_exp_text_is_in_rocm_packed_fp8_types, test_rowmajor_table_covers_qwen4_35b_shapes, test_conditional_generation_forwards_prepare_before_cuda_graph_capture，涉及 `TestQwen4ExpPackedInProjGfx950, test_qwen4_exp_text_is_in_rocm_packed_fp8_types, test_rowmajor_table_covers_qwen4_35b_shapes`；`python/sglang/srt/models/qwen4_exp.py` modified +22/-2 (24 lines); hunks: -66,7 +66,10; -113,10 +116,18; symbols: _ple_table_is_fp8, __init__，涉及 `_ple_table_is_fp8, __init__`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py` added +50/-0 (50 lines); hunks: -0,0 +1,50; symbols: TestQwen4ExpPackedInProjGfx950, test_qwen4_exp_text_is_in_rocm_packed_fp8_types, test_rowmajor_table_covers_qwen4_35b_shapes, test_conditional_generation_forwards_prepare_before_cuda_graph_capture
  - `python/sglang/srt/models/qwen4_exp.py` modified +22/-2 (24 lines); hunks: -66,7 +66,10; -113,10 +116,18; symbols: _ple_table_is_fp8, __init__
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py
@@ -0,0 +1,50 @@
+"""Qwen4-Exp BF16 packed GDN in_proj + gfx950 row-major shape registration."""
+import unittest
+from unittest.mock import MagicMock
+from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
+from sglang.srt.models import qwen3_5 as q35
+from sglang.srt.models.qwen4_exp import (
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -66,7 +66,10 @@
-from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
+from sglang.srt.layers.quantization.unquant import (
+    UnquantizedEmbeddingMethod,
+    register_gfx950_unquantized_gemm_shapes,
+)
@@ -113,10 +116,18 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py` added +50/-0
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +22/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_qwen4_exp_packed_in_proj_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56689 - [Fix] qwen4_exp: Read the AITER switch through use_aiter()

- 链接: https://github.com/sgl-project/sglang/pull/56689
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `2814608a6cf9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-3，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +2/-3 (5 lines); hunks: -117,17 +117,16。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +2/-3 (5 lines); hunks: -117,17 +117,16
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -117,17 +117,16 @@
-    get_bool_env_var,
-    is_hip,
+from sglang.srt.utils.aiter import use_aiter
-_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()
+_use_aiter = use_aiter()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55681 - [Feat] qwen4: Capture aux hidden states for EAGLE3 and DFlash drafts

- 链接: https://github.com/sgl-project/sglang/pull/55681
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_mtp.py`；关联提交 `0f853ba6428b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+30/-25，可读 patch 120 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +29/-18 (47 lines); hunks: -1936,16 +1936,18 @@ def _prepare_attn_stage(; -2034,7 +2036,10 @@ def forward(; symbols: _prepare_attn_stage, _run_ffn_stage, forward，涉及 `_prepare_attn_stage, _run_ffn_stage, forward`；`python/sglang/srt/models/qwen4_exp_mtp.py` modified +1/-7 (8 lines); hunks: -206,19 +206,13 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +29/-18 (47 lines); hunks: -1936,16 +1936,18 @@ def _prepare_attn_stage(; -2034,7 +2036,10 @@ def forward(; symbols: _prepare_attn_stage, _run_ffn_stage, forward
  - `python/sglang/srt/models/qwen4_exp_mtp.py` modified +1/-7 (8 lines); hunks: -206,19 +206,13 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -1936,16 +1936,18 @@ def _prepare_attn_stage(
+        captured: Optional[AuxHiddenStateList] = None,
-        if self.ple is None:
-            return self.attn_boundary.prepare(hidden_states, forward_batch)
-            return self.attn_boundary.prepare(hidden_states, forward_batch)
+            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
+        if captured is not None:
diff -- python/sglang/srt/models/qwen4_exp_mtp.py
@@ -206,19 +206,13 @@ def forward(
-                model_output = self.model(
+                hidden_states, hc_hidden_states, _ = self.model(
-            hc_hidden_states = None
-            if isinstance(model_output, tuple):
-                hidden_states, hc_hidden_states = model_output
-            else:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +29/-18; `python/sglang/srt/models/qwen4_exp_mtp.py` modified +1/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_mtp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55888 - [Perf] startup: Read the checkpoint into the page cache during startup and slim the Qwen4 weight load

- 链接: https://github.com/sgl-project/sglang/pull/55888
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `6c6657e6858d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+523/-6，可读 patch 600 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/qwen4_exp.py` modified +29/-1 (30 lines); hunks: -2,6 +2,7; -2552,6 +2553,32 @@ def forward(; symbols: forward, _expert_mapping_matcher, match, Qwen4ExpForConditionalGeneration，涉及 `forward, _expert_mapping_matcher, match`。
- 代码 diff 细节:
  - `python/sglang/srt/models/qwen4_exp.py` modified +29/-1 (30 lines); hunks: -2,6 +2,7; -2552,6 +2553,32 @@ def forward(; symbols: forward, _expert_mapping_matcher, match, Qwen4ExpForConditionalGeneration
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -2,6 +2,7 @@
+import re
@@ -2552,6 +2553,32 @@ def forward(
+def _expert_mapping_matcher(expert_params_mapping):
+    """The entries of ``expert_params_mapping`` whose weight name occurs in a
+    checkpoint name, in mapping order: what a scan of the whole mapping visits,
+    without testing every expert of every projection for each name."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/qwen4_exp.py` modified +29/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/qwen4_exp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #55468 - [Feat] spec: DMTP (native MTP T1 + dual-anchor DFlash2) for Qwen4

- 链接: https://github.com/sgl-project/sglang/pull/55468
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp_mtp.py`；关联提交 `7b666974bec6`
- 自动提取（不是人工审计）: GitHub files API，13 个文件，+916/-32，可读补丁 1262 行。

- `python/sglang/srt/models/qwen4_exp.py` modified +19/-6 (25 lines); hunks: -2302,6 +2302,15 @@ def forward(; -2474,6 +2483,8 @@ def forward(; symbols: forward, Qwen4ExpModel, set_dflash_layers_to_capture, _build_embed_tokens
- `python/sglang/srt/models/qwen4_exp_mtp.py` modified +13/-4 (17 lines); hunks: -13,7 +13,7; -28,6 +28,8; symbols: Qwen4ExpForCausalLMMTP, __init__, forward

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -2302,6 +2302,15 @@ def forward(
+    capture_final_mix = False
+    def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
+        num_layers = self.config.num_hidden_layers
+        self.capture_final_mix = num_layers in layers_to_capture
+        super().set_dflash_layers_to_capture(
+            [layer_id for layer_id in layers_to_capture if layer_id != num_layers]
diff -- python/sglang/srt/models/qwen4_exp_mtp.py
@@ -13,7 +13,7 @@
-from sglang.srt.layers.logits_processor import LogitsProcessor
+from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
@@ -28,6 +28,8 @@
+    draft_extend_hidden_only = False
@@ -217,9 +219,16 @@ def forward(
-        logits_output = self.logits_processor(
```

### PR #55684 - [Feat] kv-cache: Add the fp4_e4m3_block16 KV cache for Qwen4 QSA

- 链接: https://github.com/sgl-project/sglang/pull/55684
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp.py`；关联提交 `a793c21eefe7`
- 自动提取（不是人工审计）: GitHub files API，23 个文件，+1496/-101，可读补丁 2199 行。

- `python/sglang/srt/models/qwen4_exp.py` modified +40/-1 (41 lines); hunks: -17,7 +17,12; -114,6 +119,7; symbols: _HCNorms, _fused_kv_fp4_supported, _kv_fp4_round_trip, _has_ple
- `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +89/-0 (89 lines); hunks: -17,6 +17,28; -69,6 +91,7 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _checkpoint_kv_cache_quant_algo, _dflash_draft_kind, _qwen4_exp_overrides

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -17,7 +17,12 @@
-from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
+from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
+from sglang.srt.configs.qwen4_exp import (
+    QWEN4_MODEL_TYPES,
+    Qwen4ExpConfig,
+    Qwen4ExpTextConfig,
diff -- python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
@@ -17,6 +17,28 @@
+def _checkpoint_kv_cache_quant_algo(hf_config: Any):
+    for config in (hf_config, getattr(hf_config, "text_config", None)):
+        quant = getattr(config, "quantization_config", None)
+        if not isinstance(quant, dict):
+            continue
+        for scope in (quant, quant.get("quantization") or {}):
```

### PR #47673 - [Feat] qwen4-exp: Add local and auto/manual remote Engram storage

- 链接: https://github.com/sgl-project/sglang/pull/47673
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`；关联提交 `c7c5f214ae03`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+588/-38，可读补丁 805 行。

- `python/sglang/srt/models/qwen4_exp.py` modified +23/-5 (28 lines); hunks: -555,10 +555,13 @@ def _ple_track_targets(; -731,6 +734,12 @@ def __init__(; symbols: _ple_track_targets, _pad_token_rows, __init__

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -555,10 +555,13 @@ def _ple_track_targets(
-def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
+def _pad_token_rows(
+    x: torch.Tensor, total_tokens: int, pad_value: int | torch.Tensor = 0
+) -> torch.Tensor:
-    out = x.new_zeros((total_tokens, *x.shape[1:]))
+    out = x.new_empty((total_tokens, *x.shape[1:]))
```

### PR #46421 - [Fix] [AMD] qwen4_exp: Split the PLE prefill short conv under the int32 limit

- 链接: https://github.com/sgl-project/sglang/pull/46421
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_short_conv_split.py`；关联提交 `14bd51687802`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+194/-5，可读补丁 224 行。

- `test/registered/unit/models/test_qwen4_exp_short_conv_split.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: _build_layer, TestQwen4ExpShortConvSplit, test_padded_prefill_conv_is_split_under_the_limit, run
- `python/sglang/srt/models/qwen4_exp.py` modified +38/-5 (43 lines); hunks: -555,6 +555,39 @@ def _ple_track_targets(; -1396,21 +1429,21 @@ def _short_conv(; symbols: _ple_track_targets, _short_conv1d, conv, _pad_token_rows

```diff
diff -- test/registered/unit/models/test_qwen4_exp_short_conv_split.py
@@ -0,0 +1,156 @@
+"""The Qwen4-Exp PLE prefill short conv stays under the int32 element limit."""
+import unittest
+import weakref
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
+import torch
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -555,6 +555,39 @@ def _ple_track_targets(
+# The PLE short conv is depthwise and dilated. PyTorch does not send dilated grouped
+# convs to MIOpen, so ROCm runs PyTorch's native depthwise kernel, which rejects
+# inputs and outputs with 2**31 - 1 or more elements.
+_SHORT_CONV_MAX_NUMEL = torch.iinfo(torch.int32).max
+def _short_conv1d(conv_input: torch.Tensor, weight: torch.Tensor, dilation: int):
+    """Depthwise conv of [rows, channels, halo + width] into [rows, channels, width].
```

### PR #51663 - [Feat] qwen4_exp: Support --language-model-only

- 链接: https://github.com/sgl-project/sglang/pull/51663
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/models/test_qwen4_exp_language_model_only.py`；关联提交 `0f4e0ebe8a72`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+204/-0，可读补丁 233 行。

- `test/registered/unit/models/test_qwen4_exp_language_model_only.py` added +112/-0 (112 lines); hunks: -0,0 +1,112; symbols: _hf_config, _RecordingTextModel, __init__, forward
- `python/sglang/srt/server_args.py` modified +1/-0 (1 lines); hunks: -387,6 +387,7 @@ def resolved_dict(self) -> dict[str, Any]:; symbols: resolved_dict

```diff
diff -- test/registered/unit/models/test_qwen4_exp_language_model_only.py
@@ -0,0 +1,112 @@
+"""`--language-model-only` on Qwen4-Exp: the text-only forward passes the 1-D
+positions it is given to the language model, with M-RoPE off.
+The real `__init__` and `forward` run on CPU. Only the text model, the LM head,
+the logits processor and the vision tower are replaced, so whether M-RoPE is on
+and which positions reach the text model are decided by the code under test.
+"""
diff -- python/sglang/srt/server_args.py
@@ -387,6 +387,7 @@ def resolved_dict(self) -> dict[str, Any]:
+        "Qwen4ExpForConditionalGeneration",
```

### PR #52107 - [Perf] [NPU] qwen3.8-flash-next: Optimize sparse attention and prefill on A3

- 链接: https://github.com/sgl-project/sglang/pull/52107
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`, `python/sglang/srt/models/qwen4_exp.py`；关联提交 `cb7bfd2992eb`
- 自动提取（不是人工审计）: GitHub files API，25 个文件，+1799/-168，可读补丁 2555 行。

- `python/sglang/srt/models/qwen4_exp.py` modified +17/-1 (18 lines); hunks: -136,6 +136,9; -664,6 +667,14 @@ def __init__(; symbols: __init__, forward, self_attention
- `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +10/-2 (12 lines); hunks: -181,8 +181,16 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any)...; symbols: _qwen4_exp_overrides

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -136,6 +136,9 @@
+    from sgl_kernel_npu.operators.activation import (
+        fused_sigmoid_mul as npu_fused_sigmoid_mul,
+    )
@@ -664,6 +667,14 @@ def __init__(
+        if _is_npu:
+            from sgl_kernel_npu.operators.norm import (
diff -- python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py
@@ -181,8 +181,16 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) -> dict:
+        if get_platform().is_npu:
+            from sglang.srt.hardware_backend.npu.attention.qsa_config import (
+                supports_npu_qsa_block_path,
+            )
+            if supports_npu_qsa_block_path(profile):
+                overrides["page_size"] = 128
```

### PR #60336 - [Fix] qwen: Pass M-RoPE positions in multimodal Qwen 3.5 and Qwen 4 MTP

- 链接: https://github.com/sgl-project/sglang/pull/60336
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp_mtp.py`；关联提交 `6e842578fa10`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+16/-0，可读补丁 51 行。

- `python/sglang/srt/models/qwen4_exp_mtp.py` modified +3/-0 (3 lines); hunks: -39,6 +39,7 @@ def __init__(; -203,6 +204,8 @@ def forward(; symbols: __init__, forward

```diff
diff -- python/sglang/srt/models/qwen4_exp_mtp.py
@@ -39,6 +39,7 @@ def __init__(
+        self.is_mrope_enabled = self._is_mrope_enabled(config)
@@ -203,6 +204,8 @@ def forward(
+        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
+            positions = forward_batch.mrope_positions
```

### PR #58663 - [Feat] qwen4: Support Cloudflare Clef-2 decision model and cookbook

- 链接: https://github.com/sgl-project/sglang/pull/58663
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/qwen4_exp.py`, `test/registered/unit/models/test_qwen4_exp_language_model_only.py`；关联提交 `22b5a17f892a`
- 自动提取（不是人工审计）: GitHub files API，19 个文件，+1308/-35，可读补丁 1638 行。

- `python/sglang/srt/models/qwen4_exp.py` modified +100/-0 (100 lines); hunks: -14,10 +14,14; -53,6 +57,7; symbols: __init__, get_embed_and_head, load_qwen4_exp_ple_shard, _validate_disk_weight_update_source
- `test/registered/unit/models/test_qwen4_exp_language_model_only.py` modified +1/-0 (1 lines); hunks: -35,6 +35,7; symbols: _hf_config

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -14,10 +14,14 @@
+from safetensors import safe_open
+from safetensors.torch import load_file
+from transformers.utils import cached_file
+from sglang.srt.configs.model_config import load_joint_head_config
@@ -53,6 +57,7 @@
+from sglang.srt.layers.joint_schema_head import JointSchemaHead, JointSchemaPooler
diff -- test/registered/unit/models/test_qwen4_exp_language_model_only.py
@@ -35,6 +35,7 @@
+        architectures=None,
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
