# TokenSpeed Llama 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `python/tokenspeed/runtime/models/llama.py` | [#390](https://github.com/lightseekorg/tokenspeed/pull/390), [#593](https://github.com/lightseekorg/tokenspeed/pull/593), [#745](https://github.com/lightseekorg/tokenspeed/pull/745), [#890](https://github.com/lightseekorg/tokenspeed/pull/890), [#1008](https://github.com/lightseekorg/tokenspeed/pull/1008), [#1238](https://github.com/lightseekorg/tokenspeed/pull/1238), [#1299](https://github.com/lightseekorg/tokenspeed/pull/1299), [#1415](https://github.com/lightseekorg/tokenspeed/pull/1415), [#1772](https://github.com/lightseekorg/tokenspeed/pull/1772), [#2355](https://github.com/lightseekorg/tokenspeed/pull/2355), [#2547](https://github.com/lightseekorg/tokenspeed/pull/2547), [#2840](https://github.com/lightseekorg/tokenspeed/pull/2840), ... (21 total) |
| `python/tokenspeed/runtime/models/llama_eagle3.py` | [#295](https://github.com/lightseekorg/tokenspeed/pull/295), [#390](https://github.com/lightseekorg/tokenspeed/pull/390), [#526](https://github.com/lightseekorg/tokenspeed/pull/526), [#596](https://github.com/lightseekorg/tokenspeed/pull/596), [#745](https://github.com/lightseekorg/tokenspeed/pull/745), [#751](https://github.com/lightseekorg/tokenspeed/pull/751), [#837](https://github.com/lightseekorg/tokenspeed/pull/837), [#890](https://github.com/lightseekorg/tokenspeed/pull/890), [#1008](https://github.com/lightseekorg/tokenspeed/pull/1008), [#1299](https://github.com/lightseekorg/tokenspeed/pull/1299), [#1772](https://github.com/lightseekorg/tokenspeed/pull/1772), [#2355](https://github.com/lightseekorg/tokenspeed/pull/2355), ... (16 total) |
| `python/tokenspeed/runtime/models/llama_eagle4.py` | [#2547](https://github.com/lightseekorg/tokenspeed/pull/2547), [#3523](https://github.com/lightseekorg/tokenspeed/pull/3523), [#4012](https://github.com/lightseekorg/tokenspeed/pull/4012), [#5183](https://github.com/lightseekorg/tokenspeed/pull/5183), [#5189](https://github.com/lightseekorg/tokenspeed/pull/5189) |
| `test/runtime/models/test_llama_eagle3.py` | [#1415](https://github.com/lightseekorg/tokenspeed/pull/1415), [#2355](https://github.com/lightseekorg/tokenspeed/pull/2355) |
| `test/runtime/models/test_llama_eagle4.py` | [#2547](https://github.com/lightseekorg/tokenspeed/pull/2547), [#3523](https://github.com/lightseekorg/tokenspeed/pull/3523) |
| `test/runtime/models/test_llama_eagle4_draft_config.py` | [#4012](https://github.com/lightseekorg/tokenspeed/pull/4012) |

## PR 覆盖总览

- Git 时间线核对至 [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)（2026-12-26）
- git 追溯 PR 数: 28
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 28
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-29 | [#295](https://github.com/lightseekorg/tokenspeed/pull/295) | merged | perf: optimize logits allgather and parallelize eagle3 input projection | `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-06-11 | [#390](https://github.com/lightseekorg/tokenspeed/pull/390) | merged | refactor(spec-decode): simplify Llama Eagle3 attention path for #217 (1/3) | `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-06-27 | [#526](https://github.com/lightseekorg/tokenspeed/pull/526) | merged | fix(spec): drive EAGLE3 aux capture layers from the draft config | `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-07-04 | [#593](https://github.com/lightseekorg/tokenspeed/pull/593) | merged | Fix ruff check | `python/tokenspeed/runtime/models/llama.py` |
| 2026-07-07 | [#596](https://github.com/lightseekorg/tokenspeed/pull/596) | merged | fix(spec): fix Kimi DP EAGLE3 mixed-step hang | `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-07-21 | [#751](https://github.com/lightseekorg/tokenspeed/pull/751) | merged | feat(m3): support Eagle3.1 draft checkpoints | `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-07-30 | [#837](https://github.com/lightseekorg/tokenspeed/pull/837) | merged | perf(m3): enable prefill CUDA graph + EAGLE3 draft-loop kernel cleanup | `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-08-01 | [#745](https://github.com/lightseekorg/tokenspeed/pull/745) | merged | refactor(runtime): make ForwardContext tensor-free (restore "Do not contain Tensor")' | `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-08-01 | [#890](https://github.com/lightseekorg/tokenspeed/pull/890) | merged | Revert "refactor(runtime): make ForwardContext tensor-free" | `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-08-09 | [#1008](https://github.com/lightseekorg/tokenspeed/pull/1008) | merged | chore(mla): declare the full_attention cache group at construction | `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-08-25 | [#1238](https://github.com/lightseekorg/tokenspeed/pull/1238) | merged | fix: wire runtime pdl flag to all kernels | `python/tokenspeed/runtime/models/llama.py` |
| 2026-09-03 | [#1299](https://github.com/lightseekorg/tokenspeed/pull/1299) | merged | refactor(runtime): unify eager/graph decode and spec/non-spec sampling paths | `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-09-08 | [#1415](https://github.com/lightseekorg/tokenspeed/pull/1415) | merged | refactor(cache): bind attention layers to cache groups from the plan | `test/runtime/models/test_llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-09-30 | [#1772](https://github.com/lightseekorg/tokenspeed/pull/1772) | merged | refactor(attention): one prologue entry for QK norm, RoPE, KV quantize and the cache write | `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-10-14 | [#2355](https://github.com/lightseekorg/tokenspeed/pull/2355) | merged | feat(spec): give an EAGLE-3 draft layer the sliding window its config declares | `test/runtime/models/test_llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-10-22 | [#2547](https://github.com/lightseekorg/tokenspeed/pull/2547) | merged | feat(spec): add EAGLE-4 speculative decoding | `python/tokenspeed/runtime/models/llama_eagle4.py`, `test/runtime/models/test_llama_eagle4.py`, `python/tokenspeed/runtime/models/llama_eagle3.py` |
| 2026-10-31 | [#2840](https://github.com/lightseekorg/tokenspeed/pull/2840) | merged | fix(spec): refuse EAGLE3/DFLASH on targets that return no aux taps | `python/tokenspeed/runtime/models/llama.py` |
| 2026-10-31 | [#2843](https://github.com/lightseekorg/tokenspeed/pull/2843) | merged | cleanup(models): remove dead code from the model definitions | `python/tokenspeed/runtime/models/llama.py` |
| 2026-11-03 | [#2958](https://github.com/lightseekorg/tokenspeed/pull/2958) | merged | refactor(models): share one gated MLP with per-model fused kernels | `python/tokenspeed/runtime/models/llama.py` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/llama.py` |
| 2026-11-07 | [#3131](https://github.com/lightseekorg/tokenspeed/pull/3131) | merged | refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM | `python/tokenspeed/runtime/models/llama.py` |
| 2026-11-21 | [#3523](https://github.com/lightseekorg/tokenspeed/pull/3523) | merged | fix(eagle4): accept the decode_monokernel key startup sets on draft configs | `test/runtime/models/test_llama_eagle4.py`, `python/tokenspeed/runtime/models/llama_eagle4.py` |
| 2026-11-26 | [#3667](https://github.com/lightseekorg/tokenspeed/pull/3667) | merged | feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver | `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py` |
| 2026-12-01 | [#4012](https://github.com/lightseekorg/tokenspeed/pull/4012) | merged | fix(eagle4): accept draft_moe_quantization in the EAGLE-4 draft config | `test/runtime/models/test_llama_eagle4_draft_config.py`, `python/tokenspeed/runtime/models/llama_eagle4.py` |
| 2026-12-22 | [#4351](https://github.com/lightseekorg/tokenspeed/pull/4351) | merged | feat(dflash,gdn): add adaptive verify with packed rejection sampling and GDN support | `python/tokenspeed/runtime/models/llama.py` |
| 2026-12-23 | [#4444](https://github.com/lightseekorg/tokenspeed/pull/4444) | merged | refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors | `python/tokenspeed/runtime/models/llama.py` |
| 2026-12-25 | [#5183](https://github.com/lightseekorg/tokenspeed/pull/5183) | merged | refactor(runtime): reduce direct transformers dependencies | `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle4.py` |
| 2026-12-25 | [#5189](https://github.com/lightseekorg/tokenspeed/pull/5189) | merged | refactor(config): localize model configs and typing protocols | `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle4.py` |

## 逐 PR diff 审计卡

### PR #295 - perf: optimize logits allgather and parallelize eagle3 input projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/295
- 状态/时间: merged / 2026-05-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `5241fd9d437b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+386/-916，可读 patch 2055 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +14/-4 (18 lines); hunks: -40,6 +40,7; -504,8 +505,16 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +14/-4 (18 lines); hunks: -40,6 +40,7; -504,8 +505,16 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -40,6 +40,7 @@
+    ColumnParallelLinear,
@@ -504,8 +505,16 @@ def __init__(
-        self.fc = torch.nn.Linear(
-            config.hidden_size * self.num_fc_input_dim, config.hidden_size
+        self.fc = ColumnParallelLinear(
+            config.hidden_size * self.num_fc_input_dim,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +14/-4
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #390 - refactor(spec-decode): simplify Llama Eagle3 attention path for #217 (1/3)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/390
- 状态/时间: merged / 2026-06-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `a7d4137eae84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+155/-176，可读 patch 481 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +58/-151 (209 lines); hunks: -32,7 +32,6; -42,22 +41,18; symbols: LlamaAttention, __init__, forward, _attn，涉及 `LlamaAttention, __init__, forward`；`python/tokenspeed/runtime/models/llama.py` modified +80/-4 (84 lines); hunks: -52,7 +52,9; -119,6 +121,7 @@ def __init__(; symbols: LlamaMLP, __init__, forward, _attn，涉及 `LlamaMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +58/-151 (209 lines); hunks: -32,7 +32,6; -42,22 +41,18; symbols: LlamaAttention, __init__, forward, _attn
  - `python/tokenspeed/runtime/models/llama.py` modified +80/-4 (84 lines); hunks: -52,7 +52,9; -119,6 +121,7 @@ def __init__(; symbols: LlamaMLP, __init__, forward, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -32,7 +32,6 @@
-from tokenspeed.runtime.configs.utils import get_rope_theta
@@ -42,22 +41,18 @@
-    QKVParallelLinear,
-from tokenspeed.runtime.layers.paged_attention import PagedAttention
-from tokenspeed.runtime.layers.rotary_embedding import get_rope
-from tokenspeed.runtime.models.utils import create_fused_set_kv_buffer_arg
diff -- python/tokenspeed/runtime/models/llama.py
@@ -52,7 +52,9 @@
+from tokenspeed.runtime.models.utils import create_fused_set_kv_buffer_arg
+from tokenspeed.runtime.utils.pdl import pdl_enabled
@@ -119,6 +121,7 @@ def __init__(
+        qkv_input_size: int | None = None,
@@ -151,7 +154,7 @@ def __init__(
-            hidden_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +58/-151; `python/tokenspeed/runtime/models/llama.py` modified +80/-4
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #526 - fix(spec): drive EAGLE3 aux capture layers from the draft config

- 链接: https://github.com/lightseekorg/tokenspeed/pull/526
- 状态/时间: merged / 2026-06-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `391376729721`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+77/-25，可读 patch 220 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-0 (16 lines); hunks: -434,6 +434,16 @@ def __init__(; -463,6 +473,8 @@ def forward(; symbols: __init__, forward, load_weights，涉及 `__init__, forward, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-0 (16 lines); hunks: -434,6 +434,16 @@ def __init__(; -463,6 +473,8 @@ def forward(; symbols: __init__, forward, load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -434,6 +434,16 @@ def __init__(
+        # norm_before_fc: RMSNorm over the concatenated aux states before fc (replicated)
+        self.input_norm = (
+            RMSNorm(
+                config.hidden_size * self.num_fc_input_dim,
+                eps=config.rms_norm_eps,
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #593 - Fix ruff check

- 链接: https://github.com/lightseekorg/tokenspeed/pull/593
- 状态/时间: merged / 2026-07-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `d8e54692ee8e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 125 个文件，+1552/-1189，可读 patch 6833 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +10/-7 (17 lines); hunks: -52,7 +52,10; -131,13 +134,13 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +10/-7 (17 lines); hunks: -52,7 +52,10; -131,13 +134,13 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -52,7 +52,10 @@
-from tokenspeed.runtime.models.utils import create_fused_set_kv_buffer_arg
+from tokenspeed.runtime.models.utils import (
+    create_fused_set_kv_buffer_arg,
+    validate_attention_partition,
+)
@@ -131,13 +134,13 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +10/-7
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #596 - fix(spec): fix Kimi DP EAGLE3 mixed-step hang

- 链接: https://github.com/lightseekorg/tokenspeed/pull/596
- 状态/时间: merged / 2026-07-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `6a79bb65751a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+27/-30，可读 patch 160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +1/-0 (1 lines); hunks: -510,6 +510,7 @@ def forward(; symbols: forward, LlamaForCausalLMEagle3, __init__，涉及 `forward, LlamaForCausalLMEagle3, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +1/-0 (1 lines); hunks: -510,6 +510,7 @@ def forward(; symbols: forward, LlamaForCausalLMEagle3, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -510,6 +510,7 @@ def forward(
+    draft_first_step_reduce_for_catchup = True
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #751 - feat(m3): support Eagle3.1 draft checkpoints

- 链接: https://github.com/lightseekorg/tokenspeed/pull/751
- 状态/时间: merged / 2026-07-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `3ae89032be70`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+23/-0，可读 patch 44 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +23/-0 (23 lines); hunks: -446,6 +446,17 @@ def __init__(; -478,6 +489,15 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +23/-0 (23 lines); hunks: -446,6 +446,17 @@ def __init__(; -478,6 +489,15 @@ def forward(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -446,6 +446,17 @@ def __init__(
+        self.fc_norm = (
+            nn.ModuleList(
+                [
+                    RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
+                    for _ in range(self.num_fc_input_dim)
+                ]
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +23/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #837 - perf(m3): enable prefill CUDA graph + EAGLE3 draft-loop kernel cleanup

- 链接: https://github.com/lightseekorg/tokenspeed/pull/837
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `d7dc3ccc8ca3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+157/-50，可读 patch 413 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +93/-21 (114 lines); hunks: -40,15 +40,18; -230,6 +233,10 @@ def __init__(; symbols: __init__, resolve_attn, forward_low_latency, forward，涉及 `__init__, resolve_attn, forward_low_latency`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +93/-21 (114 lines); hunks: -40,15 +40,18; -230,6 +233,10 @@ def __init__(; symbols: __init__, resolve_attn, forward_low_latency, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -40,15 +40,18 @@
-from tokenspeed.runtime.layers.layernorm import RMSNorm
+from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, RMSNorm
-from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
+from tokenspeed.runtime.layers.vocab_parallel_embedding import (
+    ParallelLMHead,
+    VocabParallelEmbedding,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +93/-21
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #745 - refactor(runtime): make ForwardContext tensor-free (restore "Do not contain Tensor")'

- 链接: https://github.com/lightseekorg/tokenspeed/pull/745
- 状态/时间: merged / 2026-08-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `16e3f2e742c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+780/-227，可读 patch 2209 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +59/-16 (75 lines); hunks: -89,23 +89,35 @@ def _attn(; -123,23 +135,27 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual，涉及 `_attn, _apply_correction, _maybe_narrow_residual`；`python/tokenspeed/runtime/models/llama.py` modified +20/-1 (21 lines); hunks: -200,6 +200,9 @@ def forward(; -210,7 +213,20 @@ def forward(; symbols: forward, _attn，涉及 `forward, _attn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +59/-16 (75 lines); hunks: -89,23 +89,35 @@ def _attn(; -123,23 +135,27 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual
  - `python/tokenspeed/runtime/models/llama.py` modified +20/-1 (21 lines); hunks: -200,6 +200,9 @@ def forward(; -210,7 +213,20 @@ def forward(; symbols: forward, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -89,23 +89,35 @@ def _attn(
+        accept_lengths: torch.Tensor | None = None,
+        seq_lens: torch.Tensor | None = None,
+        gather_ids: torch.Tensor | None = None,
-        if ctx.accept_lengths is None:
-            return super()._attn(positions, q, k, v, ctx, out_cache_loc)
+        if accept_lengths is None:
diff -- python/tokenspeed/runtime/models/llama.py
@@ -200,6 +200,9 @@ def forward(
+        accept_lengths: torch.Tensor | None = None,
+        seq_lens: torch.Tensor | None = None,
+        gather_ids: torch.Tensor | None = None,
@@ -210,7 +213,20 @@ def forward(
-        attn_output = self._attn(positions, q, k, v, ctx, out_cache_loc)
+        if accept_lengths is None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +59/-16; `python/tokenspeed/runtime/models/llama.py` modified +20/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #890 - Revert "refactor(runtime): make ForwardContext tensor-free"

- 链接: https://github.com/lightseekorg/tokenspeed/pull/890
- 状态/时间: merged / 2026-08-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `55c2cc4f1b39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+227/-780，可读 patch 2209 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-59 (75 lines); hunks: -89,35 +89,23 @@ def _attn(; -135,27 +123,23 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual，涉及 `_attn, _apply_correction, _maybe_narrow_residual`；`python/tokenspeed/runtime/models/llama.py` modified +1/-20 (21 lines); hunks: -200,9 +200,6 @@ def forward(; -213,20 +210,7 @@ def forward(; symbols: forward, _attn，涉及 `forward, _attn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-59 (75 lines); hunks: -89,35 +89,23 @@ def _attn(; -135,27 +123,23 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual
  - `python/tokenspeed/runtime/models/llama.py` modified +1/-20 (21 lines); hunks: -200,9 +200,6 @@ def forward(; -213,20 +210,7 @@ def forward(; symbols: forward, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -89,35 +89,23 @@ def _attn(
-        accept_lengths: torch.Tensor | None = None,
-        seq_lens: torch.Tensor | None = None,
-        gather_ids: torch.Tensor | None = None,
-        if accept_lengths is None:
-            return super()._attn(
-                positions,
diff -- python/tokenspeed/runtime/models/llama.py
@@ -200,9 +200,6 @@ def forward(
-        accept_lengths: torch.Tensor | None = None,
-        seq_lens: torch.Tensor | None = None,
-        gather_ids: torch.Tensor | None = None,
@@ -213,20 +210,7 @@ def forward(
-        if accept_lengths is None:
-            attn_output = self._attn(positions, q, k, v, ctx, out_cache_loc)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +16/-59; `python/tokenspeed/runtime/models/llama.py` modified +1/-20
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1008 - chore(mla): declare the full_attention cache group at construction

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1008
- 状态/时间: merged / 2026-08-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `d73c42f8885b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+76/-28，可读 patch 189 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +11/-1 (12 lines); hunks: -38,6 +38,9; -192,6 +195,7 @@ def __init__(; symbols: __init__, forward, _build_fused_kv_arg，涉及 `__init__, forward, _build_fused_kv_arg`；`python/tokenspeed/runtime/models/llama_eagle3.py` modified +0/-8 (8 lines); hunks: -39,7 +39,6; -82,13 +81,6 @@ class LlamaAttention(BaseLlamaAttention):; symbols: LlamaAttention, __init__, _attn，涉及 `LlamaAttention, __init__, _attn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +11/-1 (12 lines); hunks: -38,6 +38,9; -192,6 +195,7 @@ def __init__(; symbols: __init__, forward, _build_fused_kv_arg
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +0/-8 (8 lines); hunks: -39,7 +39,6; -82,13 +81,6 @@ class LlamaAttention(BaseLlamaAttention):; symbols: LlamaAttention, __init__, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -38,6 +38,9 @@
+from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
+    FULL_ATTENTION,
+)
@@ -192,6 +195,7 @@ def __init__(
+            group_id=FULL_ATTENTION,
@@ -261,7 +265,13 @@ def _build_fused_kv_arg(
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -39,7 +39,6 @@
-from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
@@ -82,13 +81,6 @@ class LlamaAttention(BaseLlamaAttention):
-    def __init__(self, *args, **kwargs) -> None:
-        super().__init__(*args, **kwargs)
-        # Llama Eagle3 drafts use full-history attention. Once draft KV layers
-        # share a multi-group target pool, the backend needs this explicit
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +11/-1; `python/tokenspeed/runtime/models/llama_eagle3.py` modified +0/-8
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1238 - fix: wire runtime pdl flag to all kernels

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1238
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `ea070af47573`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+1180/-975，可读 patch 5713 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +0/-2 (2 lines); hunks: -60,7 +60,6; -292,7 +291,6 @@ def _fused_rope_kv_write(; symbols: LlamaMLP, _fused_rope_kv_write，涉及 `LlamaMLP, _fused_rope_kv_write`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +0/-2 (2 lines); hunks: -60,7 +60,6; -292,7 +291,6 @@ def _fused_rope_kv_write(; symbols: LlamaMLP, _fused_rope_kv_write
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -60,7 +60,6 @@
-from tokenspeed.runtime.utils.pdl import pdl_enabled
@@ -292,7 +291,6 @@ def _fused_rope_kv_write(
-            enable_pdl=pdl_enabled(),
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1299 - refactor(runtime): unify eager/graph decode and spec/non-spec sampling paths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1299
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `ed6f83dc695e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 232 个文件，+16019/-16671，可读 patch 40783 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +11/-38 (49 lines); hunks: -88,21 +88,20 @@ def _attn(; -114,32 +113,14 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual, forward_low_latency，涉及 `_attn, _apply_correction, _maybe_narrow_residual`；`python/tokenspeed/runtime/models/llama.py` modified +6/-14 (20 lines); hunks: -202,7 +202,6 @@ def forward(; -213,7 +212,7 @@ def forward(; symbols: forward, _attn，涉及 `forward, _attn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +11/-38 (49 lines); hunks: -88,21 +88,20 @@ def _attn(; -114,32 +113,14 @@ def _attn(; symbols: _attn, _apply_correction, _maybe_narrow_residual, forward_low_latency
  - `python/tokenspeed/runtime/models/llama.py` modified +6/-14 (20 lines); hunks: -202,7 +202,6 @@ def forward(; -213,7 +212,7 @@ def forward(; symbols: forward, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -88,21 +88,20 @@ def _attn(
-        out_cache_loc: torch.Tensor,
-        # Active draft first step (drafter set up gather_ids + accept_lengths).
+        # Active draft first step (the drafter attached the narrowing).
-        if ctx.accept_lengths is None:
-            return super()._attn(positions, q, k, v, ctx, out_cache_loc)
+        if ctx.draft_narrowing is None:
diff -- python/tokenspeed/runtime/models/llama.py
@@ -202,7 +202,6 @@ def forward(
-        out_cache_loc: torch.Tensor,
@@ -213,7 +212,7 @@ def forward(
-        attn_output = self._attn(positions, q, k, v, ctx, out_cache_loc)
+        attn_output = self._attn(positions, q, k, v, ctx)
@@ -224,7 +223,6 @@ def _attn(
-        out_cache_loc: torch.Tensor,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +11/-38; `python/tokenspeed/runtime/models/llama.py` modified +6/-14
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1415 - refactor(cache): bind attention layers to cache groups from the plan

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1415
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `test/runtime/models/test_llama_eagle3.py`；关联提交 `dd8237039ae5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+1153/-641，可读 patch 3317 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_llama_eagle3.py` modified +8/-17 (25 lines); hunks: -6,19 +6,13; -116,24 +110,21 @@ def test_eagle3_default_config_has_no_fc_norm(; symbols: test_eagle3_default_config_has_no_fc_norm, test_eagle3_attention_routes_to_full_attention_cache_group, test_eagle3_attention_declares_full_visibility_and_no_storage, test_eagle3_fc_norm_and_norm_output_variant，涉及 `test_eagle3_default_config_has_no_fc_norm, test_eagle3_attention_routes_to_full_attention_cache_group, test_eagle3_attention_declares_full_visibility_and_no_storage`；`python/tokenspeed/runtime/models/llama.py` modified +0/-4 (4 lines); hunks: -38,9 +38,6; -194,7 +191,6 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `test/runtime/models/test_llama_eagle3.py` modified +8/-17 (25 lines); hunks: -6,19 +6,13; -116,24 +110,21 @@ def test_eagle3_default_config_has_no_fc_norm(; symbols: test_eagle3_default_config_has_no_fc_norm, test_eagle3_attention_routes_to_full_attention_cache_group, test_eagle3_attention_declares_full_visibility_and_no_storage, test_eagle3_fc_norm_and_norm_output_variant
  - `python/tokenspeed/runtime/models/llama.py` modified +0/-4 (4 lines); hunks: -38,9 +38,6; -194,7 +191,6 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_llama_eagle3.py
@@ -6,19 +6,13 @@
-from types import SimpleNamespace
-from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
-from tokenspeed.runtime.layers.paged_attention import (
-    PagedAttention,
-    validate_cache_group_ids,
-)
diff -- python/tokenspeed/runtime/models/llama.py
@@ -38,9 +38,6 @@
-from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
-    FULL_ATTENTION,
-)
@@ -194,7 +191,6 @@ def __init__(
-            group_id=FULL_ATTENTION,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_llama_eagle3.py` modified +8/-17
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +0/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_llama_eagle3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1772 - refactor(attention): one prologue entry for QK norm, RoPE, KV quantize and the cache write

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1772
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `69302154c549`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 118 个文件，+7485/-5462，可读 patch 16767 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +4/-62 (66 lines); hunks: -53,7 +53,6; -191,6 +190,8 @@ def __init__(; symbols: __init__, forward, _attn, _build_fused_kv_arg，涉及 `__init__, forward, _attn`；`python/tokenspeed/runtime/models/llama_eagle3.py` modified +8/-33 (41 lines); hunks: -37,7 +37,6; -75,9 +74,10 @@ class LlamaAttention(BaseLlamaAttention):; symbols: LlamaAttention, _attn，涉及 `LlamaAttention, _attn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +4/-62 (66 lines); hunks: -53,7 +53,6; -191,6 +190,8 @@ def __init__(; symbols: __init__, forward, _attn, _build_fused_kv_arg
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +8/-33 (41 lines); hunks: -37,7 +37,6; -75,9 +74,10 @@ class LlamaAttention(BaseLlamaAttention):; symbols: LlamaAttention, _attn
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -53,7 +53,6 @@
-    create_fused_set_kv_buffer_arg,
@@ -191,6 +190,8 @@ def __init__(
+            rotary_emb=self.rotary_emb,
+            qk_norm=None,
@@ -220,67 +221,8 @@ def _attn(
-        """RoPE + attention (pre-o_proj), with optional fused KV pre-write.
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -37,7 +37,6 @@
-from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
@@ -75,9 +74,10 @@ class LlamaAttention(BaseLlamaAttention):
-    skips dead catch-up rows: on backends that support fused KV pre-write, q
-    is sliced to one live row per request and dispatched as DECODE; otherwise
-    the fallback runs the full N-row attn and post-slices the output.
+    skips dead catch-up rows: on backends that support a narrowed draft
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +4/-62; `python/tokenspeed/runtime/models/llama_eagle3.py` modified +8/-33
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2355 - feat(spec): give an EAGLE-3 draft layer the sliding window its config declares

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2355
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `test/runtime/models/test_llama_eagle3.py`；关联提交 `bc53cd32b896`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+97/-1，可读 patch 167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_llama_eagle3.py` modified +75/-1 (76 lines); hunks: -6,13 +6,25; -126,6 +138,68 @@ def test_eagle3_attention_declares_full_visibility_and_no_s...; symbols: test_eagle3_attention_declares_full_visibility_and_no_storage, test_sliding_window_draft_layer_rides_a_sliding_cache_group, test_eagle3_fc_norm_and_norm_output_variant，涉及 `test_eagle3_attention_declares_full_visibility_and_no_storage, test_sliding_window_draft_layer_rides_a_sliding_cache_group, test_eagle3_fc_norm_and_norm_output_variant`；`python/tokenspeed/runtime/models/llama_eagle3.py` modified +18/-0 (18 lines); hunks: -38,6 +38,7; -46,6 +47,7; symbols: _draft_window_left, LlamaAttention, resolve_attn, resolve_mlp，涉及 `_draft_window_left, LlamaAttention, resolve_attn`；`python/tokenspeed/runtime/models/llama.py` modified +4/-0 (4 lines); hunks: -123,6 +123,8 @@ def __init__(; -190,6 +192,7 @@ def __init__(; symbols: __init__, resolve_attn, resolve_mlp，涉及 `__init__, resolve_attn, resolve_mlp`。
- 代码 diff 细节:
  - `test/runtime/models/test_llama_eagle3.py` modified +75/-1 (76 lines); hunks: -6,13 +6,25; -126,6 +138,68 @@ def test_eagle3_attention_declares_full_visibility_and_no_s...; symbols: test_eagle3_attention_declares_full_visibility_and_no_storage, test_sliding_window_draft_layer_rides_a_sliding_cache_group, test_eagle3_fc_norm_and_norm_output_variant
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +18/-0 (18 lines); hunks: -38,6 +38,7; -46,6 +47,7; symbols: _draft_window_left, LlamaAttention, resolve_attn, resolve_mlp
  - `python/tokenspeed/runtime/models/llama.py` modified +4/-0 (4 lines); hunks: -123,6 +123,8 @@ def __init__(; -190,6 +192,7 @@ def __init__(; symbols: __init__, resolve_attn, resolve_mlp
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_llama_eagle3.py
@@ -6,13 +6,25 @@
+from dataclasses import replace
+from types import SimpleNamespace
+from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
+from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
+from tokenspeed.runtime.layers.attention.kv_cache.factory import (
+    create_cache_arena,
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -38,6 +38,7 @@
+from tokenspeed.runtime.layers.attention.configs.base import resolve_cache_layer_types
@@ -46,6 +47,7 @@
+from tokenspeed.runtime.layers.paged_attention import hf_sliding_window_to_window_left
@@ -68,6 +70,21 @@
+def _draft_window_left(config: LlamaConfig) -> int:
+    """``window_left`` of the draft layer from the labels its cache plan reads: -1 unless sliding."""
diff -- python/tokenspeed/runtime/models/llama.py
@@ -123,6 +123,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_llama_eagle3.py` modified +75/-1
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +18/-0; `python/tokenspeed/runtime/models/llama.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_llama_eagle3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2547 - feat(spec): add EAGLE-4 speculative decoding

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2547
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle4.py`, `test/runtime/models/test_llama_eagle4.py`；关联提交 `d64e1dd5748f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+14704/-335，可读 patch 16913 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0 (751 lines); hunks: -0,0 +1,751; symbols: _expect, validate_draft_config, draft_uses_rope, _module_name，涉及 `_expect, validate_draft_config, draft_uses_rope`；`test/runtime/models/test_llama_eagle4.py` added +630/-0 (630 lines); hunks: -0,0 +1,630; symbols: _build_model, _DraftModelConfig, _DraftRunner, __init__，涉及 `_build_model, _DraftModelConfig, _DraftRunner`；`python/tokenspeed/runtime/models/llama_eagle3.py` modified +19/-4 (23 lines); hunks: -161,8 +161,14 @@ def __init__(; -245,6 +251,13 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: __init__, forward, resolve_mlp, _fuse_input，涉及 `__init__, forward, resolve_mlp`；`python/tokenspeed/runtime/models/llama.py` modified +11/-10 (21 lines); hunks: -148,9 +148,6 @@ def __init__(; -179,13 +176,7 @@ def __init__(; symbols: __init__, resolve_rotary_emb, forward，涉及 `__init__, resolve_rotary_emb, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0 (751 lines); hunks: -0,0 +1,751; symbols: _expect, validate_draft_config, draft_uses_rope, _module_name
  - `test/runtime/models/test_llama_eagle4.py` added +630/-0 (630 lines); hunks: -0,0 +1,630; symbols: _build_model, _DraftModelConfig, _DraftRunner, __init__
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +19/-4 (23 lines); hunks: -161,8 +161,14 @@ def __init__(; -245,6 +251,13 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: __init__, forward, resolve_mlp, _fuse_input
  - `python/tokenspeed/runtime/models/llama.py` modified +11/-10 (21 lines); hunks: -148,9 +148,6 @@ def __init__(; -179,13 +176,7 @@ def __init__(; symbols: __init__, resolve_rotary_emb, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle4.py
@@ -0,0 +1,751 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_llama_eagle4.py
@@ -0,0 +1,630 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -161,8 +161,14 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0; `python/tokenspeed/runtime/models/llama_eagle3.py` modified +19/-4; `python/tokenspeed/runtime/models/llama.py` modified +11/-10
  - tests: `test/runtime/models/test_llama_eagle4.py` added +630/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_llama_eagle4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2840 - fix(spec): refuse EAGLE3/DFLASH on targets that return no aux taps

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2840
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `e815bc88f48b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+122/-8，可读 patch 364 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +1/-0 (1 lines); hunks: -261,6 +261,7 @@ class LlamaModel(BaseTransformerModel):; symbols: LlamaModel, LlamaForCausalLM，涉及 `LlamaModel, LlamaForCausalLM`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +1/-0 (1 lines); hunks: -261,6 +261,7 @@ class LlamaModel(BaseTransformerModel):; symbols: LlamaModel, LlamaForCausalLM
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -261,6 +261,7 @@ class LlamaModel(BaseTransformerModel):
+    supports_aux_capture = True
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2843 - cleanup(models): remove dead code from the model definitions

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2843
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `ca8c78cf6bad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+10/-567，可读 patch 1218 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +0/-19 (19 lines); hunks: -263,25 +263,6 @@ class LlamaForCausalLM(BaseCausalLM):; symbols: LlamaForCausalLM, get_stacked_params_mapping，涉及 `LlamaForCausalLM, get_stacked_params_mapping`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +0/-19 (19 lines); hunks: -263,25 +263,6 @@ class LlamaForCausalLM(BaseCausalLM):; symbols: LlamaForCausalLM, get_stacked_params_mapping
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -263,25 +263,6 @@ class LlamaForCausalLM(BaseCausalLM):
-    # BitsAndBytes target/stacked modules — kept in sync with the Qwen3 / MoE
-    # variants so a single quantization config works across the Llama family.
-    default_bitsandbytes_target_modules = [
-        ".gate_proj.",
-        ".down_proj.",
-        ".up_proj.",
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +0/-19
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2958 - refactor(models): share one gated MLP with per-model fused kernels

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2958
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `58ed1bcc0f6e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+430/-406，可读 patch 1242 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +10/-62 (72 lines); hunks: -37,12 +37,8; -58,58 +54,6; symbols: LlamaMLP, __init__, forward, LlamaAttention，涉及 `LlamaMLP, __init__, forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +10/-62 (72 lines); hunks: -37,12 +37,8; -58,58 +54,6; symbols: LlamaMLP, __init__, forward, LlamaAttention
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -37,12 +37,8 @@
-from tokenspeed.runtime.layers.activation import SiluAndMul
-from tokenspeed.runtime.layers.linear import (
-    MergedColumnParallelLinear,
-    QKVParallelLinear,
-    RowParallelLinear,
-)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +10/-62
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2986
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `17f57c78a666`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+197/-270，可读 patch 828 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp，涉及 `resolve_mlp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def resolve_mlp(self, prefix: str) -> nn.Module:; symbols: resolve_mlp
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -192,7 +192,7 @@ def resolve_mlp(self, prefix: str) -> nn.Module:
-            activation=gated_activation(self.config.hidden_act),
+            activation=gated_activation(self.config.hidden_act, swiglu_limit=None),
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3131 - refactor(models): load Llama, Qwen3 and Qwen3-MoE weights through BaseCausalLM

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3131
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `7f89a8500a6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+208/-168，可读 patch 497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama.py` modified +0/-48 (48 lines); hunks: -27,9 +27,6; -42,7 +39,6; symbols: get_stacked_params_mapping, load_weights，涉及 `get_stacked_params_mapping, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama.py` modified +0/-48 (48 lines); hunks: -27,9 +27,6; -42,7 +39,6; symbols: get_stacked_params_mapping, load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -27,9 +27,6 @@
-from collections.abc import Iterable
-from typing import Any
@@ -42,7 +39,6 @@
-from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
@@ -220,49 +216,5 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str, int | str]]:
-    def load_weights(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama.py` modified +0/-48
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3523 - fix(eagle4): accept the decode_monokernel key startup sets on draft configs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3523
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle4.py`, `test/runtime/models/test_llama_eagle4.py`；关联提交 `4115c15be93f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+10/-0，可读 patch 31 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_llama_eagle4.py` modified +7/-0 (7 lines); hunks: -341,6 +341,13 @@ def test_eagle4_accepts_the_released_draft_configs() -> None:; symbols: test_eagle4_accepts_the_released_draft_configs, test_eagle4_accepts_the_decode_monokernel_key_startup_sets_on_drafts，涉及 `test_eagle4_accepts_the_released_draft_configs, test_eagle4_accepts_the_decode_monokernel_key_startup_sets_on_drafts`；`python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0 (3 lines); hunks: -115,6 +115,8; -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:; symbols: validate_draft_config，涉及 `validate_draft_config`。
- 代码 diff 细节:
  - `test/runtime/models/test_llama_eagle4.py` modified +7/-0 (7 lines); hunks: -341,6 +341,13 @@ def test_eagle4_accepts_the_released_draft_configs() -> None:; symbols: test_eagle4_accepts_the_released_draft_configs, test_eagle4_accepts_the_decode_monokernel_key_startup_sets_on_drafts
  - `python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0 (3 lines); hunks: -115,6 +115,8; -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:; symbols: validate_draft_config
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_llama_eagle4.py
@@ -341,6 +341,13 @@ def test_eagle4_accepts_the_released_draft_configs() -> None:
+def test_eagle4_accepts_the_decode_monokernel_key_startup_sets_on_drafts() -> None:
+    # Startup declares decode_monokernel on every draft config; EAGLE-4 takes it only off.
+    validate_draft_config(_qwen38_draft_config(decode_monokernel=False))
+    with pytest.raises(ValueError, match="decode_monokernel"):
+        validate_draft_config(_qwen38_draft_config(decode_monokernel=True))
diff -- python/tokenspeed/runtime/models/llama_eagle4.py
@@ -115,6 +115,8 @@
+        # set on every draft config at startup (rank_setup); EAGLE-4 has no decode monokernel
+        "decode_monokernel",
@@ -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:
+    _expect(config, "decode_monokernel", (False,))
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_llama_eagle4.py` modified +7/-0
  - runtime: `python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_llama_eagle4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3667 - feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3667
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`；关联提交 `382da4455144`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 107 个文件，+5702/-568，可读 patch 9083 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +6/-2 (8 lines); hunks: -739,8 +739,12 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head，涉及 `set_embed_and_head`；`python/tokenspeed/runtime/models/llama.py` modified +3/-0 (3 lines); hunks: -207,6 +207,9 @@ class LlamaForCausalLM(BaseCausalLM):; symbols: LlamaForCausalLM, get_input_embeddings, get_stacked_params_mapping，涉及 `LlamaForCausalLM, get_input_embeddings, get_stacked_params_mapping`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/llama_eagle3.py` modified +6/-2 (8 lines); hunks: -739,8 +739,12 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head
  - `python/tokenspeed/runtime/models/llama.py` modified +3/-0 (3 lines); hunks: -207,6 +207,9 @@ class LlamaForCausalLM(BaseCausalLM):; symbols: LlamaForCausalLM, get_input_embeddings, get_stacked_params_mapping
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -739,8 +739,12 @@ def set_embed_and_head(self, embed, head):
-        torch.cuda.empty_cache()
-        torch.cuda.synchronize()
+        if embed.device.type == "npu":
+            torch.npu.empty_cache()
+            torch.npu.synchronize()
+        else:
diff -- python/tokenspeed/runtime/models/llama.py
@@ -207,6 +207,9 @@ class LlamaForCausalLM(BaseCausalLM):
+    def get_input_embeddings(self) -> nn.Module:
+        return self.model.embed_tokens
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/llama_eagle3.py` modified +6/-2; `python/tokenspeed/runtime/models/llama.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4012 - fix(eagle4): accept draft_moe_quantization in the EAGLE-4 draft config

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4012
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama_eagle4.py`, `test/runtime/models/test_llama_eagle4_draft_config.py`；关联提交 `b60d40e352aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+434/-550，可读 patch 1024 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_llama_eagle4_draft_config.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: _draft_config_from_startup, test_eagle4_accepts_the_draft_moe_quantization_key_startup_sets_on_drafts，涉及 `_draft_config_from_startup, test_eagle4_accepts_the_draft_moe_quantization_key_startup_sets_on_drafts`；`python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0 (3 lines); hunks: -114,6 +114,8; -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:; symbols: validate_draft_config，涉及 `validate_draft_config`。
- 代码 diff 细节:
  - `test/runtime/models/test_llama_eagle4_draft_config.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: _draft_config_from_startup, test_eagle4_accepts_the_draft_moe_quantization_key_startup_sets_on_drafts
  - `python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0 (3 lines); hunks: -114,6 +114,8; -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:; symbols: validate_draft_config
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_llama_eagle4_draft_config.py
@@ -0,0 +1,91 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/llama_eagle4.py
@@ -114,6 +114,8 @@
+        # set on every draft config at startup (rank_setup); EAGLE-4 has no MXFP4 draft experts
+        "draft_moe_quantization",
@@ -233,6 +235,7 @@ def validate_draft_config(config: LlamaConfig) -> None:
+    _expect(config, "draft_moe_quantization", ("none",))
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_llama_eagle4_draft_config.py` added +91/-0
  - runtime: `python/tokenspeed/runtime/models/llama_eagle4.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/models/test_llama_eagle4_draft_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4351 - feat(dflash,gdn): add adaptive verify with packed rejection sampling and GDN support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4351
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `a976b9fcfc51`
- 自动提取（不是人工审计）: GitHub files API，106 个文件，+10511/-222，可读补丁 12806 行。

- `python/tokenspeed/runtime/models/llama.py` modified +2/-0 (2 lines); hunks: -204,6 +204,8 @@ class LlamaModel(BaseTransformerModel):; symbols: LlamaModel, LlamaForCausalLM

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -204,6 +204,8 @@ class LlamaModel(BaseTransformerModel):
+    supports_packed_verify = True
```

### PR #4444 - refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4444
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`；关联提交 `344cf2183ae9`
- 自动提取（不是人工审计）: GitHub files API，16 个文件，+782/-116，可读补丁 1205 行。

- `python/tokenspeed/runtime/models/llama.py` modified +2/-2 (4 lines); hunks: -40,6 +40,7; -203,11 +204,10 @@ class LlamaModel(BaseTransformerModel):; symbols: LlamaModel, LlamaForCausalLM, get_input_embeddings

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -40,6 +40,7 @@
+    AuxCaptureCausalLMMixin,
@@ -203,11 +204,10 @@ class LlamaModel(BaseTransformerModel):
-class LlamaForCausalLM(BaseCausalLM):
+class LlamaForCausalLM(AuxCaptureCausalLMMixin, BaseCausalLM):
-    supports_aux_capture = True
```

### PR #5183 - refactor(runtime): reduce direct transformers dependencies

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5183
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle4.py`；关联提交 `de5ac8150209`
- 自动提取（不是人工审计）: GitHub files API，28 个文件，+344/-810，可读补丁 1626 行。

- `python/tokenspeed/runtime/models/llama.py` modified +5/-1 (6 lines); hunks: -27,9 +27,10; -50,6 +51,9; symbols: LlamaAttention
- `python/tokenspeed/runtime/models/llama_eagle3.py` modified +5/-1 (6 lines); hunks: -27,10 +27,10; -62,6 +62,10
- `python/tokenspeed/runtime/models/llama_eagle4.py` modified +5/-1 (6 lines); hunks: -31,6 +31,7; -40,7 +41,6

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -27,9 +27,10 @@
+from typing import TYPE_CHECKING
-from transformers import LlamaConfig
@@ -50,6 +51,9 @@
+if TYPE_CHECKING:
+    from transformers import LlamaConfig
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -27,10 +27,10 @@
+from typing import TYPE_CHECKING
-from transformers import LlamaConfig
@@ -62,6 +62,10 @@
+if TYPE_CHECKING:
+    from transformers import LlamaConfig
diff -- python/tokenspeed/runtime/models/llama_eagle4.py
@@ -31,6 +31,7 @@
+from typing import TYPE_CHECKING
@@ -40,7 +41,6 @@
```

### PR #5189 - refactor(config): localize model configs and typing protocols

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5189
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/llama.py`, `python/tokenspeed/runtime/models/llama_eagle3.py`, `python/tokenspeed/runtime/models/llama_eagle4.py`；关联提交 `f950bed6b2d0`
- 自动提取（不是人工审计）: GitHub files API，36 个文件，+765/-59，可读补丁 1152 行。

- `python/tokenspeed/runtime/models/llama.py` modified +1/-1 (2 lines); hunks: -52,7 +52,7; symbols: LlamaAttention
- `python/tokenspeed/runtime/models/llama_eagle3.py` modified +1/-1 (2 lines); hunks: -63,7 +63,7
- `python/tokenspeed/runtime/models/llama_eagle4.py` modified +1/-1 (2 lines); hunks: -65,7 +65,7

```diff
diff -- python/tokenspeed/runtime/models/llama.py
@@ -52,7 +52,7 @@
-    from transformers import LlamaConfig
+    from tokenspeed.runtime.configs.protocols import ConfigLike as LlamaConfig
diff -- python/tokenspeed/runtime/models/llama_eagle3.py
@@ -63,7 +63,7 @@
-    from transformers import LlamaConfig
+    from tokenspeed.runtime.configs.protocols import ConfigLike as LlamaConfig
diff -- python/tokenspeed/runtime/models/llama_eagle4.py
@@ -65,7 +65,7 @@
-    from transformers import LlamaConfig
+    from tokenspeed.runtime.configs.protocols import ConfigLike as LlamaConfig
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
