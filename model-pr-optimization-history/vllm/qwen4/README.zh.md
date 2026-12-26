# vLLM Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | [#71737](https://github.com/vllm-project/vllm/pull/71737), [#71741](https://github.com/vllm-project/vllm/pull/71741), [#71760](https://github.com/vllm-project/vllm/pull/71760), [#72007](https://github.com/vllm-project/vllm/pull/72007), [#72211](https://github.com/vllm-project/vllm/pull/72211), [#72610](https://github.com/vllm-project/vllm/pull/72610), [#73077](https://github.com/vllm-project/vllm/pull/73077), [#73519](https://github.com/vllm-project/vllm/pull/73519), [#73784](https://github.com/vllm-project/vllm/pull/73784), [#74366](https://github.com/vllm-project/vllm/pull/74366), [#74463](https://github.com/vllm-project/vllm/pull/74463), [#74707](https://github.com/vllm-project/vllm/pull/74707), ... (13 total) |
| `tests/renderers/test_qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/parser/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/renderers/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 14
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 14
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#71737](https://github.com/vllm-project/vllm/pull/71737) | merged | [Recipe] Add Qwen4-35B-A3B | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71741](https://github.com/vllm-project/vllm/pull/71741) | merged | [Recipe] Enable Qwen4-35B-A3B FP8 on M890 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71760](https://github.com/vllm-project/vllm/pull/71760) | merged | [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10) | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71659](https://github.com/vllm-project/vllm/pull/71659) | merged | [Model] Add Qwen4 MoE | `tests/renderers/test_qwen4.py`, `vllm/renderers/qwen4.py`, `vllm/parser/qwen4.py` |
| 2026-12-05 | [#72007](https://github.com/vllm-project/vllm/pull/72007) | merged | [Recipe] Qwen4-35B-A3B: verify B200 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-06 | [#72211](https://github.com/vllm-project/vllm/pull/72211) | merged | [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-08 | [#72610](https://github.com/vllm-project/vllm/pull/72610) | merged | [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#73519](https://github.com/vllm-project/vllm/pull/73519) | merged | [Recipe] Add Qwen4 SlimQuant W8A8 support on Hygon BW1100 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#73784](https://github.com/vllm-project/vllm/pull/73784) | merged | [Recipe] Qwen4-35B-A3B: note the NVFP4 draft lm_head for RTX PRO 6000 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#74366](https://github.com/vllm-project/vllm/pull/74366) | merged | [Model] Add RedHat NVFP4 Qwen4 recipe | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-15 | [#74707](https://github.com/vllm-project/vllm/pull/74707) | merged | [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache | `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-17 | [#74463](https://github.com/vllm-project/vllm/pull/74463) | merged | [Recipe][ROCm] Qwen4-35B-A3B: capture prefill CUDA graphs up to 8192 tokens on MI355X | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-17 | [#73077](https://github.com/vllm-project/vllm/pull/73077) | merged | [Recipe][ROCm] Qwen4-35B-A3B: prefill CUDA graphs and probabilistic MTP drafts for agentic traffic on MI355X | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-24 | [#77136](https://github.com/vllm-project/vllm/pull/77136) | merged | [Recipe] Qwen4-35B-A3B: add official FP8 on Hygon BW1100 144 GB | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |

## 逐 PR diff 审计卡

### PR #71737 - [Recipe] Add Qwen4-35B-A3B

- 状态/时间: merged / 2026-12-04T02:14:28Z

首版多模态 MoE 配方区分 BF16、FP8、不同硬件镜像以及服务策略。复现时使用对应检查点与生成的命令，并先核对设备状态，确认前缀缓存及推测解码在所选设备上是否有验证记录。

`model_id: "Qwen/Qwen4-35B-A3B"` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/67664d0bfc43b25ecfbd446447b65b00a7998f42/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 258 行，1 个文件，+252/−0](https://github.com/vllm-project/vllm/pull/71737/files)

### PR #71741 - [Recipe] Enable Qwen4-35B-A3B FP8 on M890

- 状态/时间: merged / 2026-12-04T03:05:00Z

FP8 配方把 M890 纳入可选范围并给出 SAIL 专用 Qwen4 镜像，硬件说明记录的是 M890 TP1。验证时一起检查镜像、精度和平台，该记录不能外推到 810E FP8。

`supported_hardware: [h100, h200, b200, gb200, b300, gb300, rtx_pro_6000, mi350x, mi355x, m890]` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/4e6372f45e16c09a908ebdd089106597b6fa3b5b/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 40 行，1 个文件，+12/−3](https://github.com/vllm-project/vllm/pull/71741/files)

### PR #71760 - [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10)

- 状态/时间: merged / 2026-12-04T16:10:52Z

新增单机 GB10 配方。原版 Qwen4 镜像在这里显式选择 FP8 K/V，并为主机与 GPU 共享内存留出余量。应核查提示长度、分配和实际 cache 类型；后续 nightly 配方变更了这一选择。

`dgx_spark_gb10: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/2d97547718d5fd98d2cde463ae3ae59f71824333/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 73 行，1 个文件，+25/−2](https://github.com/vllm-project/vllm/pull/71760/files)

### PR #71659 - [Model] Add Qwen4 MoE

- 状态/时间: merged / 2026-12-04T17:23:16Z

公开 Qwen4 MoE 支持涉及配置、混合 GDN/QSA、MTP 及前端渲染解析。Python 解析器要求工具调用控制 token 先打开调用，普通正文中的函数头保持文本。渲染与解析测试覆盖这一边界；复现时应分别核对配置、注意力参考值及两种前端。

`del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]` · [改动源码: `vllm/parser/qwen4.py`](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/parser/qwen4.py) · [完整补丁 9,917 行，95 个文件，+5437/−836](https://github.com/vllm-project/vllm/pull/71659/files)

### PR #72007 - [Recipe] Qwen4-35B-A3B: verify B200

- 状态/时间: merged / 2026-12-05T11:01:21Z

发布配方新增 B200 的上游已验证记录。该修改落在设备状态表；本地若要给出实测结论，需要固定配方版本在 B200 上启动并检查模型输出。

`b200: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/68a112a427a1fce0dfd9448b6ace7e43ba76e5d2/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 12 行，1 个文件，+1/−0](https://github.com/vllm-project/vllm/pull/72007/files)

### PR #72211 - [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000

- 状态/时间: merged / 2026-12-06T13:16:57Z

Qwen4 配方把 RTX PRO 6000 从支持更新为上游已验证。应按该显卡配方和对应检查点复现，再判断其他卡型或精度是否适用；本次差异仅更新 YAML 验证记录。

`rtx_pro_6000: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/0193fcf33869ab5d92455edf2eabe75e96cd6d77/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 13 行，1 个文件，+1/−1](https://github.com/vllm-project/vllm/pull/72211/files)

### PR #72610 - [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark

- 状态/时间: merged / 2026-12-08T02:30:58Z

发布时 vLLM 0.36.0 尚未推出。配方改用 nightly wheel，并把 GB10 的 NVFP4 K/V 命令指向 nightly 容器；较早的专用镜像缺少 SM121 的 NVFP4 QSA，仍需 FP8。验证时同时记录镜像、SM 与实际 KV 类型。

`nightly_required: true` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/c8fb7d12fc9b764cd1df72858e9a6063e9390bca/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 131 行，1 个文件，+48/−10](https://github.com/vllm-project/vllm/pull/72610/files)

### PR #73519 - [Recipe] Add Qwen4 SlimQuant W8A8 support on Hygon BW1100

- 链接: https://github.com/vllm-project/vllm/pull/73519
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `562f87f1a516`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+76/-7，可读补丁 155 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +76/-7 (83 lines); hunks: -5,7 +5,7 @@ meta:; -16,6 +16,7 @@ meta:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-08
+  date_updated: 2026-12-10
@@ -16,6 +16,7 @@ meta:
+    bw1100: w8a8
@@ -28,6 +29,7 @@ meta:
+    bw1100: verified
```

### PR #73784 - [Recipe] Qwen4-35B-A3B: note the NVFP4 draft lm_head for RTX PRO 6000

- 链接: https://github.com/vllm-project/vllm/pull/73784
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `6a7917ef076c`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+5/-1，可读补丁 20 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +5/-1 (6 lines); hunks: -5,7 +5,7 @@ meta:; -343,6 +343,10 @@ guide: |

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-10
+  date_updated: 2026-12-14
@@ -343,6 +343,10 @@ guide: |
+  - **RTX PRO 6000:** add `"draft_lm_head_quantization":"nvfp4"` to
+    `--speculative-config` to speed up decode: MTP drafts with an NVFP4
+    `lm_head` while the target still verifies with its BF16 head, so the
```

### PR #74366 - [Model] Add RedHat NVFP4 Qwen4 recipe

- 链接: https://github.com/vllm-project/vllm/pull/74366
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `082951b78955`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+25/-0，可读补丁 45 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +25/-0 (25 lines); hunks: -160,6 +160,27 @@ variants:; -343,6 +364,9 @@ guide: |

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -160,6 +160,27 @@ variants:
+  nvfp4:
+    model_id: "RedHatAI/Qwen4-35B-A3B-NVFP4"
+    precision: nvfp4
+    vram_minimum_gb: 30
+    supported_hardware: [b200, gb200, b300, gb300, rtx_pro_6000, dgx_spark_gb10]
+    description: >-
```

### PR #74707 - [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache

- 链接: https://github.com/vllm-project/vllm/pull/74707
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `243ad344ad2d`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+281/-64，可读补丁 610 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +13/-0 (13 lines); hunks: -97,8 +97,21 @@ features:
- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` modified +116/-53 (169 lines); hunks: -1,8 +1,8; -48,7 +48,19 @@ def _e2m1_to_fp16(packed):; symbols: _e2m1_to_fp16, _load_qat_rows, _e2m1_nibble_to_fp16
- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +29/-7 (36 lines); hunks: -455,14 +455,12 @@ def __init__(; -518,7 +516,7 @@ def forward(; symbols: __init__, kv_view, do_kv_cache_update, forward
- `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +17/-1 (18 lines); hunks: -92,7 +92,10 @@ def block_table_for(prefix: str) -> torch.Tensor:; -106,6 +109,19 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -97,8 +97,21 @@ features:
+  hisparse:
+    label: "HiSparse"
+    description: "Keep the sparse-attention KV cache in host memory, with a host pool sized to serve the full 1,048,576-token context on each GPU."
+    args:
+      - "--max-model-len"
+      - "1048576"
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
@@ -1,8 +1,8 @@
-"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x. The cache
-layout is from `qsa_nvfp4._store_qat_row`: packed E2M1, then one E4M3 scale
-per 16 values."""
+"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x and for
+HiSparse. The cache layout is from `qsa_nvfp4._store_qat_row`: packed E2M1,
+then one E4M3 scale per 16 values."""
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -455,14 +455,12 @@ def __init__(
```

### PR #74463 - [Recipe][ROCm] Qwen4-35B-A3B: capture prefill CUDA graphs up to 8192 tokens on MI355X

- 链接: https://github.com/vllm-project/vllm/pull/74463
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `905e7a6cbab0`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+9/-2，可读补丁 32 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +9/-2 (11 lines); hunks: -5,7 +5,7 @@ meta:; -288,6 +288,10 @@ hardware_overrides:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-14
+  date_updated: 2026-12-15
@@ -288,6 +288,10 @@ hardware_overrides:
+  mi355x:
+    extra_args:
+      - "--compilation-config"
```

### PR #73077 - [Recipe][ROCm] Qwen4-35B-A3B: prefill CUDA graphs and probabilistic MTP drafts for agentic traffic on MI355X

- 链接: https://github.com/vllm-project/vllm/pull/73077
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `0e10d76774d6`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+29/-1，可读补丁 44 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +29/-1 (30 lines); hunks: -5,7 +5,7 @@ meta:; -262,6 +262,34 @@ strategy_overrides:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-14
+  date_updated: 2026-12-15
@@ -262,6 +262,34 @@ strategy_overrides:
+presets:
+  mi355x_agentic:
+    label: "Agentic: prefill graphs + probabilistic MTP drafts"
```

### PR #77136 - [Recipe] Qwen4-35B-A3B: add official FP8 on Hygon BW1100 144 GB

- 链接: https://github.com/vllm-project/vllm/pull/77136
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/Qwen/Qwen4-35B-A3B.yaml`；关联提交 `1264f0035539`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+58/-4，可读补丁 118 行。

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +58/-4 (62 lines); hunks: -5,7 +5,7 @@ meta:; -17,6 +17,9 @@ meta:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-15
+  date_updated: 2026-12-23
@@ -17,6 +17,9 @@ meta:
+    bw1100_144gb: fp8_hcu
+  supported_variants:
+    bw1100_144gb: [fp8_hcu]
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
