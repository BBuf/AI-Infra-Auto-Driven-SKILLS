# SGLang ERNIE 5.5 Flash 模型 PR 优化历史

## FP8 稀疏 MLA 的 wheel 接口

[ERNIE 5.5 Flash PR #49399](https://github.com/sgl-project/sglang/pull/49399) 于 2026-11-09 UTC 合并。已读完 `layers/attention/ernie55_backend.py` 的全部 24 行 diff，涉及 1 个文件，+4/−2。

CUDA 版 FlashMLA 移出原来的包后，ERNIE 在两个延迟导入点仍会访问已删除的模块。补丁让 decode 和调度元数据都经过 wheel 适配层，例如 `from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata`。当前 packed FP8 路径还会传入 attention sink，按内核要求补齐 head 数，最后裁回实际的输出 head。只跑 BF16 KV 无法覆盖这个导入错误。验证时应在目标 CUDA 架构上触发一次 packed FP8 前向和元数据构造；该 PR 未新增测试，也未报告 GPU 精度评测。[后端](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/layers/attention/ernie55_backend.py#L207-L276) · [FlashMLA 适配层](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/kernels/ops/attention/flash_mla_interface.py)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` | [#48546](https://github.com/sgl-project/sglang/pull/48546), [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` | [#48546](https://github.com/sgl-project/sglang/pull/48546), [#50671](https://github.com/sgl-project/sglang/pull/50671), [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` | [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` | [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` | [#52626](https://github.com/sgl-project/sglang/pull/52626), [#52754](https://github.com/sgl-project/sglang/pull/52754) |
| `python/sglang/srt/arg_groups/model_overrides/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/configs/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/entrypoints/openai/serving_ernie55.py` | [#51236](https://github.com/sgl-project/sglang/pull/51236) |
| `python/sglang/srt/function_call/ernie55_detector.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#54032](https://github.com/sgl-project/sglang/pull/54032), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` | [#56208](https://github.com/sgl-project/sglang/pull/56208) |
| `python/sglang/srt/layers/attention/ernie55_backend.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#48891](https://github.com/sgl-project/sglang/pull/48891), [#49399](https://github.com/sgl-project/sglang/pull/49399), [#51672](https://github.com/sgl-project/sglang/pull/51672), [#52590](https://github.com/sgl-project/sglang/pull/52590), [#61405](https://github.com/sgl-project/sglang/pull/61405) |
| `python/sglang/srt/mem_cache/ernie55_memory_pool.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547) |
| `python/sglang/srt/models/ernie55.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#48947](https://github.com/sgl-project/sglang/pull/48947), [#49093](https://github.com/sgl-project/sglang/pull/49093), [#51236](https://github.com/sgl-project/sglang/pull/51236), [#52590](https://github.com/sgl-project/sglang/pull/52590), [#55054](https://github.com/sgl-project/sglang/pull/55054), [#56208](https://github.com/sgl-project/sglang/pull/56208), [#57103](https://github.com/sgl-project/sglang/pull/57103) |
| `python/sglang/srt/models/ernie55_dspark.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#49093](https://github.com/sgl-project/sglang/pull/49093), [#51236](https://github.com/sgl-project/sglang/pull/51236), [#52593](https://github.com/sgl-project/sglang/pull/52593), [#56208](https://github.com/sgl-project/sglang/pull/56208), [#57103](https://github.com/sgl-project/sglang/pull/57103) |
| `python/sglang/srt/models/ernie55_nextn.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#49093](https://github.com/sgl-project/sglang/pull/49093) |
| `test/registered/e2e/models/test_ernie55_flash.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547) |
| `test/registered/unit/function_call/test_ernie55_detector.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` | [#52590](https://github.com/sgl-project/sglang/pull/52590) |
| `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` | [#48547](https://github.com/sgl-project/sglang/pull/48547), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 24
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 24
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-11-05 | [#48546](https://github.com/sgl-project/sglang/pull/48546) | merged | [Doc] cookbook: Add ERNIE-5.5-Flash deployment recipes | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-11-06 | [#48547](https://github.com/sgl-project/sglang/pull/48547) | merged | [Feat] model: Support ERNIE 5.5 Flash | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/function_call/ernie55_detector.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-11-07 | [#49093](https://github.com/sgl-project/sglang/pull/49093) | merged | [Fix] ernie55: Import layer helpers from their current modules | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_nextn.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-11-09 | [#49399](https://github.com/sgl-project/sglang/pull/49399) | merged | [Fix] ernie55: Import FlashMLA from the sgl-flash-mla wheel | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-11-11 | [#48891](https://github.com/sgl-project/sglang/pull/48891) | merged | [Perf] [SM100] attention: optimize sparse MLA prefill for small heads | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-11-12 | [#48947](https://github.com/sgl-project/sglang/pull/48947) | merged | [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated | `python/sglang/srt/models/ernie55.py` |
| 2026-11-16 | [#50671](https://github.com/sgl-project/sglang/pull/50671) | merged | [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py` |
| 2026-11-24 | [#52626](https://github.com/sgl-project/sglang/pull/52626) | merged | [Doc] cookbook: Update ERNIE 5.5 Flash for the Preview release | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` |
| 2026-11-24 | [#52754](https://github.com/sgl-project/sglang/pull/52754) | merged | [Doc] cookbook: Point the ERNIE 5.5 Flash recipes at the Preview ckpt | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` |
| 2026-11-30 | [#51236](https://github.com/sgl-project/sglang/pull/51236) | merged | [Feat] ernie55: Serve the Python chat template, FP4 MegaMoE and DSpark FP8 draft | `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-01 | [#54032](https://github.com/sgl-project/sglang/pull/54032) | merged | [Refactor] runtime: Deduplicate tool schema parsing and diffusion weight replies | `python/sglang/srt/function_call/ernie55_detector.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-12-03 | [#55054](https://github.com/sgl-project/sglang/pull/55054) | merged | [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope | `python/sglang/srt/models/ernie55.py` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` |
| 2026-12-10 | [#52593](https://github.com/sgl-project/sglang/pull/52593) | merged | [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark | `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-10 | [#52590](https://github.com/sgl-project/sglang/pull/52590) | merged | [Feat] ernie55: Add FlashIndexer head selection and a HALOps prefill indexer top-k | `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-12-10 | [#57103](https://github.com/sgl-project/sglang/pull/57103) | merged | [Perf] dsa: Build the FlashIndexer gate at construction so HALOps warms up once | `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py` |
| 2026-12-11 | [#56208](https://github.com/sgl-project/sglang/pull/56208) | merged | [Feat] ernie55: Add NVIDIA megakernel low-latency decode binding | `test/registered/unit/models/test_ernie55_low_latency_binding.py`, `python/sglang/srt/models/ernie55_dspark.py`, `python/sglang/srt/models/ernie55.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` |
| 2026-12-20 | [#51672](https://github.com/sgl-project/sglang/pull/51672) | merged | [Feat] Hy4: Add model and DFly speculative decoding support | `python/sglang/srt/layers/attention/ernie55_backend.py` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/function_call/ernie55_detector.py` |
| 2026-12-25 | [#61405](https://github.com/sgl-project/sglang/pull/61405) | merged | [Fix] attention: Accept layer_id in Ernie5_5MlaAttnBackend._forward_flashmla_sparse | `python/sglang/srt/layers/attention/ernie55_backend.py` |

## 逐 PR diff 审计卡

### PR #48546 - [Doc] cookbook: Add ERNIE-5.5-Flash deployment recipes

- 链接: https://github.com/sgl-project/sglang/pull/48546
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`；关联提交 `e3b64bf2a13a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+616/-10，可读 patch 682 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0 (333 lines); hunks: -0,0 +1,333；`docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0 (333 lines); hunks: -0,0 +1,333
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -0,0 +1,333 @@
+// ERNIE-5.5-Flash cookbook config, consumed by _deployment.jsx and _playground.jsx.
+// FP8 (UE8M0 block scales) and BF16 checkpoints. Each cell uses the fewest GPUs that
+// leave room for the KV cache, with SGLang's defaults otherwise. Every single-node FP8
+// cell is verified; the BF16 cells other than B300 follow from the same memory budget.
+export const config = {
+  modelName: "ERNIE-5.5-Flash",
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -0,0 +1,232 @@
+---
+title: ERNIE-5.5-Flash
+description: "Deploy ERNIE-5.5-Flash with SGLang — Baidu's 280B-total / 14B-active Mixture-of-Experts model with hybrid HCA + MLA-DSA attention, ECHO speculative decoding and up t
+tag: NEW
+---
+## Deployment
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` added +333/-0; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` added +232/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48547 - [Feat] model: Support ERNIE 5.5 Flash

- 链接: https://github.com/sgl-project/sglang/pull/48547
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/ernie55.py`, `python/sglang/srt/configs/ernie55.py`, `python/sglang/srt/function_call/ernie55_detector.py`, `python/sglang/srt/layers/attention/ernie55_backend.py`, `python/sglang/srt/mem_cache/ernie55_memory_pool.py` 等 11 个文件；关联提交 `ed61eca15fa0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 101 个文件，+6802/-243，可读 patch 8824 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55.py` added +1444/-0 (1444 lines); hunks: -0,0 +1,1444; symbols: check_supported_deployment, _heads_are_split, logits_rows, scatter_rows，涉及 `check_supported_deployment, _heads_are_split, logits_rows`；`python/sglang/srt/function_call/ernie55_detector.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: _lookup_json_pointer, resolve_local_refs, extract_types_from_schema, convert_param_value_with_types，涉及 `_lookup_json_pointer, resolve_local_refs, extract_types_from_schema`；`python/sglang/srt/models/ernie55_dspark.py` added +434/-0 (434 lines); hunks: -0,0 +1,434; symbols: Ernie5_5DSparkAttention, __init__, _compute_q, forward，涉及 `Ernie5_5DSparkAttention, __init__, _compute_q`；`python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: inherits, _MlaSubBackendView, __init__, __getattr__，涉及 `inherits, _MlaSubBackendView, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55.py` added +1444/-0 (1444 lines); hunks: -0,0 +1,1444; symbols: check_supported_deployment, _heads_are_split, logits_rows, scatter_rows
  - `python/sglang/srt/function_call/ernie55_detector.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: _lookup_json_pointer, resolve_local_refs, extract_types_from_schema, convert_param_value_with_types
  - `python/sglang/srt/models/ernie55_dspark.py` added +434/-0 (434 lines); hunks: -0,0 +1,434; symbols: Ernie5_5DSparkAttention, __init__, _compute_q, forward
  - `python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: inherits, _MlaSubBackendView, __init__, __getattr__
  - `python/sglang/srt/models/ernie55_nextn.py` added +257/-0 (257 lines); hunks: -0,0 +1,257; symbols: Ernie5_5ModelNextN, __init__, forward, Ernie5_5_MoeForCausalLMNextN
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -0,0 +1,1444 @@
+# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -0,0 +1,579 @@
+# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -0,0 +1,434 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55.py` added +1444/-0; `python/sglang/srt/function_call/ernie55_detector.py` added +579/-0; `python/sglang/srt/models/ernie55_dspark.py` added +434/-0; `python/sglang/srt/layers/attention/ernie55_backend.py` added +387/-0; `python/sglang/srt/models/ernie55_nextn.py` added +257/-0; `python/sglang/srt/configs/ernie55.py` added +216/-0
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` added +226/-0; `test/registered/e2e/models/test_ernie55_flash.py` added +45/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/e2e/models/test_ernie55_flash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49093 - [Fix] ernie55: Import layer helpers from their current modules

- 链接: https://github.com/sgl-project/sglang/pull/49093
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`, `python/sglang/srt/models/ernie55_nextn.py`；关联提交 `6d1ce5b89483`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+6/-9，可读 patch 57 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55.py` modified +3/-7 (10 lines); hunks: -77,6 +77,8; -108,13 +110,7; symbols: check_supported_deployment，涉及 `check_supported_deployment`；`python/sglang/srt/models/ernie55_nextn.py` modified +2/-1 (3 lines); hunks: -34,6 +34,7; -54,7 +55,7; symbols: Ernie5_5ModelNextN，涉及 `Ernie5_5ModelNextN`；`python/sglang/srt/models/ernie55_dspark.py` modified +1/-1 (2 lines); hunks: -41,6 +41,7; -66,7 +67,6; symbols: Ernie5_5DSparkAttention，涉及 `Ernie5_5DSparkAttention`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55.py` modified +3/-7 (10 lines); hunks: -77,6 +77,8; -108,13 +110,7; symbols: check_supported_deployment
  - `python/sglang/srt/models/ernie55_nextn.py` modified +2/-1 (3 lines); hunks: -34,6 +34,7; -54,7 +55,7; symbols: Ernie5_5ModelNextN
  - `python/sglang/srt/models/ernie55_dspark.py` modified +1/-1 (2 lines); hunks: -41,6 +41,7; -66,7 +67,6; symbols: Ernie5_5DSparkAttention
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -77,6 +77,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -108,13 +110,7 @@
-from sglang.srt.utils import (
-    BumpAllocator,
-    add_prefix,
diff -- python/sglang/srt/models/ernie55_nextn.py
@@ -34,6 +34,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -54,7 +55,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix
+from sglang.srt.utils import BumpAllocator
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -41,6 +41,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -66,7 +67,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55.py` modified +3/-7; `python/sglang/srt/models/ernie55_nextn.py` modified +2/-1; `python/sglang/srt/models/ernie55_dspark.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_nextn.py`, `python/sglang/srt/models/ernie55_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49399 - [Fix] ernie55: Import FlashMLA from the sgl-flash-mla wheel

- 链接: https://github.com/sgl-project/sglang/pull/49399
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/ernie55_backend.py`；关联提交 `78e6e9fc4dd5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-2，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2 (6 lines); hunks: -215,7 +215,9 @@ def _forward_flashmla_sparse(; -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):; symbols: _forward_flashmla_sparse, _sched_meta，涉及 `_forward_flashmla_sparse, _sched_meta`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2 (6 lines); hunks: -215,7 +215,9 @@ def _forward_flashmla_sparse(; -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):; symbols: _forward_flashmla_sparse, _sched_meta
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -215,7 +215,9 @@ def _forward_flashmla_sparse(
-        from sgl_kernel.flash_mla import flash_mla_with_kvcache
+        from sglang.kernels.ops.attention.flash_mla_interface import (
+            flash_mla_with_kvcache,
+        )
@@ -252,7 +254,7 @@ def _sched_meta(self, num_rows: int, width: int):
-        from sgl_kernel.flash_mla import get_mla_metadata
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/ernie55_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48891 - [Perf] [SM100] attention: optimize sparse MLA prefill for small heads

- 链接: https://github.com/sgl-project/sglang/pull/48891
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/ernie55_backend.py`；关联提交 `163c2424aaae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+199/-15，可读 patch 282 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -168,6 +168,7 @@ def _forward_flashmla_sparse(; -212,6 +213,7 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse，涉及 `_forward_flashmla_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -168,6 +168,7 @@ def _forward_flashmla_sparse(; -212,6 +213,7 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -168,6 +168,7 @@ def _forward_flashmla_sparse(
+        allow_small_heads: bool = False,
@@ -212,6 +213,7 @@ def _forward_flashmla_sparse(
+                allow_small_heads=allow_small_heads,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/ernie55_backend.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48947 - [Perf] layernorm_sp: Add --layernorm-sp-min-tokens to run small extend passes replicated

- 链接: https://github.com/sgl-project/sglang/pull/48947
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/ernie55.py`；关联提交 `a8ff99485354`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+176/-22，可读 patch 354 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55.py` modified +1/-1 (2 lines); hunks: -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[tor...; symbols: logits_rows，涉及 `logits_rows`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55.py` modified +1/-1 (2 lines); hunks: -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[tor...; symbols: logits_rows
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -151,7 +151,7 @@ def logits_rows(forward_batch: ForwardBatch) -> Optional[torch.Tensor]:
-        or runs_sp(forward_batch.forward_mode)
+        or runs_sp(forward_batch.forward_mode, forward_batch.input_ids.shape[0])
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/ernie55.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- 链接: https://github.com/sgl-project/sglang/pull/50671
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`；关联提交 `b947a615f62b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 170 个文件，+2180/-4980，可读 patch 7906 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4 (8 lines); hunks: -118,10 +118,10 @@ export const config = {；`python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results，涉及 `_start_sidecar_server, _add_metrics_routes, metrics_handler`；`python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest，涉及 `BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields`；`python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate，涉及 `get_all_child_pids, _resolve_routed_dp_rank, generate`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4 (8 lines); hunks: -118,10 +118,10 @@ export const config = {
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
  - `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate
  - `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -260,7 +261,7 @@ def extract_custom_labels(self, raw_request):; symbols: extract_custom_labels, extract_routing_key, extract_routed_dp_rank_from_header
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -118,10 +118,10 @@ export const config = {
-`python3 -m sglang_router.launch_router \\
-  --pd-disaggregation \\
-  --prefill http://<prefill-host>:{{PREFILL_PORT}} \\
-  --decode http://<decode-host>:{{DECODE_PORT}} \\
+`sgl-router \\
+  --model-id {{MODEL_NAME}} \\
diff -- python/sglang/srt/entrypoints/grpc_server.py
@@ -1,271 +0,0 @@
-"""
-Thin gRPC server wrapper — delegates to smg-grpc-servicer package.
-A lightweight HTTP sidecar is started alongside the gRPC server to expose:
-- /metrics (Prometheus, when --enable-metrics is set)
-- /start_profile, /stop_profile (profiling control)
-The sidecar is started on --smg-http-sidecar-port (default: --port + 1)
diff -- python/sglang/srt/entrypoints/openai/protocol.py
@@ -369,20 +369,6 @@ class BatchResponse(BaseModel):
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +4/-4
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1; `python/sglang/srt/entrypoints/EngineBase.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52626 - [Doc] cookbook: Update ERNIE 5.5 Flash for the Preview release

- 链接: https://github.com/sgl-project/sglang/pull/52626
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`；关联提交 `c7bd81c9a57b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+135/-21，可读 patch 274 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0 (88 lines); hunks: -11,6 +11,7 @@ export const config = {; -27,6 +28,9 @@ export const config = {；`docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16 (48 lines); hunks: -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using...; -69,10 +82,12 @@ import { Playground } from "/src/snippets/_playground.jsx";；`python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0 (88 lines); hunks: -11,6 +11,7 @@ export const config = {; -27,6 +28,9 @@ export const config = {
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16 (48 lines); hunks: -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using...; -69,10 +82,12 @@ import { Playground } from "/src/snippets/_playground.jsx";
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0 (10 lines); hunks: -0,0 +1,10
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -11,6 +11,7 @@ export const config = {
+      { id: "fp4",  label: "FP4"  },
@@ -27,6 +28,9 @@ export const config = {
+    // FP4 is the Preview chat checkpoint (MXFP4 routed experts, SM100 only);
+    // FP8 / BF16 point at the Base checkpoints served through completions.
+    fp4:  "baidu/ERNIE-5.5-Flash-Preview",
@@ -227,6 +231,90 @@ export const config = {
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -42,23 +42,36 @@ For how to launch the image, see [Install → Method 3: Using Docker](../../../d
-- **Low-Latency**: ECHO speculative decoding (2 draft steps). Fastest replies for a single user or light load.
+- **Low-Latency**: a speculative draft for the fastest replies under a single user or light load — ECHO (2 draft steps) on FP8 / BF16, the bundled DSpark draft on the FP4 w4a8 rec
-| GPU | FP8 (~280 GB weights) | BF16 (~560 GB weights) |
-| --- | --- | --- |
-| B300 / GB300 (288 GB) | 2 GPUs | 4 GPUs |
-| B200 (192 GB) | 4 GPUs | 8 GPUs |
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json
@@ -0,0 +1,10 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +88/-0; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +32/-16
  - runtime: `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` added +10/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52754 - [Doc] cookbook: Point the ERNIE 5.5 Flash recipes at the Preview ckpt

- 链接: https://github.com/sgl-project/sglang/pull/52754
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`, `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`；关联提交 `4b40f8cdf159`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+112/-82，可读 patch 454 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49 (128 lines); hunks: -1,22 +1,22; -28,11 +28,10 @@ export const config = {；`python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10；`python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0 (12 lines); hunks: -0,0 +1,12；`docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -29,7 +29,7 @@ Then run the **Python** output of the command panel below in t...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49 (128 lines); hunks: -1,22 +1,22; -28,11 +28,10 @@ export const config = {
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0 (12 lines); hunks: -0,0 +1,12
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5 (10 lines); hunks: -1,6 +1,6; -29,7 +29,7 @@ Then run the **Python** output of the command panel below in t...
  - `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` added +8/-0 (8 lines); hunks: -0,0 +1,8
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx
@@ -1,22 +1,22 @@
-// FP8 (UE8M0 block scales) and BF16 checkpoints. Each cell uses the fewest GPUs that
-// leave room for the KV cache, with SGLang's defaults otherwise. Every single-node FP8
-// cell is verified; the BF16 cells other than B300 follow from the same memory budget.
+// The ERNIE-5.5-Flash-Preview chat checkpoints: FP4 (MXFP4 routed experts), FP8 (UE8M0
+// block scales) and BF16. Each cell uses the fewest GPUs that leave room for the KV cache,
+// with SGLang's defaults otherwise.
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json
@@ -1,10 +1,10 @@
-  {"hw":"b300","mode":"low-latency","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b300&quant=fp4&strateg
-  {"hw":"b300","mode":"high-throughput","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b300&quant=fp4&str
-  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b200&quant=fp4&strateg
-  {"hw":"b200","mode":"high-throughput","verified":"unverified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=b200&quant=fp4&str
-  {"hw":"gb300","mode":"low-latency","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=gb300&quant=fp4&strat
-  {"hw":"gb300","mode":"high-throughput","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash#hw=gb300&quant=fp4&s
diff -- python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json
@@ -0,0 +1,12 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +79/-49; `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +5/-5
  - runtime: `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json` modified +8/-8; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json` added +12/-0; `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json` added +8/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-FP8.json`, `python/sglang/cli/_commands/baidu--ERNIE-5.5-Flash-Preview-BF16.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64 (64 lines); hunks: -24,49 +24,8; -185,18 +144,6 @@ def test_streaming_matches_non_streaming(self):; symbols: TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses, test_value_is_parsed_per_schema_type，涉及 `TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses`；`test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23 (23 lines); hunks: -23,7 +23,6; -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):; symbols: test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer, test_a_host_page_is_one_main_page_of_the_device_buffer，涉及 `test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64 (64 lines); hunks: -24,49 +24,8; -185,18 +144,6 @@ def test_streaming_matches_non_streaming(self):; symbols: TestErnie5_5ToolCallParser, test_types_come_from_the_tool_schema, test_call_without_block_end_still_parses, test_value_is_parsed_per_schema_type
  - `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23 (23 lines); hunks: -23,7 +23,6; -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):; symbols: test_a_pool_with_no_mla_layer_matches_the_base, TestErnie5_5MlaHostRegions, test_one_region_per_kind_keyed_by_owning_layer, test_a_host_page_is_one_main_page_of_the_device_buffer
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_ernie55_detector.py
@@ -24,49 +24,8 @@
-_TOOLS = [
-    Tool(
-        type="function",
-        function=Function(
-            name="get_weather",
-            description="weather",
diff -- test/registered/unit/mem_cache/test_ernie55_memory_pool.py
@@ -23,7 +23,6 @@
-from sglang.srt.mem_cache.hicache_storage import PoolName
@@ -90,16 +89,6 @@ def test_a_pool_with_no_mla_layer_matches_the_base(self):
-    def test_one_region_per_kind_keyed_by_owning_layer(self):
-        regions = _pool(num_layers=4, owned=(1, 3)).extra_host_regions()
-        self.assertEqual(
-            [r.pool_name for r in regions],
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` modified +0/-64; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +0/-23
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51236 - [Feat] ernie55: Serve the Python chat template, FP4 MegaMoE and DSpark FP8 draft

- 链接: https://github.com/sgl-project/sglang/pull/51236
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/ernie55.py`, `python/sglang/srt/configs/ernie55.py`, `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`；关联提交 `0d4d571d6578`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+622/-49，可读 patch 1014 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__, _supported_template_kwargs，涉及 `_accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__`；`python/sglang/srt/models/ernie55.py` modified +60/-3 (63 lines); hunks: -40,7 +40,10; -559,6 +562,12 @@ def __init__(; symbols: __init__, _route, mega_moe_buffer, _run_experts，涉及 `__init__, _route, mega_moe_buffer`；`python/sglang/srt/models/ernie55_dspark.py` modified +31/-14 (45 lines); hunks: -30,7 +30,6; -85,14 +84,8 @@ def __init__(; symbols: __init__, compute_base_logits, _multimax，涉及 `__init__, compute_base_logits, _multimax`；`python/sglang/srt/configs/ernie55.py` modified +15/-0 (15 lines); hunks: -76,6 +76,21; symbols: check_mega_moe_situ_betas, to_dspark_draft_config，涉及 `check_mega_moe_situ_betas, to_dspark_draft_config`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: _accepted_render_kwargs, Ernie55ChatEncodingAdapter, __init__, _supported_template_kwargs
  - `python/sglang/srt/models/ernie55.py` modified +60/-3 (63 lines); hunks: -40,7 +40,10; -559,6 +562,12 @@ def __init__(; symbols: __init__, _route, mega_moe_buffer, _run_experts
  - `python/sglang/srt/models/ernie55_dspark.py` modified +31/-14 (45 lines); hunks: -30,7 +30,6; -85,14 +84,8 @@ def __init__(; symbols: __init__, compute_base_logits, _multimax
  - `python/sglang/srt/configs/ernie55.py` modified +15/-0 (15 lines); hunks: -76,6 +76,21; symbols: check_mega_moe_situ_betas, to_dspark_draft_config
  - `python/sglang/srt/arg_groups/model_overrides/ernie55.py` modified +27/-9 (36 lines); hunks: -19,24 +19,25; -68,15 +69,15 @@ def _validate_features(cfg: Any) -> None:; symbols: _validate_features, _ernie55_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_ernie55.py
@@ -0,0 +1,202 @@
+"""ERNIE 5.5 Flash chat encoding adapter.
+The checkpoint renders its chat template in Python (``ErnieChatTokenizer``),
+not Jinja, so prompts are built by the tokenizer's own
+``apply_chat_template`` rather than the default Jinja path. Reasoning and
+tool-call output use the standard ``ernie55`` text parsers, so this adapter
+owns prompt encoding only (``output`` is ``None``).
diff -- python/sglang/srt/models/ernie55.py
@@ -40,7 +40,10 @@
-from sglang.srt.configs.ernie55 import Ernie5_5_MoeConfig
+from sglang.srt.configs.ernie55 import (
+    Ernie5_5_MoeConfig,
+    check_mega_moe_situ_betas,
+)
@@ -559,6 +562,12 @@ def __init__(
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -30,7 +30,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/entrypoints/openai/serving_ernie55.py` added +202/-0; `python/sglang/srt/models/ernie55.py` modified +60/-3; `python/sglang/srt/models/ernie55_dspark.py` modified +31/-14; `python/sglang/srt/configs/ernie55.py` modified +15/-0; `python/sglang/srt/arg_groups/model_overrides/ernie55.py` modified +27/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/openai/serving_ernie55.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54032 - [Refactor] runtime: Deduplicate tool schema parsing and diffusion weight replies

- 链接: https://github.com/sgl-project/sglang/pull/54032
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/ernie55_detector.py`；关联提交 `4d1fe240e90e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+94/-244，可读 patch 509 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48 (52 lines); hunks: -36,7 +36,10; -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple =...; symbols: resolve_local_refs, extract_types_from_schema, convert_param_value_with_types，涉及 `resolve_local_refs, extract_types_from_schema, convert_param_value_with_types`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48 (52 lines); hunks: -36,7 +36,10; -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple =...; symbols: resolve_local_refs, extract_types_from_schema, convert_param_value_with_types
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -36,7 +36,10 @@
-from sglang.srt.function_call.utils import get_schema_properties
+from sglang.srt.function_call.utils import (
+    extract_types_from_schema,
+    get_schema_properties,
+)
@@ -80,53 +83,6 @@ def resolve_local_refs(schema: Any, root: Any, seen: tuple = ()) -> Any:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/ernie55_detector.py` modified +4/-48
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/ernie55_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55054 - [Refactor] moe: Retire the draft MoE swap contexts and read per-model values in a model scope

- 链接: https://github.com/sgl-project/sglang/pull/55054
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/ernie55.py`；关联提交 `652b1cd65a49`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 84 个文件，+1286/-622，可读 patch 4001 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55.py` modified +7/-6 (13 lines); hunks: -498,6 +498,7 @@ def __init__(; -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) ->...; symbols: __init__, _run_experts, forward，涉及 `__init__, _run_experts, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55.py` modified +7/-6 (13 lines); hunks: -498,6 +498,7 @@ def __init__(; -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) ->...; symbols: __init__, _run_experts, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -498,6 +498,7 @@ def __init__(
+        self.moe_a2a_backend = get_moe_a2a_backend()
@@ -630,7 +631,7 @@ def _run_experts(self, latent: torch.Tensor, topk_output) -> torch.Tensor:
-            if get_moe_a2a_backend().is_none():
+            if self.moe_a2a_backend.is_none():
@@ -656,7 +657,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-            and get_moe_a2a_backend().is_deepep()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55.py` modified +7/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/ernie55.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7; symbols: TestErnie5_5ToolCallParser，涉及 `TestErnie5_5ToolCallParser`；`test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1 (2 lines); hunks: -22,7 +22,7; symbols: TestErnie5_5ToolCallParser
  - `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_ernie55_detector.py
@@ -22,7 +22,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
diff -- test/registered/unit/mem_cache/test_ernie55_memory_pool.py
@@ -27,7 +27,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_ernie55_detector.py` modified +1/-1; `test/registered/unit/mem_cache/test_ernie55_memory_pool.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_ernie55_detector.py`, `test/registered/unit/mem_cache/test_ernie55_memory_pool.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52593 - [Feat] models: Support Ling-3.2 VLM with native MTP and DSpark

- 链接: https://github.com/sgl-project/sglang/pull/52593
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/ernie55_dspark.py`；关联提交 `3051a62e879b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 70 个文件，+5174/-276，可读 patch 7360 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix,...; symbols: _build_self_attn, Ernie5_5_MoeForCausalLMDSpark，涉及 `_build_self_attn, Ernie5_5_MoeForCausalLMDSpark`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0 (4 lines); hunks: -32,6 +32,7; -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix,...; symbols: _build_self_attn, Ernie5_5_MoeForCausalLMDSpark
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -32,6 +32,7 @@
+from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
@@ -177,6 +178,9 @@ def _build_self_attn(config, layer_id, quant_config, prefix, alt_streams):
+    draft_parallel_spec = DraftParallelSpec(
+        tp_execution=DraftTPExecution.TARGET_LAYOUT, dp_deepep=True
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55_dspark.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/ernie55_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52590 - [Feat] ernie55: Add FlashIndexer head selection and a HALOps prefill indexer top-k

- 链接: https://github.com/sgl-project/sglang/pull/52590
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/ernie55_backend.py`, `python/sglang/srt/models/ernie55.py`, `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`；关联提交 `a67e24ca8ef2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+995/-76，可读 patch 1481 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: _AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata, TestErnieIndexerKeyRange，涉及 `_AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata`；`python/sglang/srt/models/ernie55.py` modified +19/-1 (20 lines); hunks: -96,6 +96,7; -112,7 +113,7; symbols: __init__, forward，涉及 `__init__, forward`；`python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0 (5 lines); hunks: -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch...; symbols: get_indexer_metadata，涉及 `get_indexer_metadata`。
- 代码 diff 细节:
  - `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0 (68 lines); hunks: -0,0 +1,68; symbols: _AttnMetadata, _IndexerMetadata, _dsa_indexer_metadata, TestErnieIndexerKeyRange
  - `python/sglang/srt/models/ernie55.py` modified +19/-1 (20 lines); hunks: -96,6 +96,7; -112,7 +113,7; symbols: __init__, forward
  - `python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0 (5 lines); hunks: -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch...; symbols: get_indexer_metadata
- 关键代码摘录:

```diff
diff -- test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py
@@ -0,0 +1,68 @@
+import dataclasses
+import unittest
+from types import SimpleNamespace
+from typing import Optional, Tuple
+from unittest import mock
+import torch
diff -- python/sglang/srt/models/ernie55.py
@@ -96,6 +96,7 @@
+from sglang.srt.model_loader.loader import DefaultModelLoader
@@ -112,7 +113,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_exec, get_model, get_parallel
@@ -929,6 +930,11 @@ def __init__(
+        # FlashIndexer gates only the target's MLA indexers; the MTP draft keeps all heads.
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -136,6 +136,11 @@ def get_indexer_metadata(self, layer_id: int, forward_batch: ForwardBatch):
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py` added +68/-0
  - runtime: `python/sglang/srt/models/ernie55.py` modified +19/-1; `python/sglang/srt/layers/attention/ernie55_backend.py` modified +5/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layers/attention/test_ernie55_indexer_k_range.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57103 - [Perf] dsa: Build the FlashIndexer gate at construction so HALOps warms up once

- 链接: https://github.com/sgl-project/sglang/pull/57103
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`；关联提交 `29781401fcfb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+62/-41，可读 patch 232 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/ernie55.py` modified +27/-9 (36 lines); hunks: -362,6 +362,7 @@ def __init__(; -382,6 +383,7 @@ def __init__(; symbols: __init__, _build_self_attn，涉及 `__init__, _build_self_attn`；`python/sglang/srt/models/ernie55_dspark.py` modified +4/-1 (5 lines); hunks: -171,7 +171,10 @@ def __init__(; symbols: __init__, _build_self_attn，涉及 `__init__, _build_self_attn`。
- 代码 diff 细节:
  - `python/sglang/srt/models/ernie55.py` modified +27/-9 (36 lines); hunks: -362,6 +362,7 @@ def __init__(; -382,6 +383,7 @@ def __init__(; symbols: __init__, _build_self_attn
  - `python/sglang/srt/models/ernie55_dspark.py` modified +4/-1 (5 lines); hunks: -171,7 +171,10 @@ def __init__(; symbols: __init__, _build_self_attn
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/ernie55.py
@@ -362,6 +362,7 @@ def __init__(
+        enable_flashindexer: bool = False,
@@ -382,6 +383,7 @@ def __init__(
+            enable_flashindexer=enable_flashindexer,
@@ -704,12 +706,18 @@ def __init__(
+        enable_flashindexer: bool = False,
-            config, layer_id, quant_config, add_prefix("self_attn", prefix), alt_streams
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -171,7 +171,10 @@ def __init__(
-    def _build_self_attn(config, layer_id, quant_config, prefix, alt_streams):
+    def _build_self_attn(
+        config, layer_id, quant_config, prefix, alt_streams, *, enable_flashindexer
+    ):
+        # The draft has no DSA indexer, so there is no FlashIndexer gate to build.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/ernie55.py` modified +27/-9; `python/sglang/srt/models/ernie55_dspark.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56208 - [Feat] ernie55: Add NVIDIA megakernel low-latency decode binding

- 链接: https://github.com/sgl-project/sglang/pull/56208
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py`, `python/sglang/srt/models/ernie55.py`, `python/sglang/srt/models/ernie55_dspark.py`, `test/registered/unit/models/test_ernie55_low_latency_binding.py`；关联提交 `24102da57920`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+341/-33，可读 patch 565 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega, test_attention_conversion_runs_after_quantization，涉及 `TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega`；`python/sglang/srt/models/ernie55_dspark.py` modified +39/-8 (47 lines); hunks: -36,6 +36,11; -53,6 +58,7; symbols: _compute_q, forward, Ernie5_5DSparkStage，涉及 `_compute_q, forward, Ernie5_5DSparkStage`；`python/sglang/srt/models/ernie55.py` modified +42/-4 (46 lines); hunks: -46,6 +46,14; -504,6 +512,8 @@ def __init__(; symbols: __init__, _route, forward，涉及 `__init__, _route, forward`；`python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled, bind_low_latency_moe，涉及 `register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0 (128 lines); hunks: -0,0 +1,128; symbols: TestErnie55LowLatencyBinding, test_disabled_path_needs_no_mega, without_mega, test_attention_conversion_runs_after_quantization
  - `python/sglang/srt/models/ernie55_dspark.py` modified +39/-8 (47 lines); hunks: -36,6 +36,11; -53,6 +58,7; symbols: _compute_q, forward, Ernie5_5DSparkStage
  - `python/sglang/srt/models/ernie55.py` modified +42/-4 (46 lines); hunks: -46,6 +46,14; -504,6 +512,8 @@ def __init__(; symbols: __init__, _route, forward
  - `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: register_linear_hooks, has_low_latency_gemm_plan, low_latency_moe_enabled, bind_low_latency_moe
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_ernie55_low_latency_binding.py
@@ -0,0 +1,128 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
+import builtins
+import unittest
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
diff -- python/sglang/srt/models/ernie55_dspark.py
@@ -36,6 +36,11 @@
+from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
+from sglang.srt.kernel_plugins.nvidia.ernie55_low_latency_binding import (
+    bind_low_latency_mhc,
+    has_low_latency_gemm_plan,
+)
@@ -53,6 +58,7 @@
diff -- python/sglang/srt/models/ernie55.py
@@ -46,6 +46,14 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_ernie55_low_latency_binding.py` added +128/-0
  - runtime: `python/sglang/srt/models/ernie55_dspark.py` modified +39/-8; `python/sglang/srt/models/ernie55.py` modified +42/-4; `python/sglang/srt/kernel_plugins/nvidia/ernie55_low_latency_binding.py` added +84/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_ernie55_low_latency_binding.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: ERNIE-5.5-Flash

```diff
diff -- docs/cookbook/autoregressive/Baidu/ERNIE-5.5-Flash.mdx
@@ -3,8 +3,11 @@ title: ERNIE-5.5-Flash
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

- `docs/src/snippets/configs/baidu/ernie-5.5-flash.jsx` modified +0/-0 (0 lines)

### PR #51672 - [Feat] Hy4: Add model and DFly speculative decoding support

- 链接: https://github.com/sgl-project/sglang/pull/51672
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/ernie55_backend.py`；关联提交 `6328505dbad4`
- 自动提取（不是人工审计）: GitHub files API，93 个文件，+8621/-954，可读补丁 12256 行。

- `python/sglang/srt/layers/attention/ernie55_backend.py` modified +11/-2 (13 lines); hunks: -26,13 +26,14 @@ class inherits unchanged. The MLA layers run a DSA sub-backe...; -164,23 +165,31 @@ def init_forward_metadata_out_graph(; symbols: inherits, init_forward_metadata_out_graph, _use_triton_sink_decode, _forward_flashmla_sparse

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -26,13 +26,14 @@ class inherits unchanged. The MLA layers run a DSA sub-backend over
-from typing import TYPE_CHECKING, Optional
+from typing import TYPE_CHECKING, Optional, Tuple
+from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
@@ -164,23 +165,31 @@ def init_forward_metadata_out_graph(
+    def _use_triton_sink_decode(self, q_nope, kv_cache, page_table_1, attn_sink):
+        # The indexer excludes the trailing window until _forward_flashmla_sparse.
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/ernie55_detector.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/function_call/ernie55_detector.py` modified +2/-33 (35 lines); hunks: -30,7 +30,7; -165,7 +165,7 @@ def _json_string_body(text: str) -> str:; symbols: _json_string_body, Ernie5_5Detector, __init__, _extract

```diff
diff -- python/sglang/srt/function_call/ernie55_detector.py
@@ -30,7 +30,7 @@
-from sglang.srt.function_call.base_format_detector import BaseFormatDetector
+from sglang.srt.function_call.base_format_detector import InvokeFormatDetector
@@ -165,7 +165,7 @@ def _json_string_body(text: str) -> str:
-class Ernie5_5Detector(BaseFormatDetector):
+class Ernie5_5Detector(InvokeFormatDetector):
@@ -180,12 +180,6 @@ def __init__(self):
```

### PR #61405 - [Fix] attention: Accept layer_id in Ernie5_5MlaAttnBackend._forward_flashmla_sparse

- 链接: https://github.com/sgl-project/sglang/pull/61405
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/attention/ernie55_backend.py`；关联提交 `819d13934944`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+2/-0，可读补丁 16 行。

- `python/sglang/srt/layers/attention/ernie55_backend.py` modified +2/-0 (2 lines); hunks: -180,13 +180,15 @@ def _forward_flashmla_sparse(; symbols: _forward_flashmla_sparse

```diff
diff -- python/sglang/srt/layers/attention/ernie55_backend.py
@@ -180,13 +180,15 @@ def _forward_flashmla_sparse(
+        layer_id: Optional[int] = None,
+        self._fused_mla_q_stash = None
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
