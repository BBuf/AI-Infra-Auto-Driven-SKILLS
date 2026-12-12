# SGLang Hunyuan V4 (Hy4) 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` | [#36804](https://github.com/sgl-project/sglang/pull/36804), [#36808](https://github.com/sgl-project/sglang/pull/36808), [#36823](https://github.com/sgl-project/sglang/pull/36823), [#51160](https://github.com/sgl-project/sglang/pull/51160) |
| `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` | [#51160](https://github.com/sgl-project/sglang/pull/51160), [#51691](https://github.com/sgl-project/sglang/pull/51691), [#51700](https://github.com/sgl-project/sglang/pull/51700) |
| `docs/cookbook/autoregressive/Tencent/Hy4.mdx` | [#51691](https://github.com/sgl-project/sglang/pull/51691), [#51700](https://github.com/sgl-project/sglang/pull/51700) |
| `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` | [#51691](https://github.com/sgl-project/sglang/pull/51691), [#51700](https://github.com/sgl-project/sglang/pull/51700) |
| `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx` | [#51160](https://github.com/sgl-project/sglang/pull/51160) |
| `docs/src/snippets/configs/tencent/hy4-flash.jsx` | [#51160](https://github.com/sgl-project/sglang/pull/51160), [#52950](https://github.com/sgl-project/sglang/pull/52950) |
| `docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx` | [#36804](https://github.com/sgl-project/sglang/pull/36804) |
| `docs/src/snippets/configs/tencent/hy4-preview.jsx` | [#36804](https://github.com/sgl-project/sglang/pull/36804), [#36808](https://github.com/sgl-project/sglang/pull/36808) |
| `docs/src/snippets/configs/tencent/hy4.jsx` | [#51691](https://github.com/sgl-project/sglang/pull/51691), [#51700](https://github.com/sgl-project/sglang/pull/51700) |
| `python/sglang/cli/_commands/tencent--Hy4-FP8.json` | [#51691](https://github.com/sgl-project/sglang/pull/51691), [#51700](https://github.com/sgl-project/sglang/pull/51700) |
| `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json` | [#52950](https://github.com/sgl-project/sglang/pull/52950) |
| `python/sglang/cli/_commands/tencent--Hy4-flash.json` | [#52950](https://github.com/sgl-project/sglang/pull/52950) |
| `python/sglang/cli/_commands/tencent--Hy4-preview-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/tencent--Hy4-preview.json` | 未匹配到收录的 PR |
| `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` | [#51646](https://github.com/sgl-project/sglang/pull/51646), [#52400](https://github.com/sgl-project/sglang/pull/52400), [#52692](https://github.com/sgl-project/sglang/pull/52692), [#52747](https://github.com/sgl-project/sglang/pull/52747) |
| `python/sglang/kernels/ops/embeddings/hy4_flash_engram.py` | [#51646](https://github.com/sgl-project/sglang/pull/51646) |
| `python/sglang/kernels/ops/layernorm/hy4_ihc.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805), [#51646](https://github.com/sgl-project/sglang/pull/51646), [#53156](https://github.com/sgl-project/sglang/pull/53156), [#53685](https://github.com/sgl-project/sglang/pull/53685) |
| `python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py` | [#53685](https://github.com/sgl-project/sglang/pull/53685) |
| `python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py` | [#53156](https://github.com/sgl-project/sglang/pull/53156) |
| `python/sglang/srt/configs/hy_v4.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805) |
| `python/sglang/srt/configs/hy_v4_flash.py` | 未匹配到收录的 PR |
| `python/sglang/srt/configs/hy_v4_vl_processing.py` | 未匹配到收录的 PR |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json` | [#53699](https://github.com/sgl-project/sglang/pull/53699) |
| `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json` | [#53699](https://github.com/sgl-project/sglang/pull/53699) |
| `python/sglang/srt/models/hunyuan_v4.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805), [#42477](https://github.com/sgl-project/sglang/pull/42477) |
| `python/sglang/srt/models/hunyuan_v4_flash.py` | [#51969](https://github.com/sgl-project/sglang/pull/51969), [#52400](https://github.com/sgl-project/sglang/pull/52400), [#52692](https://github.com/sgl-project/sglang/pull/52692), [#53156](https://github.com/sgl-project/sglang/pull/53156), [#53685](https://github.com/sgl-project/sglang/pull/53685) |
| `python/sglang/srt/models/hunyuan_v4_flash_dfly.py` | 未匹配到收录的 PR |
| `python/sglang/srt/models/hunyuan_v4_nextn.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805), [#42477](https://github.com/sgl-project/sglang/pull/42477) |
| `python/sglang/srt/models/hunyuan_v4_vl.py` | 未匹配到收录的 PR |
| `python/sglang/srt/multimodal/processors/hy_v4_vl.py` | 未匹配到收录的 PR |
| `test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py` | [#53685](https://github.com/sgl-project/sglang/pull/53685) |
| `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py` | [#52400](https://github.com/sgl-project/sglang/pull/52400) |
| `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py` | [#52692](https://github.com/sgl-project/sglang/pull/52692) |
| `test/registered/kernels/ops/attention/test_hy4_hpc_gated_mla.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805) |
| `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805), [#51646](https://github.com/sgl-project/sglang/pull/51646) |
| `test/registered/kernels/ops/layernorm/test_hy4_hpc_ihc.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805) |
| `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py` | [#53685](https://github.com/sgl-project/sglang/pull/53685) |
| `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py` | [#53156](https://github.com/sgl-project/sglang/pull/53156) |
| `test/registered/unit/models/test_hunyuan_v4.py` | [#36805](https://github.com/sgl-project/sglang/pull/36805) |

## PR 覆盖总览

- Git 时间线核对至 [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2)（2026-12-12）
- git 追溯 PR 数: 17
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 17
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-08-28 | [#36804](https://github.com/sgl-project/sglang/pull/36804) | merged | [Cookbook] Add the Hy4-Preview model page (Tencent) | `docs/src/snippets/configs/tencent/hy4-preview.jsx`, `docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` |
| 2026-08-28 | [#36808](https://github.com/sgl-project/sglang/pull/36808) | merged | [Cookbook] Hy4-Preview follow-ups: runtime-accurate recipes + released-model info | `docs/src/snippets/configs/tencent/hy4-preview.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` |
| 2026-08-28 | [#36823](https://github.com/sgl-project/sglang/pull/36823) | merged | [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview" | `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` |
| 2026-09-05 | [#36805](https://github.com/sgl-project/sglang/pull/36805) | merged | Support Hy4-preview | `python/sglang/srt/models/hunyuan_v4.py`, `python/sglang/srt/models/hunyuan_v4_nextn.py`, `python/sglang/srt/configs/hy_v4.py` |
| 2026-10-04 | [#42477](https://github.com/sgl-project/sglang/pull/42477) | merged | [Refactor] Build the Hunyuan V4 decoder from stage boundaries | `python/sglang/srt/models/hunyuan_v4.py`, `python/sglang/srt/models/hunyuan_v4_nextn.py` |
| 2026-11-18 | [#51160](https://github.com/sgl-project/sglang/pull/51160) | merged | [Doc] cookbook: Add Hy4-flash cookbook | `docs/src/snippets/configs/tencent/hy4-flash.jsx`, `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` |
| 2026-11-20 | [#51691](https://github.com/sgl-project/sglang/pull/51691) | merged | [Doc] cookbook: Add Hy4 | `docs/src/snippets/configs/tencent/hy4.jsx`, `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4.mdx` |
| 2026-11-20 | [#51700](https://github.com/sgl-project/sglang/pull/51700) | merged | [Doc] cookbook: Align Hy4 installation with the Docker guide | `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy4.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4.mdx` |
| 2026-11-20 | [#51646](https://github.com/sgl-project/sglang/pull/51646) | merged | [Feat] kernels: Hy4-Flash IndexPool, Engram and fused iHC post-pre kernels | `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc.py`, `python/sglang/kernels/ops/embeddings/hy4_flash_engram.py` |
| 2026-11-20 | [#51969](https://github.com/sgl-project/sglang/pull/51969) | merged | [Fix] hunyuan_v4_flash: Read TP size and rank through get_parallel() and list its fusion gate | `python/sglang/srt/models/hunyuan_v4_flash.py` |
| 2026-11-25 | [#52747](https://github.com/sgl-project/sglang/pull/52747) | merged | [Fix] hunyuan_v4_flash: Stop IndexPool kernels from compiling per batch shape | `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` |
| 2026-11-29 | [#52400](https://github.com/sgl-project/sglang/pull/52400) | merged | [Perf] hunyuan_v4_flash: Length-aware decode top-k for the IndexPool | `python/sglang/srt/models/hunyuan_v4_flash.py`, `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py` |
| 2026-11-30 | [#53156](https://github.com/sgl-project/sglang/pull/53156) | merged | [Perf] hunyuan_v4_flash: Single-pass iHC post + pre + RMSNorm on SM90 | `python/sglang/srt/models/hunyuan_v4_flash.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py`, `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py` |
| 2026-11-30 | [#52692](https://github.com/sgl-project/sglang/pull/52692) | merged | [Perf] hunyuan_v4_flash: Fuse the IndexPool target-verify cache update into one kernel | `python/sglang/srt/models/hunyuan_v4_flash.py`, `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py` |
| 2026-12-06 | [#52950](https://github.com/sgl-project/sglang/pull/52950) | merged | [Doc] cookbook: Enable the Hunyuan reasoning and tool-call parsers for Hy4-flash | `docs/src/snippets/configs/tencent/hy4-flash.jsx`, `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json`, `python/sglang/cli/_commands/tencent--Hy4-flash.json` |
| 2026-12-07 | [#53699](https://github.com/sgl-project/sglang/pull/53699) | merged | [Perf] fused_moe: Add H200 Triton 3.8.0 configs for Hy4-Flash FP8 at TP4 | `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json` |
| 2026-12-09 | [#53685](https://github.com/sgl-project/sglang/pull/53685) | merged | [Perf] [NVIDIA] hunyuan_v4_flash: Run small-batch iHC post + pre + RMSNorm in a cluster CUDA kernel on SM90 | `python/sglang/srt/models/hunyuan_v4_flash.py`, `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py` |

## 逐 PR diff 审计卡

### PR #36804 - [Cookbook] Add the Hy4-Preview model page (Tencent)

- 链接: https://github.com/sgl-project/sglang/pull/36804
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`, `docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy4-preview.jsx`；关联提交 `1948b61ad4d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+888/-2，可读 patch 914 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4-preview.jsx` added +574/-0 (574 lines); hunks: -0,0 +1,574；`docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33；`docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` added +279/-0 (279 lines); hunks: -0,0 +1,279。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4-preview.jsx` added +574/-0 (574 lines); hunks: -0,0 +1,574
  - `docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33
  - `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` added +279/-0 (279 lines); hunks: -0,0 +1,279
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4-preview.jsx
@@ -0,0 +1,574 @@
+// Hy4-Preview cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+//
+// Sizing (drives the TP/nodes choices below):
+// ~760B total / ~40B active MoE. BF16 weights ≈ 1.5TB → TP16 on H200/B200
+// (2x8 multi-node) or TP8 on B300 (single 8-GPU node) / GB300 (2x4 multi-node
diff -- docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx
@@ -0,0 +1,33 @@
+// Hy4-Preview benchmark data — one entry per config cell `match` tuple.
+//
+// All entries are bare-match stubs (the card shows "pending"). When a cell's
+// numbers land, fill the entry with the measured data and set
+// `sglang_version` to the exact commit/tag they were measured on (a
+// reproducible anchor — never a moving ref like "main").
diff -- docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx
@@ -0,0 +1,279 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4-preview.jsx` added +574/-0; `docs/src/snippets/configs/tencent/hy4-preview-benchmarks.jsx` added +33/-0; `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` added +279/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Tencent/Hy3.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`, `docs/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36808 - [Cookbook] Hy4-Preview follow-ups: runtime-accurate recipes + released-model info

- 链接: https://github.com/sgl-project/sglang/pull/36808
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`, `docs/src/snippets/configs/tencent/hy4-preview.jsx`；关联提交 `2960d696228e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+42/-59，可读 patch 285 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4-preview.jsx` modified +24/-43 (67 lines); hunks: -2,7 +2,7; -12,10 +12,11；`docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +18/-16 (34 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4-preview.jsx` modified +24/-43 (67 lines); hunks: -2,7 +2,7; -12,10 +12,11
  - `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +18/-16 (34 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4-preview.jsx
@@ -2,7 +2,7 @@
-// ~760B total / ~40B active MoE. BF16 weights ≈ 1.5TB → TP16 on H200/B200
+// 770B total / 49B active MoE. BF16 weights ≈ 1.5TB → TP16 on H200/B200
@@ -12,10 +12,11 @@
-// Every cell carries `verificationStatus: "in-progress"`. When a recipe's
-// end-to-end verification lands, REPLACE that line with `verified: true` —
-// `verificationStatus` takes precedence over `verified` in the engine, so
diff -- docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx
@@ -1,6 +1,6 @@
-description: "Deploy Tencent Hy4-Preview with SGLang — launch recipes for the 760B-parameter Mixture-of-Experts model with MLA, DeepSeek Sparse Attention (DSA), and MTP speculativ
+description: "Deploy Tencent Hy4-Preview with SGLang — launch recipes for the 770B-parameter Mixture-of-Experts model with MLA, DeepSeek Sparse Attention (DSA), and MTP speculativ
@@ -10,7 +10,7 @@ tag: NEW
-For all methods and hardware platforms, see the [official SGLang installation guide](/docs/get-started/install). The two paths below match the **Python / Docker** toggle in the co
+For all methods and hardware platforms, see the [official SGLang installation guide](/docs/get-started/install). The Docker path below matches the **Docker** framing in the comman
@@ -50,7 +50,7 @@ import { benchmarks } from "/src/snippets/configs/tencent/hy4-preview-benchmarks
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4-preview.jsx` modified +24/-43; `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +18/-16
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`, `docs/src/snippets/configs/tencent/hy4-preview.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36823 - [Docs] Rename Tencent cookbook page titles to "Hy4 preview" / "Hy3 preview"

- 链接: https://github.com/sgl-project/sglang/pull/36823
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`；关联提交 `989e51ba9c4c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+12/-12，可读 patch 87 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +9/-9 (18 lines); hunks: -1,6 +1,6; -78,7 +78,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +9/-9 (18 lines); hunks: -1,6 +1,6; -78,7 +78,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx
@@ -1,6 +1,6 @@
-title: Hy4-Preview
-description: "Deploy Tencent Hy4-Preview with SGLang — launch recipes for the 770B-parameter Mixture-of-Experts model with MLA, DeepSeek Sparse Attention (DSA), and MTP speculativ
+title: Hy4 preview
+description: "Deploy Tencent Hy4 preview with SGLang — launch recipes for the 770B-parameter Mixture-of-Experts model with MLA, DeepSeek Sparse Attention (DSA), and MTP speculativ
@@ -78,7 +78,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-**Hy4-Preview** is Tencent's next-generation flagship Mixture-of-Experts language model: 770B total parameters with 49B active per token, pairing a DeepSeek-style MLA + sparse-att
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +9/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Tencent/Hunyuan3-Preview.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36805 - Support Hy4-preview

- 链接: https://github.com/sgl-project/sglang/pull/36805
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/layernorm/hy4_ihc.py`, `python/sglang/srt/configs/hy_v4.py`, `python/sglang/srt/models/hunyuan_v4.py`, `python/sglang/srt/models/hunyuan_v4_nextn.py`, `test/registered/kernels/ops/attention/test_hy4_hpc_gated_mla.py` 等 9 个文件；关联提交 `55bf3380e073`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+3387/-103，可读 patch 4334 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4.py` added +734/-0 (734 lines); hunks: -0,0 +1,734; symbols: _hpc_ihc_available, permute_hyv4_indexer_weight, HYV4HCPreLayer, __init__，涉及 `_hpc_ihc_available, permute_hyv4_indexer_weight, HYV4HCPreLayer`；`python/sglang/srt/models/hunyuan_v4_nextn.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: _mtp_quant_config, HYV4MTPDecoderLayer, __init__, forward，涉及 `_mtp_quant_config, HYV4MTPDecoderLayer, __init__`；`python/sglang/srt/configs/hy_v4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: HYV4Config, __init__, _validate_hy_v4，涉及 `HYV4Config, __init__, _validate_hy_v4`；`test/registered/unit/models/test_hunyuan_v4.py` added +119/-0 (119 lines); hunks: -0,0 +1,119; symbols: test_attention_gate_uses_attention_tp, fake_attention_init, FakeColumnParallelLinear, __init__，涉及 `test_attention_gate_uses_attention_tp, fake_attention_init, FakeColumnParallelLinear`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4.py` added +734/-0 (734 lines); hunks: -0,0 +1,734; symbols: _hpc_ihc_available, permute_hyv4_indexer_weight, HYV4HCPreLayer, __init__
  - `python/sglang/srt/models/hunyuan_v4_nextn.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: _mtp_quant_config, HYV4MTPDecoderLayer, __init__, forward
  - `python/sglang/srt/configs/hy_v4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: HYV4Config, __init__, _validate_hy_v4
  - `test/registered/unit/models/test_hunyuan_v4.py` added +119/-0 (119 lines); hunks: -0,0 +1,119; symbols: test_attention_gate_uses_attention_tp, fake_attention_init, FakeColumnParallelLinear, __init__
  - `test/registered/unit/models/test_hunyuan_v4_nextn_weight_loading.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: TestHunyuanV4NextNWeightLoading, test_indexer_checkpoint_layout_is_permuted
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4.py
@@ -0,0 +1,734 @@
+import functools
+import logging
+from typing import Iterable, Tuple
+import torch
+from torch import nn
+from transformers import PretrainedConfig
diff -- python/sglang/srt/models/hunyuan_v4_nextn.py
@@ -0,0 +1,229 @@
+import copy
+from typing import Iterable, Tuple
+import torch
+from torch import nn
+from sglang.srt.distributed import get_pp_group
+from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
diff -- python/sglang/srt/configs/hy_v4.py
@@ -0,0 +1,152 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4.py` added +734/-0; `python/sglang/srt/models/hunyuan_v4_nextn.py` added +229/-0; `python/sglang/srt/configs/hy_v4.py` added +152/-0; `python/sglang/kernels/ops/layernorm/hy4_ihc.py` added +443/-0
  - tests: `test/registered/unit/models/test_hunyuan_v4.py` added +119/-0; `test/registered/unit/models/test_hunyuan_v4_nextn_weight_loading.py` added +42/-0; `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py` added +229/-0; `test/registered/kernels/ops/attention/test_hy4_hpc_gated_mla.py` added +145/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dsa_sink_pad_cache.py`, `test/registered/kernels/ops/attention/test_hy4_hpc_gated_mla.py`, `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py`, `test/registered/kernels/ops/layernorm/test_hy4_hpc_ihc.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42477 - [Refactor] Build the Hunyuan V4 decoder from stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42477
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/hunyuan_v4.py`, `python/sglang/srt/models/hunyuan_v4_nextn.py`；关联提交 `92d60351e2eb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+531/-34，可读 patch 705 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4.py` modified +101/-20 (121 lines); hunks: -7,7 +7,14; -342,7 +349,8 @@ def __init__(; symbols: __init__, dispatch_attn_forward_method, _HeadNorm, __call__，涉及 `__init__, dispatch_attn_forward_method, _HeadNorm`；`python/sglang/srt/models/hunyuan_v4_nextn.py` modified +29/-14 (43 lines); hunks: -5,7 +5,13; -61,9 +67,19 @@ def __init__(self, config, quant_config=None, prefix="", alt_...; symbols: __init__, forward, HYV4ModelNextN，涉及 `__init__, forward, HYV4ModelNextN`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4.py` modified +101/-20 (121 lines); hunks: -7,7 +7,14; -342,7 +349,8 @@ def __init__(; symbols: __init__, dispatch_attn_forward_method, _HeadNorm, __call__
  - `python/sglang/srt/models/hunyuan_v4_nextn.py` modified +29/-14 (43 lines); hunks: -5,7 +5,13; -61,9 +67,19 @@ def __init__(self, config, quant_config=None, prefix="", alt_...; symbols: __init__, forward, HYV4ModelNextN
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4.py
@@ -7,7 +7,14 @@
-from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
+from sglang.srt.layers.layer_boundary import (
+    IHCState,
+    declare_attn,
+    declare_ffn,
+    get_attn_tp_context,
diff -- python/sglang/srt/models/hunyuan_v4_nextn.py
@@ -5,7 +5,13 @@
-from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
+from sglang.srt.layers.layer_boundary import (
+    declare_attn,
+    declare_ffn,
+    get_attn_tp_context,
+    make_stages,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4.py` modified +101/-20; `python/sglang/srt/models/hunyuan_v4_nextn.py` modified +29/-14
- 验证与风险: diff 自带测试面 `test/registered/unit/layer_boundary/test_ihc_residual_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51160 - [Doc] cookbook: Add Hy4-flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/51160
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx`, `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy4-flash.jsx`；关联提交 `47d00340ba64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+545/-2，可读 patch 571 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4-flash.jsx` added +375/-0 (375 lines); hunks: -0,0 +1,375；`docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx` added +89/-0 (89 lines); hunks: -0,0 +1,89；`docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` added +79/-0 (79 lines); hunks: -0,0 +1,79；`docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4-flash.jsx` added +375/-0 (375 lines); hunks: -0,0 +1,375
  - `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx` added +89/-0 (89 lines); hunks: -0,0 +1,89
  - `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` added +79/-0 (79 lines); hunks: -0,0 +1,79
  - `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4-flash.jsx
@@ -0,0 +1,375 @@
+// Hy4-flash cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+//
+// Deploy dims (matchDims): Hardware × Model Variant × Quantization × Strategy.
+// No nodes dim — every recipe is a single host.
+//
diff -- docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx
@@ -0,0 +1,89 @@
+// Hy4-flash benchmark data — one entry per config cell `match` tuple.
+//
+// Bare-match stubs show "pending" on the card. When a cell's numbers land,
+// fill the entry with the measured data and set `sglang_version` to the exact
+// commit/tag they were measured on.
+// tokens_per_sec_per_gpu = total (input + output) tok/s ÷ GPUs.
diff -- docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx
@@ -0,0 +1,79 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4-flash.jsx` added +375/-0; `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx` added +89/-0; `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` added +79/-0; `docs/cookbook/autoregressive/Tencent/Hy4-Preview.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/tencent/hy4-flash.jsx`, `docs/src/snippets/configs/tencent/hy4-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #51691 - [Doc] cookbook: Add Hy4

- 链接: https://github.com/sgl-project/sglang/pull/51691
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4.mdx`, `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy4.jsx`, `python/sglang/cli/_commands/tencent--Hy4-FP8.json`；关联提交 `a3b756844be5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+797/-7，可读 patch 870 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4.jsx` added +287/-0 (287 lines); hunks: -0,0 +1,287；`docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` added +37/-0 (37 lines); hunks: -0,0 +1,37；`docs/cookbook/autoregressive/Tencent/Hy4.mdx` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: make_image，涉及 `make_image`；`python/sglang/cli/_commands/tencent--Hy4-FP8.json` added +10/-0 (10 lines); hunks: -0,0 +1,10。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4.jsx` added +287/-0 (287 lines); hunks: -0,0 +1,287
  - `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` added +37/-0 (37 lines); hunks: -0,0 +1,37
  - `docs/cookbook/autoregressive/Tencent/Hy4.mdx` added +427/-0 (427 lines); hunks: -0,0 +1,427; symbols: make_image
  - `python/sglang/cli/_commands/tencent--Hy4-FP8.json` added +10/-0 (10 lines); hunks: -0,0 +1,10
  - `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4.jsx
@@ -0,0 +1,287 @@
+// Hy4 cookbook config. Consumed by _deployment.jsx + _playground.jsx;
+// see _deployment.jsx header for the field contract.
+//
+// Sizing: the FP8 checkpoint holds ~786GB of weights → TP8 on 8x H200
+// or B200 (~98GB/rank), or TP4 on 4x B300/GB300 (~197GB/rank).
+// The BF16 checkpoint (~1.55TB) exceeds both layouts, so it has no recipe.
diff -- docs/src/snippets/configs/tencent/hy4-benchmarks.jsx
@@ -0,0 +1,37 @@
+export const benchmarks = [
+  {
+    match: { hw: "h200", quant: "fp8", strategy: "low-latency" },
+    sglang_version: "dd8756f1189c",
+    speed: [
+      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
diff -- docs/cookbook/autoregressive/Tencent/Hy4.mdx
@@ -0,0 +1,427 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4.jsx` added +287/-0; `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` added +37/-0; `docs/cookbook/autoregressive/Tencent/Hy4.mdx` added +427/-0; `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` modified +0/-1
  - runtime: `python/sglang/cli/_commands/tencent--Hy4-FP8.json` added +10/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/tencent--Hy4-FP8.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51700 - [Doc] cookbook: Align Hy4 installation with the Docker guide

- 链接: https://github.com/sgl-project/sglang/pull/51700
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx`, `docs/cookbook/autoregressive/Tencent/Hy4.mdx`, `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx`, `docs/src/snippets/configs/tencent/hy4.jsx`, `python/sglang/cli/_commands/tencent--Hy4-FP8.json`；关联提交 `518dd30af21b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+96/-19，可读 patch 192 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` modified +17/-3 (20 lines); hunks: -10,7 +10,18 @@ export const benchmarks = [; -24,11 +35,14 @@ export const benchmarks = [；`docs/src/snippets/configs/tencent/hy4.jsx` modified +2/-2 (4 lines); hunks: -177,7 +177,7 @@ export const config = {; -208,7 +208,7 @@ export const config = {；`docs/cookbook/autoregressive/Tencent/Hy4.mdx` modified +74/-12 (86 lines); hunks: -10,21 +10,21 @@ tag: NEW; -112,7 +112,7 @@ These are opt-in additions to the Deploy recipes.；`python/sglang/cli/_commands/tencent--Hy4-FP8.json` modified +2/-2 (4 lines); hunks: -1,8 +1,8。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` modified +17/-3 (20 lines); hunks: -10,7 +10,18 @@ export const benchmarks = [; -24,11 +35,14 @@ export const benchmarks = [
  - `docs/src/snippets/configs/tencent/hy4.jsx` modified +2/-2 (4 lines); hunks: -177,7 +177,7 @@ export const config = {; -208,7 +208,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Tencent/Hy4.mdx` modified +74/-12 (86 lines); hunks: -10,21 +10,21 @@ tag: NEW; -112,7 +112,7 @@ These are opt-in additions to the Deploy recipes.
  - `python/sglang/cli/_commands/tencent--Hy4-FP8.json` modified +2/-2 (4 lines); hunks: -1,8 +1,8
  - `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4-benchmarks.jsx
@@ -10,7 +10,18 @@ export const benchmarks = [
-  { match: { hw: "h200", quant: "fp8", strategy: "high-throughput" } },
+  {
+    match: { hw: "h200", quant: "fp8", strategy: "high-throughput" },
+    sglang_version: "2dffce694e0b",
+    speed: [
+      { workload: { dataset: "random", isl: 8192, osl: 1024, max_concurrency: 1 },
diff -- docs/src/snippets/configs/tencent/hy4.jsx
@@ -177,7 +177,7 @@ export const config = {
-      verified: false,
+      verified: true,
@@ -208,7 +208,7 @@ export const config = {
-      verified: false,
+      verified: true,
diff -- docs/cookbook/autoregressive/Tencent/Hy4.mdx
@@ -10,21 +10,21 @@ tag: NEW
-Start an interactive container with GPU access, shared memory, the Hugging Face cache, port 30000, and your checkpoint token. Replace `<your-hf-token>` before running this command
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4-benchmarks.jsx` modified +17/-3; `docs/src/snippets/configs/tencent/hy4.jsx` modified +2/-2; `docs/cookbook/autoregressive/Tencent/Hy4.mdx` modified +74/-12; `docs/cookbook/autoregressive/Tencent/Hy4-flash.mdx` modified +1/-0
  - runtime: `python/sglang/cli/_commands/tencent--Hy4-FP8.json` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/tencent--Hy4-FP8.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51646 - [Feat] kernels: Hy4-Flash IndexPool, Engram and fused iHC post-pre kernels

- 链接: https://github.com/sgl-project/sglang/pull/51646
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `python/sglang/kernels/ops/embeddings/hy4_flash_engram.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc.py`, `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py`；关联提交 `f389121c03ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+1485/-17，可读 patch 1550 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` added +838/-0 (838 lines); hunks: -0,0 +1,838; symbols: _rope_quant_row, _mrope_positions, _query_kernel, _mrope_args，涉及 `_rope_quant_row, _mrope_positions, _query_kernel`；`python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +446/-15 (461 lines); hunks: -100,6 +100,99 @@ def _hy4_ihc_pre_stage1(; -201,6 +294,13 @@ def _hy4_ihc_post_kernel(; symbols: _hy4_ihc_pre_stage1, _ihc_dot_partials, _hy4_ihc_pre_stage1_tokens, _hy4_ihc_pre_stage2，涉及 `_hy4_ihc_pre_stage1, _ihc_dot_partials, _hy4_ihc_pre_stage1_tokens`；`python/sglang/kernels/ops/embeddings/hy4_flash_engram.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _engram_lookup_kernel, hy4_flash_engram_lookup, _engram_combine_kernel, hy4_flash_engram_combine，涉及 `_engram_lookup_kernel, hy4_flash_engram_lookup, _engram_combine_kernel`；`test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py` modified +12/-2 (14 lines); hunks: -129,6 +129,7 @@ def test_split_k_matches_single_cta(self):; -160,8 +161,17 @@ def test_split_k_matches_single_cta(self):; symbols: test_split_k_matches_single_cta, test_fused_ihc_failure_disables_each_path, TupleLinear，涉及 `test_split_k_matches_single_cta, test_fused_ihc_failure_disables_each_path, TupleLinear`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` added +838/-0 (838 lines); hunks: -0,0 +1,838; symbols: _rope_quant_row, _mrope_positions, _query_kernel, _mrope_args
  - `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +446/-15 (461 lines); hunks: -100,6 +100,99 @@ def _hy4_ihc_pre_stage1(; -201,6 +294,13 @@ def _hy4_ihc_post_kernel(; symbols: _hy4_ihc_pre_stage1, _ihc_dot_partials, _hy4_ihc_pre_stage1_tokens, _hy4_ihc_pre_stage2
  - `python/sglang/kernels/ops/embeddings/hy4_flash_engram.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _engram_lookup_kernel, hy4_flash_engram_lookup, _engram_combine_kernel, hy4_flash_engram_combine
  - `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py` modified +12/-2 (14 lines); hunks: -129,6 +129,7 @@ def test_split_k_matches_single_cta(self):; -160,8 +161,17 @@ def test_split_k_matches_single_cta(self):; symbols: test_split_k_matches_single_cta, test_fused_ihc_failure_disables_each_path, TupleLinear
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py
@@ -0,0 +1,838 @@
+"""Triton kernels for the Hunyuan-4-Flash IndexPool indexer and window layers.
+Layout contract (shared with ``hunyuan_v4_flash.FlashIndexPool``):
+* Each completed group of ``RATIO`` tokens stores one pooled FP8 key (128 bytes)
+  plus an fp32 scale in the DSA index-key cache, at the KV slot of the group's
+  first token. A cache page holds ``PAGE`` tokens: the keys of the page first
+  (``PAGE * 128`` bytes), then their scales (``PAGE * 4`` bytes).
diff -- python/sglang/kernels/ops/layernorm/hy4_ihc.py
@@ -100,6 +100,99 @@ def _hy4_ihc_pre_stage1(
+@triton.jit
+def _ihc_dot_partials(
+    x_bf16,
+    fn_ptr,
+    k_offs,
+    k_mask,
diff -- python/sglang/kernels/ops/embeddings/hy4_flash_engram.py
@@ -0,0 +1,189 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` added +838/-0; `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +446/-15; `python/sglang/kernels/ops/embeddings/hy4_flash_engram.py` added +189/-0
  - tests: `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py` modified +12/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_hy4_decode_kernels.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51969 - [Fix] hunyuan_v4_flash: Read TP size and rank through get_parallel() and list its fusion gate

- 链接: https://github.com/sgl-project/sglang/pull/51969
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/hunyuan_v4_flash.py`；关联提交 `d2d70c6dd675`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-12，可读 patch 58 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +3/-10 (13 lines); hunks: -36,10 +36,6; -82,7 +78,7; symbols: _maybe_all_reduce, forward, FlashEngramEmbedding, __init__，涉及 `_maybe_all_reduce, forward, FlashEngramEmbedding`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4_flash.py` modified +3/-10 (13 lines); hunks: -36,10 +36,6; -82,7 +78,7; symbols: _maybe_all_reduce, forward, FlashEngramEmbedding, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4_flash.py
@@ -36,10 +36,6 @@
-from sglang.srt.distributed.parallel_state import (
-    get_tensor_model_parallel_rank,
-    get_tensor_model_parallel_world_size,
-)
@@ -82,7 +78,7 @@
-    if get_tensor_model_parallel_world_size() > 1:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +3/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/hunyuan_v4_flash.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52747 - [Fix] hunyuan_v4_flash: Stop IndexPool kernels from compiling per batch shape

- 链接: https://github.com/sgl-project/sglang/pull/52747
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`；关联提交 `f7fbae17ce7f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+20/-7，可读 patch 82 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +20/-7 (27 lines); hunks: -22,6 +22,10; -60,7 +64,8 @@ def _mrope_positions(p0, p1, p2, S1: tl.constexpr, S2: tl.cons...; symbols: _rope_quant_row, _mrope_positions, _query_kernel, _pool_group，涉及 `_rope_quant_row, _mrope_positions, _query_kernel`。
- 代码 diff 细节:
  - `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +20/-7 (27 lines); hunks: -22,6 +22,10; -60,7 +64,8 @@ def _mrope_positions(p0, p1, p2, S1: tl.constexpr, S2: tl.cons...; symbols: _rope_quant_row, _mrope_positions, _query_kernel, _pool_group
- 关键代码摘录:

```diff
diff -- python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py
@@ -22,6 +22,10 @@
+# Row counts, page-table widths and row offsets change with every batch;
+# specializing on them compiles a new kernel variant while serving.
+_PAGE_TABLE_ARGS = ("pages_stride", "num_pages")
@@ -60,7 +64,8 @@ def _mrope_positions(p0, p1, p2, S1: tl.constexpr, S2: tl.constexpr):
-@triton.jit
+# With MROPE, pos_stride_a is the batch's token count.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +20/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52400 - [Perf] hunyuan_v4_flash: Length-aware decode top-k for the IndexPool

- 链接: https://github.com/sgl-project/sglang/pull/52400
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `python/sglang/srt/models/hunyuan_v4_flash.py`, `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py`；关联提交 `7716b0dece68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+271/-16，可读 patch 415 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +34/-0 (34 lines); hunks: -476,6 +476,40 @@ def _select(self, layout: "_RowLayout", q_fp8, weights, dec...; symbols: _select, score，涉及 `_select, score`；`python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +124/-16 (140 lines); hunks: -468,20 +468,93 @@ def _logits_kernel(; -535,11 +608,13 @@ def _logits_rows_kernel(; symbols: _logits_kernel, _logits_block, _logits_rows_kernel，涉及 `_logits_kernel, _logits_block, _logits_rows_kernel`；`test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: _index_cache, TestHy4FlashIndexPoolDecodeTopK, setUp, test_length_aware_selection_matches_full_width，涉及 `_index_cache, TestHy4FlashIndexPoolDecodeTopK, setUp`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4_flash.py` modified +34/-0 (34 lines); hunks: -476,6 +476,40 @@ def _select(self, layout: "_RowLayout", q_fp8, weights, dec...; symbols: _select, score
  - `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +124/-16 (140 lines); hunks: -468,20 +468,93 @@ def _logits_kernel(; -535,11 +608,13 @@ def _logits_rows_kernel(; symbols: _logits_kernel, _logits_block, _logits_rows_kernel
  - `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: _index_cache, TestHy4FlashIndexPoolDecodeTopK, setUp, test_length_aware_selection_matches_full_width
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4_flash.py
@@ -476,6 +476,40 @@ def _select(self, layout: "_RowLayout", q_fp8, weights, decode: bool):
+        if decode and count > 0:
+            from flashinfer.topk import top_k_ragged_transform
+            # Decode CUDA graphs size the logits for the longest context; select
+            # each row's top groups within its own length instead of over that width.
+            lengths = torch.empty((rows,), dtype=torch.int32, device=positions.device)
+            logits = indexpool_kernels.indexpool_logits(
diff -- python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py
@@ -468,20 +468,93 @@ def _logits_kernel(
+    len_ptr,  # [R] int32 scored groups per row (WRITE_LENGTHS)
+    WRITE_LENGTHS: tl.constexpr,
-    gb = tl.program_id(1)
-    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
+    if WRITE_LENGTHS:
+        # A length-aware top-k never reads past a row's length: walk only this
diff -- test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py
@@ -0,0 +1,113 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +34/-0; `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +124/-16
  - tests: `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py` added +113/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53156 - [Perf] hunyuan_v4_flash: Single-pass iHC post + pre + RMSNorm on SM90

- 链接: https://github.com/sgl-project/sglang/pull/53156
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/layernorm/hy4_ihc.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py`, `python/sglang/srt/models/hunyuan_v4_flash.py`, `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py`；关联提交 `347450da7c14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+1079/-9，可读 patch 1198 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +49/-5 (54 lines); hunks: -31,6 +31,10; -1152,10 +1156,18 @@ def forward(self, hidden_states, forward_batch=None, app...; symbols: forward, HYV4FlashDecoderLayer, __init__, _ihc_pre，涉及 `forward, HYV4FlashDecoderLayer, __init__`；`python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py` added +771/-0 (771 lines); hunks: -0,0 +1,771; symbols: _load_finish_params, _finish_row, _ihc_splitk_kernel, _out_inv_rms_kernel，涉及 `_load_finish_params, _finish_row, _ihc_splitk_kernel`；`test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: _inputs, randn, rand, _rms，涉及 `_inputs, randn, rand`；`python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +27/-4 (31 lines); hunks: -7,6 +7,8; -738,10 +740,10 @@ def _hy4_ihc_pre_stage2_norm(; symbols: _hy4_ihc_pre_stage2_norm, ihc_fuses_out_norm, hy4_ihc_post_pre_norm，涉及 `_hy4_ihc_pre_stage2_norm, ihc_fuses_out_norm, hy4_ihc_post_pre_norm`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4_flash.py` modified +49/-5 (54 lines); hunks: -31,6 +31,10; -1152,10 +1156,18 @@ def forward(self, hidden_states, forward_batch=None, app...; symbols: forward, HYV4FlashDecoderLayer, __init__, _ihc_pre
  - `python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py` added +771/-0 (771 lines); hunks: -0,0 +1,771; symbols: _load_finish_params, _finish_row, _ihc_splitk_kernel, _out_inv_rms_kernel
  - `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py` added +222/-0 (222 lines); hunks: -0,0 +1,222; symbols: _inputs, randn, rand, _rms
  - `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +27/-4 (31 lines); hunks: -7,6 +7,8; -738,10 +740,10 @@ def _hy4_ihc_pre_stage2_norm(; symbols: _hy4_ihc_pre_stage2_norm, ihc_fuses_out_norm, hy4_ihc_post_pre_norm
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4_flash.py
@@ -31,6 +31,10 @@
+from sglang.kernels.ops.layernorm.hy4_ihc_single_pass import (
+    hy4_ihc_single_pass_supported,
+    prepare_hy4_ihc_single_pass,
+)
@@ -1152,10 +1156,18 @@ def forward(self, hidden_states, forward_batch=None, apply_out_norm=True):
-        self, config, layer_id, quant_config, prefix, alt_stream, rope_store=None
diff -- python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py
@@ -0,0 +1,771 @@
+"""Hy4-Flash iHC post + pre + RMSNorm, with the previous block's output RMSNorm
+folded in at every token count. SM90 (H200-tuned), hc_mult 4, hidden 3072, bf16.
+Math per token; bf16 roundings sit where the unfused path stores bf16:
+    o         = bf16(out * rsqrt(mean(out^2) + out_eps) * w_out)
+    new_res   = bf16(post[m] * o + residual[m])        (or residual, without output)
+    s         = rsqrt(mean(new_res^2) + norm_eps);  mix = (new_res . hc_fn^T) * s
diff -- test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py
@@ -0,0 +1,222 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +49/-5; `python/sglang/kernels/ops/layernorm/hy4_ihc_single_pass.py` added +771/-0; `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +27/-4
  - tests: `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py` added +222/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_hy4_ihc_single_pass.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52692 - [Perf] hunyuan_v4_flash: Fuse the IndexPool target-verify cache update into one kernel

- 链接: https://github.com/sgl-project/sglang/pull/52692
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py`, `python/sglang/srt/models/hunyuan_v4_flash.py`, `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py`；关联提交 `110bc20ebc60`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+320/-22，可读 patch 372 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +25/-22 (47 lines); hunks: -445,9 +445,6 @@ def _update_cache(self, keys, forward_batch, layout: "_RowLa...; -476,26 +473,30 @@ def _update_cache(self, keys, forward_batch, layout: "_Row...; symbols: _update_cache, _verify_pool_groups, _verify_update_cache, _capture_dfly_topk，涉及 `_update_cache, _verify_pool_groups, _verify_update_cache`；`python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +165/-0 (165 lines); hunks: -404,6 +404,171 @@ def indexpool_decode_update(; symbols: indexpool_decode_update, _verify_update_kernel, indexpool_verify_update, indexpool_pool_write，涉及 `indexpool_decode_update, _verify_update_kernel, indexpool_verify_update`；`test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _reference, TestHy4FlashIndexPoolVerifyUpdate, test_matches_unfused_path，涉及 `_reference, TestHy4FlashIndexPoolVerifyUpdate, test_matches_unfused_path`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4_flash.py` modified +25/-22 (47 lines); hunks: -445,9 +445,6 @@ def _update_cache(self, keys, forward_batch, layout: "_RowLa...; -476,26 +473,30 @@ def _update_cache(self, keys, forward_batch, layout: "_Row...; symbols: _update_cache, _verify_pool_groups, _verify_update_cache, _capture_dfly_topk
  - `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +165/-0 (165 lines); hunks: -404,6 +404,171 @@ def indexpool_decode_update(; symbols: indexpool_decode_update, _verify_update_kernel, indexpool_verify_update, indexpool_pool_write
  - `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: _reference, TestHy4FlashIndexPoolVerifyUpdate, test_matches_unfused_path
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4_flash.py
@@ -445,9 +445,6 @@ def _update_cache(self, keys, forward_batch, layout: "_RowLayout"):
-        if forward_batch.forward_mode.is_target_verify():
-            self._verify_pool_groups(forward_batch, layout, keys.shape[0])
-            return
@@ -476,26 +473,30 @@ def _update_cache(self, keys, forward_batch, layout: "_RowLayout"):
-    def _verify_pool_groups(self, forward_batch, layout: "_RowLayout", rows: int):
-        ratio = self.ratio
diff -- python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py
@@ -404,6 +404,171 @@ def indexpool_decode_update(
+@triton.jit
+def _verify_update_kernel(
+    key_ptr,  # [R, >=128] bf16 raw key projection (before its RMSNorm)
+    key_stride,
+    key_norm_ptr,  # [128] bf16 RMSNorm weight of the raw key
+    key_eps,
diff -- test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py
@@ -0,0 +1,130 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +25/-22; `python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py` modified +165/-0
  - tests: `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py` added +130/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/attention/test_hy4_flash_indexpool_verify.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52950 - [Doc] cookbook: Enable the Hunyuan reasoning and tool-call parsers for Hy4-flash

- 链接: https://github.com/sgl-project/sglang/pull/52950
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/tencent/hy4-flash.jsx`, `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json`, `python/sglang/cli/_commands/tencent--Hy4-flash.json`；关联提交 `f3ed89ad254f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+43/-12，可读 patch 152 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/tencent/hy4-flash.jsx` modified +31/-0 (31 lines); hunks: -118,6 +118,13 @@ sgl-eval run gsm8k \\; -192,6 +199,8 @@ sgl-eval run gsm8k \\；`python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json` modified +6/-6 (12 lines); hunks: -1,8 +1,8；`python/sglang/cli/_commands/tencent--Hy4-flash.json` modified +6/-6 (12 lines); hunks: -1,8 +1,8。
- 代码 diff 细节:
  - `docs/src/snippets/configs/tencent/hy4-flash.jsx` modified +31/-0 (31 lines); hunks: -118,6 +118,13 @@ sgl-eval run gsm8k \\; -192,6 +199,8 @@ sgl-eval run gsm8k \\
  - `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json` modified +6/-6 (12 lines); hunks: -1,8 +1,8
  - `python/sglang/cli/_commands/tencent--Hy4-flash.json` modified +6/-6 (12 lines); hunks: -1,8 +1,8
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/tencent/hy4-flash.jsx
@@ -118,6 +118,13 @@ sgl-eval run gsm8k \\
+    parsers: {
+      items: [
+        { id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },
+        { id: "toolCall",  label: "Tool Call Parser", flag: "--tool-call-parser auto" },
+      ],
+    },
diff -- python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json
@@ -1,8 +1,8 @@
-  {"hw":"b300","mode":"balanced","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=b300&variant=hy4-flash&quant=fp
-  {"hw":"b300","mode":"low-latency","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=b300&variant=hy4-flash&quant
-  {"hw":"gb300","mode":"balanced","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=gb300&variant=hy4-flash&quant=
-  {"hw":"gb300","mode":"low-latency","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=gb300&variant=hy4-flash&qua
-  {"hw":"h200","mode":"balanced","verified":"verified","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=h200&variant=hy4-flash&quant=fp
-  {"hw":"h200","mode":"low-latency","verified":"in-progress","gpus":4,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4-flash#hw=h200&variant=hy4-flash&qu
diff -- python/sglang/cli/_commands/tencent--Hy4-flash.json
@@ -1,8 +1,8 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/tencent/hy4-flash.jsx` modified +31/-0
  - runtime: `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json` modified +6/-6; `python/sglang/cli/_commands/tencent--Hy4-flash.json` modified +6/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/tencent--Hy4-flash-FP8.json`, `python/sglang/cli/_commands/tencent--Hy4-flash.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53699 - [Perf] fused_moe: Add H200 Triton 3.8.0 configs for Hy4-Flash FP8 at TP4

- 链接: https://github.com/sgl-project/sglang/pull/53699
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json`；关联提交 `f1a06536bf04`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+400/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json` added +200/-0 (200 lines)；`python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json` added +200/-0 (200 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json` added +200/-0 (200 lines)
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json` added +200/-0 (200 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json` added +200/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json` added +200/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=512,N=384,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128]_down.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53685 - [Perf] [NVIDIA] hunyuan_v4_flash: Run small-batch iHC post + pre + RMSNorm in a cluster CUDA kernel on SM90

- 链接: https://github.com/sgl-project/sglang/pull/53685
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/layernorm/hy4_ihc.py`, `python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py`, `python/sglang/srt/models/hunyuan_v4_flash.py`, `test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py`, `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py`；关联提交 `3796891e0b40`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1556/-7，可读 patch 1746 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +99/-4 (103 lines); hunks: -31,6 +31,10; -42,6 +46,8; symbols: _combine_eager, _takes_fp8_group_pair, HYV4FlashAttention, __init__，涉及 `_combine_eager, _takes_fp8_group_pair, HYV4FlashAttention`；`test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: _inputs, randn, rand, _rms，涉及 `_inputs, randn, rand`；`python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py` added +271/-0 (271 lines); hunks: -0,0 +1,271; symbols: ClusterConfig, _Variant, _round_up, _static_smem_bytes，涉及 `ClusterConfig, _Variant, _round_up`；`test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py` added +120/-0 (120 lines); hunks: -0,0 +1,120; symbols: _inputs, randn, _cluster, run，涉及 `_inputs, randn, _cluster`。
- 代码 diff 细节:
  - `python/sglang/srt/models/hunyuan_v4_flash.py` modified +99/-4 (103 lines); hunks: -31,6 +31,10; -42,6 +46,8; symbols: _combine_eager, _takes_fp8_group_pair, HYV4FlashAttention, __init__
  - `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: _inputs, randn, rand, _rms
  - `python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py` added +271/-0 (271 lines); hunks: -0,0 +1,271; symbols: ClusterConfig, _Variant, _round_up, _static_smem_bytes
  - `test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py` added +120/-0 (120 lines); hunks: -0,0 +1,120; symbols: _inputs, randn, _cluster, run
  - `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +76/-1 (77 lines); hunks: -7,6 +7,10; -761,7 +765,9 @@ def hy4_ihc_post_pre_norm(; symbols: hy4_ihc_post_pre_norm, _hy4_ihc_post_pre_norm_triton
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/hunyuan_v4_flash.py
@@ -31,6 +31,10 @@
+from sglang.kernels.ops.layernorm.hy4_ihc_cluster import (
+    hy4_ihc_cluster_supported,
+    prepare_hy4_ihc_cluster,
+)
@@ -42,6 +46,8 @@
+from sglang.srt.environ import envs
diff -- test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py
@@ -0,0 +1,326 @@
+"""Thread-block-cluster Hy4 iHC post + pre + RMSNorm against an fp32 reference,
+the single-pass Triton kernels and the fp8 group quant op."""
+import functools
+import sys
+import pytest
+import torch
diff -- python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py
@@ -0,0 +1,271 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/hunyuan_v4_flash.py` modified +99/-4; `python/sglang/kernels/ops/layernorm/hy4_ihc_cluster.py` added +271/-0; `python/sglang/kernels/ops/layernorm/hy4_ihc.py` modified +76/-1
  - tests: `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py` added +326/-0; `test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py` added +120/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/layernorm/test_hy4_ihc_cluster.py`, `test/registered/kernels/benchmark/layernorm/bench_hy4_ihc_cluster.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
