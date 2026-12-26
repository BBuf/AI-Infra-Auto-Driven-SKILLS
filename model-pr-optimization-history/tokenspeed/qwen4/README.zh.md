# TokenSpeed Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/recipes/qwen4.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298), [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829), [#4834](https://github.com/lightseekorg/tokenspeed/pull/4834), [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846), [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847), [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) |
| `test/runtime/test_qwen4_moe.py` | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |

## PR 覆盖总览

- Git 时间线核对至 [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)（2026-12-26）
- git 追溯 PR 数: 8
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 8
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) | merged | feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints | `test/runtime/test_qwen4_moe.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/mha.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/qwen4.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829) | merged | docs(recipes): state shared builder and MI355X guidance once | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4834](https://github.com/lightseekorg/tokenspeed/pull/4834) | merged | docs(recipes): spell model names as their publishers do | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846) | merged | docs(recipes): restructure the model recipes and state shared guidance once | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847) | merged | docs(recipes): use Hub model IDs instead of placeholder paths | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) | merged | docs: align page titles and headings | `docs/recipes/qwen4.md` |

## 逐 PR diff 审计卡

### PR #4147 - feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints

- 状态/时间: merged / 2026-12-04T01:29:39Z

TokenSpeed 注册公开的 MoE 文本及多模态架构名，并将权重接入实验版实现。QSA 的 K/V 可用打包 E2M1，每 16 个 head 元素配一份 E4M3 scale。应分别检查文本与多模态配置加载、PLE 放置，以及 FlatKV 内联或独立 scale 平面的布局。

`"Qwen4MoeForCausalLM": Qwen4MoeTextConfig,` · [改动源码: `python/tokenspeed/runtime/configs/qwen4_exp_config.py`](https://github.com/lightseekorg/tokenspeed/blob/c9730a2092ca1f995bb76ee9679d23984b02a7d3/python/tokenspeed/runtime/configs/qwen4_exp_config.py) · [完整补丁 8,007 行，56 个文件，+5688/−400](https://github.com/lightseekorg/tokenspeed/pull/4147/files)

### PR #4278 - docs: refactor user guides and navigation

- 状态/时间: merged / 2026-12-06T09:55:40Z

文档重组将 Qwen4 的服务命令放入独立配方。NVIDIA 的 FP8 与 BF16 配方选择不同的 MoE 后端，AMD 路径需要 Quark 打包专家，其余权重保留 BF16。验证时查看对应硬件的配方并执行就绪请求，再将其作为部署依据。

`--model Qwen/Qwen4-35B-A3B-FP8` · [改动源码: `docs/recipes/qwen4.md`](https://github.com/lightseekorg/tokenspeed/blob/ceb785fa68af40c1a1b772a17ed2d881f3cbd17c/docs/recipes/qwen4.md) · [完整补丁 27,222 行，115 个文件，+14361/−8686](https://github.com/lightseekorg/tokenspeed/pull/4278/files)

### PR #4298 - docs: select hardware in each model recipe to generate its launch command

- 状态/时间: merged / 2026-12-07T02:16:59Z

Qwen4 手册从静态命令改为按硬件生成启动命令和验证请求；缺少配方的设备无法在选择器中执行。复现时记录实际选中的硬件、精度及生成结果，并核验网关是否就绪。

`<RecipeBuilder :models="['qwen4']" />` · [改动源码: `docs/recipes/qwen4.md`](https://github.com/lightseekorg/tokenspeed/blob/82ee387c1597f51e2f23d9b72dc96501facb66aa/docs/recipes/qwen4.md) · [完整补丁 3,843 行，25 个文件，+810/−1708](https://github.com/lightseekorg/tokenspeed/pull/4298/files)

### PR #4829 - docs(recipes): state shared builder and MI355X guidance once

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4829
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/qwen4.md`；关联提交 `f9ac72de89a3`
- 自动提取（不是人工审计）: GitHub files API，20 个文件，+168/-444，可读补丁 1022 行。

- `docs/recipes/qwen4.md` modified +1/-7 (8 lines); hunks: -8,7 +8,6 @@ on AMD.; -21,15 +20,10 @@ TokenSpeed enables Host KVStore by default.

```diff
diff -- docs/recipes/qwen4.md
@@ -8,7 +8,6 @@ on AMD.
-- Make the `curl` command available for the readiness checks.
@@ -21,15 +20,10 @@ TokenSpeed enables Host KVStore by default.
-Select your hardware and a configuration. The builder prints the launch
-command and the request that verifies the server. Hardware without a command
-for this model is unavailable.
+Select your hardware and a configuration.
```

### PR #4834 - docs(recipes): spell model names as their publishers do

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4834
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/qwen4.md`；关联提交 `a790ae4308b3`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+74/-74，可读补丁 472 行。

- `docs/recipes/qwen4.md` modified +1/-1 (2 lines); hunks: -46,7 +46,7 @@ the checkpoint:

```diff
diff -- docs/recipes/qwen4.md
@@ -46,7 +46,7 @@ the checkpoint:
-   [Qwen3.8 Flash Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
+   [Qwen3.8-Flash-Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
```

### PR #4846 - docs(recipes): restructure the model recipes and state shared guidance once

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4846
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/qwen4.md`；关联提交 `6960df73ab3f`
- 自动提取（不是人工审计）: GitHub files API，21 个文件，+1340/-1829，可读补丁 3770 行。

- `docs/recipes/qwen4.md` modified +22/-32 (54 lines); hunks: -1,56 +1,46

```diff
diff -- docs/recipes/qwen4.md
@@ -1,56 +1,46 @@
-<a id="qwen4"></a>
-Serve Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with MXFP4 weights
-on AMD.
+This recipe serves Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with
+MXFP4 weights on AMD.
-## Prerequisites
```

### PR #4847 - docs(recipes): use Hub model IDs instead of placeholder paths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4847
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/qwen4.md`；关联提交 `af2b801c532d`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+41/-43，可读补丁 168 行。

- `docs/recipes/qwen4.md` modified +4/-9 (13 lines); hunks: -31,15 +31,10 @@ The host KV cache is on by default.

```diff
diff -- docs/recipes/qwen4.md
@@ -31,15 +31,10 @@ The host KV cache is on by default.
-The command starts one replica with `--tensor-parallel-size 1`. Before you
-launch it, prepare the checkpoint:
-1. Quantize the routed and shared experts to MXFP4 with AMD Quark, using the
-   same quantization layout as the
-   [Qwen3.8-Flash-Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
-   Keep the rest of the checkpoint, including the MTP layer, in BF16.
```

### PR #4871 - docs: align page titles and headings

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4871
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/qwen4.md`；关联提交 `982a635a2885`
- 自动提取（不是人工审计）: GitHub files API，38 个文件，+68/-46，可读补丁 460 行。

- `docs/recipes/qwen4.md` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ MXFP4 weights on AMD.

```diff
diff -- docs/recipes/qwen4.md
@@ -7,7 +7,7 @@ MXFP4 weights on AMD.
-  instructions, see [Getting started](../guides/getting-started.md).
+  instructions, see [Get started with TokenSpeed](../guides/getting-started.md).
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
