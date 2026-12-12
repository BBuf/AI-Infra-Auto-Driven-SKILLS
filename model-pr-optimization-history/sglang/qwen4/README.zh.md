# SGLang Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

[H200 实测示例](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md)用正式发布的 FP8 权重，对照了 prefill 和 decode 阶段的 PLE 短卷积调用。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55206](https://github.com/sgl-project/sglang/pull/55206), [#55211](https://github.com/sgl-project/sglang/pull/55211), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497) |
| `docs/src/snippets/configs/Qwen/qwen4.jsx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497) |
| `python/sglang/srt/function_call/qwen4_detector.py` | [#55676](https://github.com/sgl-project/sglang/pull/55676) |
| `test/registered/unit/configs/test_qwen4_config.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `test/registered/unit/parser/test_qwen4_content_format.py` | [#55675](https://github.com/sgl-project/sglang/pull/55675) |

## PR 覆盖总览

- Git 时间线核对至 [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2)（2026-12-12）
- git 追溯 PR 数: 11
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 11
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#55185](https://github.com/sgl-project/sglang/pull/55185) | merged | [Doc] cookbook: Add Qwen4-35B-A3B cookbook | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json` |
| 2026-12-04 | [#55211](https://github.com/sgl-project/sglang/pull/55211) | merged | [Fix] cookbook: Fix the Qwen4-35B-A3B cookbook checks on main after #55185 | `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B.json` |
| 2026-12-04 | [#55188](https://github.com/sgl-project/sglang/pull/55188) | merged | [Doc] cookbook: Verify Qwen4 FP8 on M890 and disable it on 810E | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-04 | [#55206](https://github.com/sgl-project/sglang/pull/55206) | merged | [Doc] cookbook: Fix Qwen4 source installation | `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-05 | [#55222](https://github.com/sgl-project/sglang/pull/55222) | merged | [Doc] cookbook: Use --reasoning-parser auto and --tool-call-parser auto for Qwen4-35B-A3B | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json` |
| 2026-12-07 | [#55674](https://github.com/sgl-project/sglang/pull/55674) | merged | [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp | `test/registered/unit/configs/test_qwen4_config.py`, `python/sglang/srt/configs/qwen4_exp.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#55676](https://github.com/sgl-project/sglang/pull/55676) | merged | [Feat] function_call: Add the Qwen4 tool-call detector | `test/registered/unit/function_call/test_qwen4_detector.py`, `python/sglang/srt/function_call/qwen4_detector.py` |
| 2026-12-07 | [#55675](https://github.com/sgl-project/sglang/pull/55675) | merged | [Feat] parser: Add the Qwen4 reasoning parser and template detection | `test/registered/unit/parser/test_qwen4_content_format.py`, `python/sglang/srt/parser/reasoning_parser.py`, `python/sglang/srt/entrypoints/openai/protocol.py` |
| 2026-12-08 | [#55243](https://github.com/sgl-project/sglang/pull/55243) | merged | [Doc] [AMD] cookbook: Fix the Qwen4-35B-A3B AMD image tag and Docker launch notes | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-09 | [#56497](https://github.com/sgl-project/sglang/pull/56497) | merged | [Doc] [NPU] cookbook: add qwen4 cookbook for npu | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-09 | [#56240](https://github.com/sgl-project/sglang/pull/56240) | merged | [Doc] cookbook: Use 32 resident experts and the decode CUDA graph in the Qwen4-35B-A3B 16 GB recipe | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |

## 逐 PR diff 审计卡

### PR #55185 - [Doc] cookbook: Add Qwen4-35B-A3B cookbook

- 状态/时间: merged / 2026-12-04T02:09:49Z

首版 Qwen4-35B-A3B 部署手册按模型精度、硬件和策略生成启动命令，并区分专用镜像。除各加速器后端外，还列出面向低显存环境的实验性专家分页路径。复用性能记录前应复核命令所选变体及设备数。

`docker pull lmsysorg/sglang:qwen4` · [改动源码: `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) · [完整补丁 2,456 行，12 个文件，+2307/−21](https://github.com/sgl-project/sglang/pull/55185/files)

### PR #55211 - [Fix] cookbook: Fix the Qwen4-35B-A3B cookbook checks on main after #55185

- 状态/时间: merged / 2026-12-04T03:42:43Z

手册合入时，main 尚未注册配方所用的解析器名。配方准入测试标识受影响的 BF16、FP8 和 NVFP4 集合，导出器重建 CLI 命令快照并补入 MI350X。验证时应对照所选构建已注册的解析器检查 Guide 最终生成的命令。

`"Qwen/Qwen4-35B-A3B-FP8": None,  # every recipe` · [改动源码: `test/registered/unit/cli/test_serve_backends.py`](https://github.com/sgl-project/sglang/blob/874127ea149a007be8c6e391ee7b79937793964e/test/registered/unit/cli/test_serve_backends.py) · [完整补丁 73 行，5 个文件，+13/−9](https://github.com/sgl-project/sglang/pull/55211/files)

### PR #55188 - [Doc] cookbook: Verify Qwen4 FP8 on M890 and disable it on 810E

- 状态/时间: merged / 2026-12-04T06:15:34Z

PPU 设备选择器原先把 M890 与 810E 的 FP8 状态混在一起。文档及命令生成器现在开放已验证的 M890 FP8、禁用待验证的 810E FP8，两者仍可用 BF16。应逐设备选择精度并检查生成命令。

`disableReason: "The 810E FP8 recipe is not offered until verified."` · [改动源码: `docs/src/snippets/configs/Qwen/qwen4.jsx`](https://github.com/sgl-project/sglang/blob/0f2576c7873a47e5e1d0dd510f67d1ffbee6ad26/docs/src/snippets/configs/Qwen/qwen4.jsx) · [完整补丁 94 行，2 个文件，+8/−28](https://github.com/sgl-project/sglang/pull/55188/files)

### PR #55206 - [Doc] cookbook: Fix Qwen4 source installation

- 状态/时间: merged / 2026-12-04T06:19:20Z

首版手册的源码安装命令含 PR 编号占位符。本次换为当时实际的支持分支并检出抓取的版本。复现首发构建时应记录实际 SHA；之后配置和解析器分别合入了主线。

`git fetch origin refs/pull/55182/head` · [改动源码: `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`](https://github.com/sgl-project/sglang/blob/0179a48e23e934b0d3f9cee39162f39e7a252dba/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) · [完整补丁 21 行，1 个文件，+3/−3](https://github.com/sgl-project/sglang/pull/55206/files)

### PR #55222 - [Doc] cookbook: Use --reasoning-parser auto and --tool-call-parser auto for Qwen4-35B-A3B

- 状态/时间: merged / 2026-12-05T07:41:41Z

Qwen4 配方改由服务端根据加载的模板识别推理与工具解析器。文档、命令生成器和导出的 CLI 命令使用同一组选项。在已实现自动识别的构建上分别验证关闭思考、正常思考和流式工具调用。

`{ id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },` · [改动源码: `docs/src/snippets/configs/Qwen/qwen4.jsx`](https://github.com/sgl-project/sglang/blob/f05567e4cf5a655aa3b903432426b3534eadc524/docs/src/snippets/configs/Qwen/qwen4.jsx) · [完整补丁 747 行，6 个文件，+141/−146](https://github.com/sgl-project/sglang/pull/55222/files)

### PR #55674 - [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp

- 状态/时间: merged / 2026-12-07T22:34:16Z

公开的稠密与 MoE 检查点类别不同于实验版运行时名称。加载器复制配置后转换架构和嵌套文本、视觉配置，并保留来源类型，稠密模型没有专家时清空相应字段。配置测试覆盖两个别名，稠密模型还会拒绝 layernorm 序列并行。

`normalized = copy.deepcopy(config_dict)` · [改动源码: `python/sglang/srt/configs/qwen4_exp.py`](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/python/sglang/srt/configs/qwen4_exp.py) · [完整补丁 383 行，6 个文件，+232/−10](https://github.com/sgl-project/sglang/pull/55674/files)

### PR #55676 - [Feat] function_call: Add the Qwen4 tool-call detector

- 状态/时间: merged / 2026-12-07T22:48:12Z

Qwen4 在工具调用外层标记里输出函数头和命名参数块。检测器拼接跨流块边界的数据，依参数 schema 转换标量，并区分末尾截断和已闭合但格式错误的调用。验证应覆盖拆开的函数头、形似数字的字符串及混合正文。

`_PARAMETER_OPEN = "<parameter="` · [改动源码: `python/sglang/srt/function_call/qwen4_detector.py`](https://github.com/sgl-project/sglang/blob/234d7324dd2136e4ec061e98d3a912608063fcd6/python/sglang/srt/function_call/qwen4_detector.py) · [完整补丁 2,723 行，7 个文件，+2642/−0](https://github.com/sgl-project/sglang/pull/55676/files)

### PR #55675 - [Feat] parser: Add the Qwen4 reasoning parser and template detection

- 状态/时间: merged / 2026-12-07T22:49:02Z

模板可能已在提示尾部打开思考区。Qwen4 detector 对增量与完整输出都按结束标记切分推理文本，并处理已关闭思考的模板；协议层将 off 映射到 none 档位。用被切开输出的分隔符以及思考区内出现的工具标记检验边界。

`class Qwen4ReasoningDetector(BaseReasoningFormatDetector):` · [改动源码: `python/sglang/srt/parser/reasoning_parser.py`](https://github.com/sgl-project/sglang/blob/3529043266d40a137ab6b031a0f20283f031e430/python/sglang/srt/parser/reasoning_parser.py) · [完整补丁 621 行，9 个文件，+428/−7](https://github.com/sgl-project/sglang/pull/55675/files)

### PR #55243 - [Doc] [AMD] cookbook: Fix the Qwen4-35B-A3B AMD image tag and Docker launch notes

- 链接: https://github.com/sgl-project/sglang/pull/55243
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`；关联提交 `9dc135a26601`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-4，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2 (4 lines); hunks: -87,8 +87,8 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2 (5 lines); hunks: -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4; -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2 (4 lines); hunks: -87,8 +87,8 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2 (5 lines); hunks: -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4; -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -87,8 +87,8 @@ export const config = {
-    mi350x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4",
-    mi355x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4",
+    mi350x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4",
+    mi355x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4",
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4
-docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4
+docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4
@@ -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE embedding table, are
-- **AITER stack.** The recipe sets `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, and `AITER_ONLINE_TUNE=0`, plus `--attention-backend aiter` and
+- **AITER stack.** The recipe sets `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, and `HSA_COREDUMP_PATTERN=/dev/null`, pl
+- **Launching the image.** [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker) covers NVIDIA hosts (`--gpus all`). On AMD, copy the **Docke
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56497 - [Doc] [NPU] cookbook: add qwen4 cookbook for npu

- 链接: https://github.com/sgl-project/sglang/pull/56497
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`；关联提交 `9cf3bf5923c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+285/-4，可读 patch 355 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1 (250 lines); hunks: -13,6 +13,7 @@ export const config = {; -30,14 +31,31 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3 (39 lines); hunks: -11,7 +11,7 @@ tag: NEW; -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliy...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1 (250 lines); hunks: -13,6 +13,7 @@ export const config = {; -30,14 +31,31 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3 (39 lines); hunks: -11,7 +11,7 @@ tag: NEW; -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliy...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -13,6 +13,7 @@ export const config = {
+    "a5", "a3",
@@ -30,14 +31,31 @@ export const config = {
+    { label: "Ascend NPU",    items: ["a5", "a3"] },
-  runModes: (s) => s.quant === "nvfp4" || ["m890", "810e"].includes(s.hw)
+  // Ascend NPU is also Python-only and points at the PR checkouts below.
+  runModes: (s) => s.quant === "nvfp4" || ["m890", "810e", "a5", "a3"].includes(s.hw)
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -11,7 +11,7 @@ tag: NEW
-For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The **Python** and **Docker** tabs match the toggle in the
+For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The **Python** and **Docker** tabs match the toggle in the
@@ -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-
+<Tab title="Ascend NPU (A5 / A3)">
+The steps below set up **A5**. The **A3** recipe is in progress and depends on changes that are not upstream yet; see the [tracking issue](https://github.com/sgl-project/sglang/is
+Apply [PR #55182](https://github.com/sgl-project/sglang/pull/55182) and [PR #54155](https://github.com/sgl-project/sglang/pull/54155) to one SGLang branch, and build [`sgl-kernel-
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56240 - [Doc] cookbook: Use 32 resident experts and the decode CUDA graph in the Qwen4-35B-A3B 16 GB recipe

- 链接: https://github.com/sgl-project/sglang/pull/56240
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`；关联提交 `adf6ab68c080`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-4，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2 (3 lines); hunks: -1226,7 +1226,7 @@ export const config = {; -1243,7 +1243,6 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2 (9 lines); hunks: -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated token...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2 (3 lines); hunks: -1226,7 +1226,7 @@ export const config = {; -1243,7 +1243,6 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2 (9 lines); hunks: -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated token...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -1226,7 +1226,7 @@ export const config = {
-        "--paged-experts-num-resident 30",
+        "--paged-experts-num-resident 32",
@@ -1243,7 +1243,6 @@ export const config = {
-        "--cuda-graph-backend-decode disabled",
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated tokens by total elapsed ti
-The command keeps 30 of 256 routed experts per layer on the GPU. The backing store for the experts has a 24 GiB host RAM budget. The PLE embedding, the rest of the server, and the
+The command keeps 32 of 256 routed experts per layer on the GPU. The backing store for the experts has a 24 GiB host RAM budget. The PLE embedding, the rest of the server, and the
-**Preliminary performance.** On one 96 GB RTX PRO 6000, an earlier NVFP4 checkpoint with the same 30 resident experts reached **101.62 tok/s median decode** after the first output
+**Measured on an RTX PRO 6000.** On December 8, 2026, this command ran on one 96 GB RTX PRO 6000 with `RadixArk/Qwen4-35B-A3B-NVFP4` and the `lmsysorg/sglang:qwen4` image. The run
+- **32 resident experts with the decode CUDA graph enabled** (this command): **98–99 tok/s median decode** (99.5 and 98.2 tok/s in the two passes). Of the 24 requests, 23 ran at 8
+- **30 resident experts with `--cuda-graph-backend-decode disabled`** (the earlier version of this command): 12.9–20.4 tok/s across 19 requests from the same prompts. GPU memory p
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
