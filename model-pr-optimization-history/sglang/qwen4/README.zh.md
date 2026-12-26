# SGLang Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

[H200 实测示例](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md)用正式发布的 FP8 权重，对照了 prefill 和 decode 阶段的 PLE 短卷积调用。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55206](https://github.com/sgl-project/sglang/pull/55206), [#55211](https://github.com/sgl-project/sglang/pull/55211), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497), [#58546](https://github.com/sgl-project/sglang/pull/58546) |
| `docs/src/snippets/configs/Qwen/qwen4.jsx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#55684](https://github.com/sgl-project/sglang/pull/55684), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497), [#58546](https://github.com/sgl-project/sglang/pull/58546) |
| `python/sglang/srt/function_call/qwen4_detector.py` | [#55676](https://github.com/sgl-project/sglang/pull/55676) |
| `test/registered/unit/configs/test_qwen4_config.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `test/registered/unit/parser/test_qwen4_content_format.py` | [#55675](https://github.com/sgl-project/sglang/pull/55675) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 13
- 原文档显式引用补充 PR 数: 2
- 当前文档总 PR 数: 15
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-11-30 | [#54155](https://github.com/sgl-project/sglang/pull/54155) | open | [Perf] [Ascend] qwen4_exp: NPU QSA 1D index_select, fused hc_combine_and_normalize, PLE norm, and W4A8/QSA fixes | `python/sglang/srt/layers/hyperconnection.py`, `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` |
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
| 2026-12-15 | [#55684](https://github.com/sgl-project/sglang/pull/55684) | merged | [Feat] kv-cache: Add the fp4_e4m3_block16 KV cache for Qwen4 QSA | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `python/sglang/srt/layers/attention/qsa/sparse_attn.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` |
| 2026-12-16 | [#58546](https://github.com/sgl-project/sglang/pull/58546) | merged | [Doc] cookbook: Add the NVIDIA NVFP4 checkpoint to Qwen4-35B-A3B | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/nvidia--Qwen4-35B-A3B-NVFP4.json` |
| 2026-12-17 | [#55182](https://github.com/sgl-project/sglang/pull/55182) | closed | [Feat] model: Qwen4 day-0 support | `test/registered/unit/function_call/test_qwen4_detector.py`, `python/sglang/srt/function_call/qwen4_detector.py`, `test/registered/unit/entrypoints/openai/test_serving_chat.py` |

## 逐 PR diff 审计卡

### PR #54155 - [Perf] [Ascend] qwen4_exp: NPU QSA 1D index_select, fused hc_combine_and_normalize, PLE norm, and W4A8/QSA fixes

- 链接: https://github.com/sgl-project/sglang/pull/54155
- 状态/时间: open / 2026-11-30
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+1625/-83，可读补丁 2025 行。

- `python/sglang/srt/layers/hyperconnection.py` modified +385/-29 (414 lines); hunks: -1,3 +1,4; -27,6 +28,17; symbols: _is_npu_tensors, _PendingCombine, _npu_hc_combine_supports_norm, _npu_norm_supports_general_shapes
- `python/sglang/srt/models/qwen4_exp.py` modified +135/-38 (173 lines); hunks: -1,5 +1,6; -52,6 +53,8; symbols: __init__, forward, _short_conv, _compute_qsa_topk_indices
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +21/-8 (29 lines); hunks: -1647,15 +1647,28 @@ def _logical_to_physical(; symbols: _logical_to_physical
- `python/sglang/srt/models/qwen2_moe.py` modified +23/-2 (25 lines); hunks: -139,6 +139,14; -928,10 +936,18 @@ def forward(; symbols: forward
- `python/sglang/srt/layers/quantization/unquant.py` modified +9/-0 (9 lines); hunks: -1090,6 +1090,15 @@ def apply(; symbols: apply, embedding
- `test/registered/unit/npu/test_npu_qwen4_exp_opts.py` added +1005/-0 (1005 lines); hunks: -0,0 +1,1005; symbols: _clear_hyperconnection_caches, TestNPUQwen4ExpOpts, test_ple_grouped_norm_falls_back_when_sgl_kernel_npu_missing, test_ple_grouped_norm_general_shapes_dispatch_and_legacy_fallback
- `python/sglang/srt/mem_cache/qsa_kv_pool.py` modified +19/-3 (22 lines); hunks: -22,6 +22,9; -273,7 +276,10 @@ def set_qsa_key_state_buffer(; symbols: set_qsa_key_state_buffer, set_qsa_rope_position_buffer, get_qsa_rope_position_buffer, set_qsa_compressed_k_buffer
- `python/sglang/kernels/ops/mamba/qwen4_short_conv.py` modified +17/-3 (20 lines); hunks: -66,16 +66,16 @@ def can_fuse_qwen4_short_conv_state(; -92,6 +92,20 @@ def fused_qwen4_short_conv_state(; symbols: can_fuse_qwen4_short_conv_state, fused_qwen4_short_conv_state

```diff
diff -- python/sglang/srt/layers/hyperconnection.py
@@ -1,3 +1,4 @@
+import inspect
@@ -27,6 +28,17 @@
+def _is_npu_tensors(*tensors: torch.Tensor) -> bool:
+    if not tensors:
+        return False
+    dev = tensors[0].device
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -1,5 +1,6 @@
+import inspect
@@ -52,6 +53,8 @@
+    _is_npu_tensors,
+    _npu_norm_supports_general_shapes,
@@ -631,6 +634,33 @@ def __init__(
+        effective_group_size = (
diff -- python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
@@ -1647,15 +1647,28 @@ def _logical_to_physical(
```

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

### PR #55684 - [Feat] kv-cache: Add the fp4_e4m3_block16 KV cache for Qwen4 QSA

- 链接: https://github.com/sgl-project/sglang/pull/55684
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/Qwen/qwen4.jsx`；关联提交 `a793c21eefe7`
- 自动提取（不是人工审计）: GitHub files API，23 个文件，+1496/-101，可读补丁 2199 行。

- `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +13/-13 (26 lines); hunks: -275,7 +275,7 @@ export const config = {; -320,7 +320,7 @@ export const config = {
- `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +242/-15 (257 lines); hunks: -6,6 +6,9; -288,6 +291,8 @@ def _sparse_gqa_chunk_prefill(; symbols: _sparse_gqa_chunk_prefill, _pack_qsa_prefill_kv, pack_qsa_prefill_kv
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +183/-39 (222 lines); hunks: -16,6 +16,7; -40,6 +41,7; symbols: _resolve_trtllm_sparse_decode, _native_fp4_sparse_decode, _resolve_fa3_sparse_decode, _supports_fused_kv_pool
- `python/sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py` modified +104/-1 (105 lines); hunks: -914,6 +914,102 @@ def compute_cell_size(; -923,6 +1019,7 @@ def compute_cell_size(; symbols: compute_cell_size, FP4E4M3Block16KVCacheMethod, __init__, scale_buffer_view_dtype
- `python/sglang/srt/models/qwen4_exp.py` modified +40/-1 (41 lines); hunks: -17,7 +17,12; -114,6 +119,7; symbols: _HCNorms, _fused_kv_fp4_supported, _kv_fp4_round_trip, _has_ple
- `python/sglang/srt/layers/attention/graph_utils.py` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ def attention_input_scope(; -150,6 +151,7 @@ def _new_attention_output(; symbols: attention_input_scope, _new_attention_output
- `python/sglang/kernels/ops/quantization/fp4_compressed_kv.py` added +205/-0 (205 lines); hunks: -0,0 +1,205; symbols: fp4_quant_blocks, _store_fp4_row, _store_compressed_kv_fp4_kernel, _check_store
- `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` modified +89/-0 (89 lines); hunks: -17,6 +17,28; -69,6 +91,7 @@ def _qwen4_exp_overrides(server_args: Any, hf_config: Any) ->...; symbols: _checkpoint_kv_cache_quant_algo, _dflash_draft_kind, _qwen4_exp_overrides

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -275,7 +275,7 @@ export const config = {
-      warn: "DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet in the published qwen4 image. The draft runs with a BF16 KV cache, so the target also use
+      warn: "DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet in the published qwen4 image. The draft runs with a BF16 KV cache; on Blackwell the targe
@@ -320,7 +320,7 @@ export const config = {
-      warn: "DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet in the published qwen4 image. The draft runs with a BF16 KV cache, so the target also use
+      warn: "DFlash2 needs the Qwen4 DFlash hidden-state capture change, which is not yet in the published qwen4 image. The draft runs with a BF16 KV cache; on Blackwell the targe
@@ -414,7 +414,7 @@ export const config = {
diff -- python/sglang/srt/layers/attention/qsa/sparse_attn.py
@@ -6,6 +6,9 @@
+from sglang.kernels.ops.quantization.fp4_compressed_kv import (
+    dequant_compressed_kv_fp4,
+)
@@ -288,6 +291,8 @@ def _sparse_gqa_chunk_prefill(
+    k_scales,
+    v_scales,
diff -- python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
@@ -16,6 +16,7 @@
```

### PR #58546 - [Doc] cookbook: Add the NVIDIA NVFP4 checkpoint to Qwen4-35B-A3B

- 链接: https://github.com/sgl-project/sglang/pull/58546
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`；关联提交 `dc5de9605c5b`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+538/-5，可读补丁 639 行。

- `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +516/-2 (518 lines); hunks: -36,9 +36,9 @@ export const config = {; -69,6 +69,7 @@ export const config = {
- `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +14/-3 (17 lines); hunks: -92,7 +92,7 @@ Set `SGLANG_PYTHON_DIR` to `sglang/python` and `KERNEL_PYTHON_...; -142,10 +142,15 @@ import { Playground } from "/src/snippets/_playground.jsx";
- `python/sglang/cli/_commands/nvidia--Qwen4-35B-A3B-NVFP4.json` added +8/-0 (8 lines); hunks: -0,0 +1,8

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -36,9 +36,9 @@ export const config = {
-  // NVFP4 and Zhenwu PPU recipes are Python-only (no published Docker image yet).
+  // Both NVFP4 exports and the Zhenwu PPU recipes are Python-only (no published Docker image yet).
-  runModes: (s) => s.quant === "nvfp4" || ["m890", "810e", "a5", "a3"].includes(s.hw)
+  runModes: (s) => ["nvfp4", "nvfp4-nvda"].includes(s.quant) || ["m890", "810e", "a5", "a3"].includes(s.hw)
@@ -69,6 +69,7 @@ export const config = {
+      { id: "nvfp4-nvda", label: "NVFP4 (NVIDIA)" },
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -92,7 +92,7 @@ Set `SGLANG_PYTHON_DIR` to `sglang/python` and `KERNEL_PYTHON_DIR` to `sgl-kerne
-Pick your hardware, checkpoint precision, and strategy to generate a single-node launch command. NVIDIA, AMD, and Zhenwu PPU recipes cover the BF16 and FP8 checkpoints (on PPU, FP
+Pick your hardware, checkpoint precision, and strategy to generate a single-node launch command. NVIDIA, AMD, and Zhenwu PPU recipes cover the BF16 and FP8 checkpoints (on PPU, FP
@@ -142,10 +142,15 @@ import { Playground } from "/src/snippets/_playground.jsx";
+    <tr>
+      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4">nvidia/Qwen4-35B-A3B-NVFP4</a></strong></td>
+      <td style={{padding: "9px 12px", textAlign: "right"}}>35B / ~3B</td>
diff -- python/sglang/cli/_commands/nvidia--Qwen4-35B-A3B-NVFP4.json
@@ -0,0 +1,8 @@
```

### PR #55182 - [Feat] model: Qwen4 day-0 support

- 链接: https://github.com/sgl-project/sglang/pull/55182
- 状态/时间: closed / 2026-12-17
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，109 个文件，+12791/-295，可读补丁 15262 行。

- `test/registered/unit/function_call/test_qwen4_detector.py` added +1451/-0 (1451 lines); hunks: -0,0 +1,1451; symbols: _tool, _call, _reject_constant, _arguments
- `python/sglang/srt/function_call/qwen4_detector.py` added +1114/-0 (1114 lines); hunks: -0,0 +1,1114; symbols: _Block, _resolve_local_ref, _named_types, _value_type
- `test/registered/unit/entrypoints/openai/test_serving_chat.py` modified +552/-0 (552 lines); hunks: -14,9 +14,11; -29,6 +31,8; symbols: test_bad_thinking_is_a_client_error, _qwen4_control_id, Qwen4TokenizerFake, encode
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` modified +357/-79 (436 lines); hunks: -16,6 +16,7; -38,6 +39,7; symbols: _resolve_trtllm_sparse_decode, _sm120_fp4_sparse_decode, _native_fp4_sparse_decode, _resolve_flydsl_sparse_decode
- `python/sglang/srt/layers/attention/qsa/sparse_attn.py` modified +242/-15 (257 lines); hunks: -6,6 +6,9; -288,6 +291,8 @@ def _sparse_gqa_chunk_prefill(; symbols: _sparse_gqa_chunk_prefill, _pack_qsa_prefill_kv, pack_qsa_prefill_kv
- `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +187/-24 (211 lines); hunks: -99,7 +99,7 @@ class ThinkingMode(str, Enum):; -125,6 +125,7 @@ class ThinkingMode(str, Enum):; symbols: ThinkingMode, _build_video_config, _qwen4_reasoning_effort
- `python/sglang/srt/layers/hyperconnection.py` modified +189/-1 (190 lines); hunks: -1,12 +1,14; -17,6 +19,56; symbols: _SM120Gate, tensor_split, _apply_sm120_gate, _PendingCombine
- `test/registered/unit/layers/moe/paged_experts/test_paged_experts.py` modified +144/-9 (153 lines); hunks: -1133,6 +1133,11 @@ def test_an_explicit_k_caps_at_construction_and_auto_does...; -1171,7 +1176,14 @@ def runner(backend):; symbols: test_an_explicit_k_caps_at_construction_and_auto_does_not, runner, TestCompat, _check

```diff
diff -- test/registered/unit/function_call/test_qwen4_detector.py
@@ -0,0 +1,1451 @@
+"""Qwen4Detector: the calls and text a client receives, non-streaming and at
+every way of chunking the same output."""
+import gc
+import json
+import sys
+import time
diff -- python/sglang/srt/function_call/qwen4_detector.py
@@ -0,0 +1,1114 @@
+import json
+import logging
+import re
+from functools import lru_cache
+from typing import Any, Collection, Literal, NamedTuple, Optional, Tuple, Union
+from jsonschema import Draft202012Validator
diff -- test/registered/unit/entrypoints/openai/test_serving_chat.py
@@ -14,9 +14,11 @@
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
