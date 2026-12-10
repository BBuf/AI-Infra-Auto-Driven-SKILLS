# SGLang Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

[H200 实测示例](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md)用正式发布的 FP8 权重，对照了 prefill 和 decode 阶段的 PLE 短卷积调用。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55206](https://github.com/sgl-project/sglang/pull/55206), [#55211](https://github.com/sgl-project/sglang/pull/55211), [#55222](https://github.com/sgl-project/sglang/pull/55222) |
| `docs/src/snippets/configs/Qwen/qwen4.jsx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55222](https://github.com/sgl-project/sglang/pull/55222) |
| `python/sglang/srt/function_call/qwen4_detector.py` | [#55676](https://github.com/sgl-project/sglang/pull/55676) |
| `test/registered/unit/configs/test_qwen4_config.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `test/registered/unit/parser/test_qwen4_content_format.py` | [#55675](https://github.com/sgl-project/sglang/pull/55675) |

## PR 覆盖总览

- Git 时间线核对至 [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c)（2026-12-08）
- git 追溯 PR 数: 8
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 8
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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
