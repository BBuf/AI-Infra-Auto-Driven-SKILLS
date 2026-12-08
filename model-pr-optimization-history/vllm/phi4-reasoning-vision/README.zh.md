# vLLM Phi-4-reasoning-vision-15B 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `vllm/model_executor/models/phi4siglip.py` | [#38306](https://github.com/vllm-project/vllm/pull/38306), [#69223](https://github.com/vllm-project/vllm/pull/69223) |

## PR 覆盖总览

- Git 时间线核对至 [b57e6c4dfb6b](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9)（2026-12-08）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-04-03 | [#38306](https://github.com/vllm-project/vllm/pull/38306) | merged | [Model] Add Phi4ForCausalLMV for microsoft/Phi-4-reasoning-vision-15B | `vllm/model_executor/models/phi4siglip.py`, `tests/models/multimodal/generation/test_phi4siglip.py` |
| 2026-12-07 | [#69223](https://github.com/vllm-project/vllm/pull/69223) | merged | [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision | `vllm/model_executor/models/phi4siglip.py` |

## 逐 PR diff 审计卡

### PR #38306 - [Model] Add Phi4ForCausalLMV for microsoft/Phi-4-reasoning-vision-15B

- 状态/时间: merged / 2026-04-03T04:14:58Z

Reasoning-Vision 检查点要将 SigLIP2 图像特征投影后插入语言模型的图像 token 位置。新类在注册表中声明 Phi4ForCausalLMV，复用 LFM2 的 SigLIP2 组件，并提供独立处理器和构造测试输入的接口。应使用这个检查点对齐图像特征与文本输出。

`class Phi4ForCausalLMV(nn.Module, SupportsMultiModal, SupportsPP):` · [改动源码: `vllm/model_executor/models/phi4siglip.py`](https://github.com/vllm-project/vllm/blob/2ad7c0335f3a3a7e726d0431bb2c26401c9a6b40/vllm/model_executor/models/phi4siglip.py) · [完整补丁 666 行，5 个文件，+622/−1](https://github.com/vllm-project/vllm/pull/38306/files)

### PR #69223 - [MM][CG] Add encoder CUDA graph support for Phi-4-reasoning-vision

- 状态/时间: merged / 2026-12-07T07:36:37Z

Phi4ForCausalLMV 新增视觉编码器图捕获预算与逐项规格，捕获前组装图像输入，并保留 eager 对照实现。底层 SigLIP2 编码器也用于 LFM2。验证时分别比较单图、多图的 replay 与 eager 嵌入；此处覆盖范围限于编码器。

`def test_phi4siglip_encoder_cudagraph(dist_init, tmp_path):` · [改动源码: `tests/models/multimodal/generation/test_vit_cudagraph.py`](https://github.com/vllm-project/vllm/blob/41b506ea7a163f15621f5fa62463bb07580064ef/tests/models/multimodal/generation/test_vit_cudagraph.py) · [完整补丁 1,126 行，5 个文件，+772/−75](https://github.com/vllm-project/vllm/pull/69223/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
