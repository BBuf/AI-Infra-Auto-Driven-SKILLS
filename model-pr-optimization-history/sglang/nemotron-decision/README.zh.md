# SGLang Nemotron 3.5 Decision 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/NVIDIA/Nemotron3.5-Decision.mdx` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `docs/src/snippets/configs/nvidia/nemotron-3.5-decision.jsx` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/cli/_commands/nvidia--NVIDIA-Nemotron-3.5-Decision-8B-BF16.json` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/srt/configs/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/srt/entrypoints/systemone/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `python/sglang/srt/models/nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364), [#56084](https://github.com/sgl-project/sglang/pull/56084) |
| `test/manual/prefill_only/test_nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |
| `test/registered/unit/managers/test_nemotron_decision_admission.py` | [#51364](https://github.com/sgl-project/sglang/pull/51364) |

## PR 覆盖总览

- Git 时间线核对至 [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c)（2026-12-08）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-07 | [#51364](https://github.com/sgl-project/sglang/pull/51364) | merged | [Feat] nemotron-decision: Add Nemotron Decision 8B support | `test/registered/unit/entrypoints/systemone/test_nemotron_decision.py`, `python/sglang/srt/entrypoints/systemone/nemotron_decision.py`, `python/sglang/srt/configs/nemotron_decision.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/nemotron_decision.py` |

## 逐 PR diff 审计卡

### PR #51364 - [Feat] nemotron-decision: Add Nemotron Decision 8B support

- 状态/时间: merged / 2026-12-07 09:04:47 UTC
- 完整补丁涉及 34 个文件、3,996 行 diff（+3,279/−35）。沿 first-parent 可追到合入提交 `2a5c7a9c741a`。[PR 与作者验证记录](https://github.com/sgl-project/sglang/pull/51364) · [完整 diff](https://github.com/sgl-project/sglang/pull/51364/files)

Nemotron 3.5 Decision 8B 在提示末尾唯一的 mask 位置读取候选标签的概率。若套用聊天模板或因果注意力，读出位置看到的上下文就与训练时不同。`NemotronForDecision` 复用 Ministral3，将本分片的每层 attention 切换为 encoder-only，并用训练时的窗口长度做 query scaling。加载权重时把 `encoder.` 映射为 `model.`、`diffusion_head.` 映射为 `lm_head.`。合并 QKV 和 gate/up 投影后，每层仍使用 checkpoint 指定的 NVFP4 或 FP8 布局。[模型实现](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/nemotron_decision.py) · [Ministral3 attention](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/ministral3.py)

```python
layer.self_attn.attn.attn_type = AttentionType.ENCODER_ONLY
```

`/v1/systemone` 和 `/v1/decisions` 共用 checkpoint 编码器。它按模型 revision 加载 `decision_template.jinja` 和 `decision.json`，转义 JSON 数据里形似控制符的文本，插入配置指定的状态分隔符，并核对每个候选标签各占一个互不重复的 token。布尔题把训练时的 false/true 标签重排为接口要求的 yes/no。打分接口返回原始 token 对数概率，按题型校准后得到候选集合内的归一化概率。label mass 则保留这些标签在完整词表中的原始概率之和。对照两个接口时，应逐项核对提示 token、标签 ID、归一化概率和 label mass。[编码器](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/systemone/nemotron_decision.py) · [打分入口](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/openai/serving_decisions.py) · [System One 调用方](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/systemone/serving.py)

每道题需要在一次 prefill 中看完整个输入，因此模型配置会关闭分块 prefill 和 radix 缓存复用。自动估算显存且设备容量至少 60 GiB 时，默认 prefill 上限为 131,072 个 token。显存较小、容量未知或显式设置了静态显存比例时，默认值为 16,384。实际可用长度还受 checkpoint、服务配置和调度容量约束。这个版本会拒绝共享状态打包。`TokenizerManager` 在截断前检查输入，也检查直接传 embedding 和复用 session 的请求。[显存与预算](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/arg_groups/model_overrides/nemotron_decision.py) · [请求准入](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/managers/tokenizer_manager.py)

上游手动服务测试以 16,384 个 token 的上限启动，覆盖并发请求、多候选选项，以及拒绝非法请求后继续处理正常题目。单测分别核对校准概率和 label mass，加载器测试核对融合权重的 dtype 与打包后的宽度。PR 作者另行验证了特定配置能接收 131,072 个 token。在长上下文标记题上，模型和 Transformers 参考实现都只答中三个预期答案中的一个，因此这组数据仅能证明输入容量。[服务用例](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/manual/prefill_only/test_nemotron_decision.py) · [编码与校准测试](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/registered/unit/entrypoints/systemone/test_nemotron_decision.py) · [混合量化加载测试](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/test/registered/unit/model_loader/test_modelopt_loader.py)

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
