# SGLang Mistral Large 4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json` | 未匹配到收录的 PR |
| `python/sglang/srt/models/mistral_large_4.py` | [#47271](https://github.com/sgl-project/sglang/pull/47271) |

## PR 覆盖总览

- Git 时间线核对至 [cb342085b159](https://github.com/sgl-project/sglang/commit/cb342085b159fc20efd112958d7a9728c3c84db2)（2026-12-08）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-29 | [#47212](https://github.com/sgl-project/sglang/pull/47212) | merged | [Doc] cookbook: Add a new cookbook page (WIP) | `docs/src/snippets/configs/mistralai/mistral-large-4.jsx`, `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` |
| 2026-12-07 | [#47271](https://github.com/sgl-project/sglang/pull/47271) | merged | [Feat] Mistral-Large-4: add model support | `python/sglang/srt/models/mistral_large_4.py` |

## 逐 PR diff 审计卡

### PR #47212 - [Doc] cookbook: Add a new cookbook page (WIP)

- 状态/时间: merged / 2026-10-29T13:42:13Z

十月的 cookbook 在模型实现开发期间发布了镜像和部署命令。启动配置和成绩表按硬件、权重精度、吞吐或低延迟策略、节点数选择记录。GB300 的单机低延迟案例在四张卡上运行 NVFP4，静态显存比例为 0.85，并发请求上限为 64，使用权重自带的草稿头。

```text
--speculative-algorithm DSPARK
```

引用数值时应核对该组合的验证标记及成绩表。B300 FP8 和 GB300 NVFP4 的速度测试采用 1,024 输入和 512 输出 token。两节点 H200 配方把 PP 层数分为 35/37，目的是让 KV 提供层及使用层留在同一个 stage，这一组合在原表上标为未验证。已审阅模型文档、两份配置表、导航及 playground 注册。[完整 diff，共 939 行，六个文件，+887/−1](https://github.com/sgl-project/sglang/pull/47212/files) · [上游成绩表](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx)。

### PR #47271 - [Feat] Mistral-Large-4: add model support

- 状态/时间: merged / 2026-12-07T14:36:49Z

该模型采用 Pixtral 视觉模块、稀疏 MLA 和内置 DSpark 草稿头。SGLang 需要识别 Mistral 原生 consolidated 权重分片，并保证每个共享 latent KV 行只有一个写入者。第 35 层向第 39 至 71 层之间每隔四层的九个使用层提供 KV。使用层计算自己的 query，再读取提供层的行。本地占位张量不能覆盖这一行。显存预算和实际分配共用同一组逐层标志。

```python
if self.save_kv_cache:
    latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
```

审阅范围包括原生权重及 tokenizer 选择、Pixtral 处理器、目标与草稿权重加载、DSA、KV 池容量、后端限制及相关测试。验收时应对比冷启动和前缀命中的答案；划分 PP 时要把提供层和使用层放在同一阶段。上游 NVFP4 TP4、BF16 KV 的两轮完整 GSM8K 准确率为 96.89% 和 97.04%。该 PR 将 AMD 整模运行和 Mistral 共享 KV 的 FP8-KV ragged prefill 列为待验证项。[完整 diff，共 6,219 行，66 个文件，+3,867/−267](https://github.com/sgl-project/sglang/pull/47271/files) · [注意力与加载实现](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/models/mistral_large_4.py) · [上游测试条件](https://github.com/sgl-project/sglang/pull/47271)。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
