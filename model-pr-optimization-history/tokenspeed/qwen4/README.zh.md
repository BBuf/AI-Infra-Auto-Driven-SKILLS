# TokenSpeed Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/recipes/qwen4.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) |
| `test/runtime/test_qwen4_moe.py` | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |

## PR 覆盖总览

- Git 时间线核对至 [8573652c428e](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c)（2026-12-08）
- git 追溯 PR 数: 3
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 3
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) | merged | feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints | `test/runtime/test_qwen4_moe.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/mha.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/qwen4.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/qwen4.md` |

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
