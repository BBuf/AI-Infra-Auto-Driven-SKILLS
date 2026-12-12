# vLLM Qwen4-35B-A3B release and serving protocols 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | [#71737](https://github.com/vllm-project/vllm/pull/71737), [#71741](https://github.com/vllm-project/vllm/pull/71741), [#71760](https://github.com/vllm-project/vllm/pull/71760), [#72007](https://github.com/vllm-project/vllm/pull/72007), [#72211](https://github.com/vllm-project/vllm/pull/72211), [#72610](https://github.com/vllm-project/vllm/pull/72610) |
| `tests/renderers/test_qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/parser/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/renderers/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |

## PR 覆盖总览

- Git 时间线核对至 [5f121cffb499](https://github.com/vllm-project/vllm/commit/5f121cffb49909094ea8bc34ed6523656296afb0)（2026-12-12）
- git 追溯 PR 数: 7
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 7
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#71737](https://github.com/vllm-project/vllm/pull/71737) | merged | [Recipe] Add Qwen4-35B-A3B | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71741](https://github.com/vllm-project/vllm/pull/71741) | merged | [Recipe] Enable Qwen4-35B-A3B FP8 on M890 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71760](https://github.com/vllm-project/vllm/pull/71760) | merged | [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10) | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71659](https://github.com/vllm-project/vllm/pull/71659) | merged | [Model] Add Qwen4 MoE | `tests/renderers/test_qwen4.py`, `vllm/renderers/qwen4.py`, `vllm/parser/qwen4.py` |
| 2026-12-05 | [#72007](https://github.com/vllm-project/vllm/pull/72007) | merged | [Recipe] Qwen4-35B-A3B: verify B200 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-06 | [#72211](https://github.com/vllm-project/vllm/pull/72211) | merged | [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-08 | [#72610](https://github.com/vllm-project/vllm/pull/72610) | merged | [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |

## 逐 PR diff 审计卡

### PR #71737 - [Recipe] Add Qwen4-35B-A3B

- 状态/时间: merged / 2026-12-04T02:14:28Z

首版多模态 MoE 配方区分 BF16、FP8、不同硬件镜像以及服务策略。复现时使用对应检查点与生成的命令，并先核对设备状态，确认前缀缓存及推测解码在所选设备上是否有验证记录。

`model_id: "Qwen/Qwen4-35B-A3B"` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/67664d0bfc43b25ecfbd446447b65b00a7998f42/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 258 行，1 个文件，+252/−0](https://github.com/vllm-project/vllm/pull/71737/files)

### PR #71741 - [Recipe] Enable Qwen4-35B-A3B FP8 on M890

- 状态/时间: merged / 2026-12-04T03:05:00Z

FP8 配方把 M890 纳入可选范围并给出 SAIL 专用 Qwen4 镜像，硬件说明记录的是 M890 TP1。验证时一起检查镜像、精度和平台，该记录不能外推到 810E FP8。

`supported_hardware: [h100, h200, b200, gb200, b300, gb300, rtx_pro_6000, mi350x, mi355x, m890]` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/4e6372f45e16c09a908ebdd089106597b6fa3b5b/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 40 行，1 个文件，+12/−3](https://github.com/vllm-project/vllm/pull/71741/files)

### PR #71760 - [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10)

- 状态/时间: merged / 2026-12-04T16:10:52Z

新增单机 GB10 配方。原版 Qwen4 镜像在这里显式选择 FP8 K/V，并为主机与 GPU 共享内存留出余量。应核查提示长度、分配和实际 cache 类型；后续 nightly 配方变更了这一选择。

`dgx_spark_gb10: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/2d97547718d5fd98d2cde463ae3ae59f71824333/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 73 行，1 个文件，+25/−2](https://github.com/vllm-project/vllm/pull/71760/files)

### PR #71659 - [Model] Add Qwen4 MoE

- 状态/时间: merged / 2026-12-04T17:23:16Z

公开 Qwen4 MoE 支持涉及配置、混合 GDN/QSA、MTP 及前端渲染解析。Python 解析器要求工具调用控制 token 先打开调用，普通正文中的函数头保持文本。渲染与解析测试覆盖这一边界；复现时应分别核对配置、注意力参考值及两种前端。

`del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]` · [改动源码: `vllm/parser/qwen4.py`](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/parser/qwen4.py) · [完整补丁 9,917 行，95 个文件，+5437/−836](https://github.com/vllm-project/vllm/pull/71659/files)

### PR #72007 - [Recipe] Qwen4-35B-A3B: verify B200

- 状态/时间: merged / 2026-12-05T11:01:21Z

发布配方新增 B200 的上游已验证记录。该修改落在设备状态表；本地若要给出实测结论，需要固定配方版本在 B200 上启动并检查模型输出。

`b200: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/68a112a427a1fce0dfd9448b6ace7e43ba76e5d2/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 12 行，1 个文件，+1/−0](https://github.com/vllm-project/vllm/pull/72007/files)

### PR #72211 - [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000

- 状态/时间: merged / 2026-12-06T13:16:57Z

Qwen4 配方把 RTX PRO 6000 从支持更新为上游已验证。应按该显卡配方和对应检查点复现，再判断其他卡型或精度是否适用；本次差异仅更新 YAML 验证记录。

`rtx_pro_6000: verified` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/0193fcf33869ab5d92455edf2eabe75e96cd6d77/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 13 行，1 个文件，+1/−1](https://github.com/vllm-project/vllm/pull/72211/files)

### PR #72610 - [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark

- 状态/时间: merged / 2026-12-08T02:30:58Z

发布时 vLLM 0.36.0 尚未推出。配方改用 nightly wheel，并把 GB10 的 NVFP4 K/V 命令指向 nightly 容器；较早的专用镜像缺少 SM121 的 NVFP4 QSA，仍需 FP8。验证时同时记录镜像、SM 与实际 KV 类型。

`nightly_required: true` · [改动源码: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/c8fb7d12fc9b764cd1df72858e9a6063e9390bca/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [完整补丁 131 行，1 个文件，+48/−10](https://github.com/vllm-project/vllm/pull/72610/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
