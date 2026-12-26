# SGLang Qwen3.8 模型 PR 优化历史

2026-08-23 的 SGLang head 没有独立的 `python/sglang/srt/models/qwen3_8*.py`。
公开的 `Qwen/Qwen3.8-27B` 使用 `model_type=qwen3_5` 的混合 GDN/GQA，loader
和 kernel 历史应查 `qwen35`。本 slug 只跟踪 Qwen3.8 cookbook / 部署面。
2.4T 的 `Qwen3.8-2.4T-A95B` 是另一条多机 MoE recipe，不要抄进单卡 27B
serving 方案。

2026-10-05 补充：Qwen3.8-Flash-Next 的实现文件是
`python/sglang/srt/models/qwen4_exp.py`（#37500），模型与 kernel PR 见
`qwen4-exp` slug；它的 cookbook 页面仍在本页跟踪。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` | [#34860](https://github.com/sgl-project/sglang/pull/34860), [#34863](https://github.com/sgl-project/sglang/pull/34863), [#35064](https://github.com/sgl-project/sglang/pull/35064), [#35065](https://github.com/sgl-project/sglang/pull/35065), [#35121](https://github.com/sgl-project/sglang/pull/35121), [#35663](https://github.com/sgl-project/sglang/pull/35663), [#35753](https://github.com/sgl-project/sglang/pull/35753), [#35767](https://github.com/sgl-project/sglang/pull/35767), [#35786](https://github.com/sgl-project/sglang/pull/35786), [#35825](https://github.com/sgl-project/sglang/pull/35825), [#36020](https://github.com/sgl-project/sglang/pull/36020), [#36496](https://github.com/sgl-project/sglang/pull/36496), ... (13 total) |
| `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` | [#36496](https://github.com/sgl-project/sglang/pull/36496), [#36499](https://github.com/sgl-project/sglang/pull/36499), [#37995](https://github.com/sgl-project/sglang/pull/37995), [#41046](https://github.com/sgl-project/sglang/pull/41046), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#43159](https://github.com/sgl-project/sglang/pull/43159), [#45245](https://github.com/sgl-project/sglang/pull/45245), [#47520](https://github.com/sgl-project/sglang/pull/47520), [#47560](https://github.com/sgl-project/sglang/pull/47560), [#47951](https://github.com/sgl-project/sglang/pull/47951), [#48432](https://github.com/sgl-project/sglang/pull/48432), [#48879](https://github.com/sgl-project/sglang/pull/48879), ... (15 total) |
| `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` | [#34587](https://github.com/sgl-project/sglang/pull/34587), [#34590](https://github.com/sgl-project/sglang/pull/34590), [#34601](https://github.com/sgl-project/sglang/pull/34601), [#34860](https://github.com/sgl-project/sglang/pull/34860), [#45594](https://github.com/sgl-project/sglang/pull/45594) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` | [#34836](https://github.com/sgl-project/sglang/pull/34836), [#45574](https://github.com/sgl-project/sglang/pull/45574) |
| `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` | [#34860](https://github.com/sgl-project/sglang/pull/34860), [#35064](https://github.com/sgl-project/sglang/pull/35064), [#36020](https://github.com/sgl-project/sglang/pull/36020), [#38611](https://github.com/sgl-project/sglang/pull/38611) |
| `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` | [#56171](https://github.com/sgl-project/sglang/pull/56171), [#56364](https://github.com/sgl-project/sglang/pull/56364) |
| `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` | [#43083](https://github.com/sgl-project/sglang/pull/43083), [#45039](https://github.com/sgl-project/sglang/pull/45039), [#56356](https://github.com/sgl-project/sglang/pull/56356), [#56672](https://github.com/sgl-project/sglang/pull/56672), [#57304](https://github.com/sgl-project/sglang/pull/57304), [#58241](https://github.com/sgl-project/sglang/pull/58241) |
| `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` | [#34863](https://github.com/sgl-project/sglang/pull/34863), [#35065](https://github.com/sgl-project/sglang/pull/35065), [#36020](https://github.com/sgl-project/sglang/pull/36020) |
| `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` | [#34860](https://github.com/sgl-project/sglang/pull/34860), [#34863](https://github.com/sgl-project/sglang/pull/34863), [#35065](https://github.com/sgl-project/sglang/pull/35065), [#35121](https://github.com/sgl-project/sglang/pull/35121), [#35663](https://github.com/sgl-project/sglang/pull/35663), [#35753](https://github.com/sgl-project/sglang/pull/35753), [#35786](https://github.com/sgl-project/sglang/pull/35786), [#35825](https://github.com/sgl-project/sglang/pull/35825), [#36020](https://github.com/sgl-project/sglang/pull/36020), [#38611](https://github.com/sgl-project/sglang/pull/38611) |
| `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx` | [#34587](https://github.com/sgl-project/sglang/pull/34587) |
| `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` | [#36496](https://github.com/sgl-project/sglang/pull/36496), [#37995](https://github.com/sgl-project/sglang/pull/37995), [#55406](https://github.com/sgl-project/sglang/pull/55406) |
| `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` | [#36496](https://github.com/sgl-project/sglang/pull/36496), [#36611](https://github.com/sgl-project/sglang/pull/36611), [#37995](https://github.com/sgl-project/sglang/pull/37995), [#41046](https://github.com/sgl-project/sglang/pull/41046), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#43159](https://github.com/sgl-project/sglang/pull/43159), [#45245](https://github.com/sgl-project/sglang/pull/45245), [#55406](https://github.com/sgl-project/sglang/pull/55406) |
| `docs/src/snippets/configs/Qwen/qwen3.8.jsx` | [#34587](https://github.com/sgl-project/sglang/pull/34587), [#34590](https://github.com/sgl-project/sglang/pull/34590), [#34601](https://github.com/sgl-project/sglang/pull/34601), [#45594](https://github.com/sgl-project/sglang/pull/45594) |
| `python/sglang/cli/_commands/Qwen--Qwen3.8-2.4T-A95B-FP8-MXFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/Qwen--Qwen3.8-27B-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/Qwen--Qwen3.8-27B.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/Qwen--Qwen3.8-Flash-Next-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/Qwen--Qwen3.8-Flash-Next.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--Qwen3.8-2.4T-A95B-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--Qwen3.8-27B-NVFP4-BF16-LMHead.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--Qwen3.8-27B-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--Qwen3.8-Flash-Next-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json` | [#55406](https://github.com/sgl-project/sglang/pull/55406) |
| `python/sglang/cli/_commands/nvidia--Qwen3.8-27B-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--Qwen3.8-Flash-Next-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/README.md` | [#56782](https://github.com/sgl-project/sglang/pull/56782) |
| `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py` | [#56782](https://github.com/sgl-project/sglang/pull/56782) |
| `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/kernel.py` | [#56782](https://github.com/sgl-project/sglang/pull/56782) |
| `rust/sglang-processor/src/render/models/qwen38.rs` | [#43689](https://github.com/sgl-project/sglang/pull/43689) |
| `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b-json-tool-calls.json` | 未匹配到收录的 PR |
| `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json` | [#43689](https://github.com/sgl-project/sglang/pull/43689) |
| `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json` | [#43689](https://github.com/sgl-project/sglang/pull/43689) |
| `rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json` | [#43689](https://github.com/sgl-project/sglang/pull/43689) |
| `rust/sglang-processor/tests/fixtures/parity/qwen3.8-flash-next.json` | [#43689](https://github.com/sgl-project/sglang/pull/43689) |
| `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` | [#35383](https://github.com/sgl-project/sglang/pull/35383), [#41899](https://github.com/sgl-project/sglang/pull/41899) |
| `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py` | [#36901](https://github.com/sgl-project/sglang/pull/36901) |
| `test/registered/amd/test_qwen38_moe_softmax_topk_gating.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 45
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 46
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-08-12 | [#34587](https://github.com/sgl-project/sglang/pull/34587) | merged | [Docs] Add Qwen3.8 cookbook | `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` |
| 2026-08-12 | [#34590](https://github.com/sgl-project/sglang/pull/34590) | merged | [Docs] Rename Qwen3.8-Max-DSpark to Qwen3.8-2.4T-A95B-DSpark | `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` |
| 2026-08-12 | [#34601](https://github.com/sgl-project/sglang/pull/34601) | merged | docs: update Qwen3.8 disaggregated serving configs | `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` |
| 2026-08-14 | [#34836](https://github.com/sgl-project/sglang/pull/34836) | merged | [NPU] [DOC] Add Qwen3.8-Max deployment tutorial on Ascend NPUs | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` |
| 2026-08-14 | [#34860](https://github.com/sgl-project/sglang/pull/34860) | merged | [Docs] Add Qwen3.8-27B cookbook page | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` |
| 2026-08-14 | [#34863](https://github.com/sgl-project/sglang/pull/34863) | merged | [Docs] Add GB300 cells and benchmarks for Qwen3.8-27B | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-17 | [#35064](https://github.com/sgl-project/sglang/pull/35064) | merged | docs: fix Qwen3.8-27B mamba ratio calculator for speculative decoding | `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-17 | [#35065](https://github.com/sgl-project/sglang/pull/35065) | merged | docs(cookbook): Qwen3.8-27B deployment grid rework | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-17 | [#35121](https://github.com/sgl-project/sglang/pull/35121) | merged | docs(cookbook): add Qwen3.8-27B DGX Spark configs | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-20 | [#35663](https://github.com/sgl-project/sglang/pull/35663) | merged | [docs] Add DFlash2 speculative cells to the Qwen3.8-27B cookbook | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-20 | [#35753](https://github.com/sgl-project/sglang/pull/35753) | merged | [docs] Tell Qwen3.8-27B DFLASH2 users to build from main | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-20 | [#35767](https://github.com/sgl-project/sglang/pull/35767) | merged | [docs] Point the Qwen3.8-27B DFLASH2 note back at the rolling dev image tag | `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-21 | [#35786](https://github.com/sgl-project/sglang/pull/35786) | merged | [docs] Retune the Qwen3.8-27B RTX 5090 DFLASH2 cells against 1cf2b8c | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-22 | [#35825](https://github.com/sgl-project/sglang/pull/35825) | merged | [docs] Re-measure the Qwen3.8-27B RTX 5090, RTX PRO 6000 and DGX Spark grids on 1cf2b8c | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-24 | [#35383](https://github.com/sgl-project/sglang/pull/35383) | merged | [AMD][CI] Add the Qwen3.8 MXFP4 MI35x nightly | `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` |
| 2026-08-24 | [#36020](https://github.com/sgl-project/sglang/pull/36020) | merged | [docs] Split the Qwen3.8-27B NVFP4 cells by lm_head precision | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` |
| 2026-08-26 | [#36496](https://github.com/sgl-project/sglang/pull/36496) | merged | Add Qwen3.8-Flash-Next cookbook | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-08-26 | [#36499](https://github.com/sgl-project/sglang/pull/36499) | merged | docs: point the Qwen3.8-Flash-Next cookbook at model support PR #36497 | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-08-27 | [#36611](https://github.com/sgl-project/sglang/pull/36611) | merged | docs(cookbook): fix Qwen3.8 Flash Next H200 MTP verify with BF16 SSM state | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` |
| 2026-09-07 | [#37995](https://github.com/sgl-project/sglang/pull/37995) | merged | docs(cookbook): Qwen3.8-Flash-Next NVFP4 recipes for DGX Spark (1x, 2x) and RTX PRO 6000 | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-09-08 | [#36497](https://github.com/sgl-project/sglang/pull/36497) | closed | Introduce Qwen 3.8 Flash Next | `python/sglang/srt/models/qwen4_exp.py`, `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`, `python/sglang/srt/layers/attention/qsa/qsa_indexer.py` |
| 2026-09-11 | [#38611](https://github.com/sgl-project/sglang/pull/38611) | merged | [docs] Add the NVIDIA NVFP4 export to the Qwen3.8-27B cookbook | `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` |
| 2026-09-24 | [#41046](https://github.com/sgl-project/sglang/pull/41046) | merged | [Docs] Enable Qwen3.8 Flash Next NVIDIA NVFP4 on B200/B300/GB300 | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-09-30 | [#36901](https://github.com/sgl-project/sglang/pull/36901) | merged | [AMD] Add Qwen3.8-Flash-Next-FP8 nightly validation | `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py` |
| 2026-10-08 | [#43159](https://github.com/sgl-project/sglang/pull/43159) | merged | docs(cookbook): add Qwen3.8 GB300 long-context recipe | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-10-09 | [#43083](https://github.com/sgl-project/sglang/pull/43083) | merged | [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1 | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-10-14 | [#43689](https://github.com/sgl-project/sglang/pull/43689) | merged | [Feat] sgl-router: Render Qwen3.8 (Max, 27B, Flash-Next) through sglang-processor | `rust/sglang-processor/src/render/models/qwen38.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json` |
| 2026-10-19 | [#45039](https://github.com/sgl-project/sglang/pull/45039) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.8-Flash-Next H200 (v0.5.22, TP2 points) | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` |
| 2026-10-19 | [#45245](https://github.com/sgl-project/sglang/pull/45245) | merged | [Doc] cookbook: Default Qwen3.8-Flash-Next datacenter recipes to FP8 KV cache and QSA indexer | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-10-21 | [#45574](https://github.com/sgl-project/sglang/pull/45574) | merged | [Doc] [NPU] docs: reference released Qwen3.8-Max W4A8 checkpoint in tutorial | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` |
| 2026-10-26 | [#41899](https://github.com/sgl-project/sglang/pull/41899) | merged | [Perf] [AMD] quark/Qwen3.8: Quantize the BF16 shared expert of Quark MXFP4 checkpoints to MXFP4 while loading for shared-expert fusion | `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py`, `python/sglang/srt/layers/quantization/quark/quark.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` |
| 2026-10-31 | [#47520](https://github.com/sgl-project/sglang/pull/47520) | merged | [Doc] [AMD] cookbook: Add Qwen3.8-Flash-Next MI355X AgentX recipe | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-10-31 | [#47560](https://github.com/sgl-project/sglang/pull/47560) | merged | [Doc] cookbook: Add Qwen3.8-Flash-Next B300 NVFP4 AgentX recipes | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-11-02 | [#47951](https://github.com/sgl-project/sglang/pull/47951) | merged | [Doc] [AMD] cookbook: Qwen3.8-Flash-Next MI355X, add the monokernel command for concurrency 1-8 | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-11-04 | [#48432](https://github.com/sgl-project/sglang/pull/48432) | merged | [Doc] [AMD] cookbook: Qwen3.8-Flash-Next MI355X, add the HiCache commands for concurrency 24-80 | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-11-09 | [#48879](https://github.com/sgl-project/sglang/pull/48879) | merged | [Doc] cookbook: Fix Qwen3.8-Flash-Next thinking-mode description | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-12-06 | [#55406](https://github.com/sgl-project/sglang/pull/55406) | merged | [Doc] [AMD] cookbook: Qwen3.8-Flash-Next, add the MXFP4 option on MI355X with the v1.0.0 image recipe | `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-12-07 | [#45594](https://github.com/sgl-project/sglang/pull/45594) | merged | [Doc] [NPU] cookbook: add A3 deployment scenario to Qwen3.8 | `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` |
| 2026-12-08 | [#56171](https://github.com/sgl-project/sglang/pull/56171) | merged | [Doc] [AMD] cookbook: Add single-GPU Qwen3.8-Flash-Next FP8 AgentX recipe on MI355X | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-12-08 | [#56356](https://github.com/sgl-project/sglang/pull/56356) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200) | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` |
| 2026-12-09 | [#56364](https://github.com/sgl-project/sglang/pull/56364) | merged | [Doc] cookbook: Restore the Qwen3.8-Flash-Next Mintlify preview | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` |
| 2026-12-09 | [#56672](https://github.com/sgl-project/sglang/pull/56672) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 H200 concurrency points, Muse Spark GB300 on main) | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` |
| 2026-12-11 | [#57304](https://github.com/sgl-project/sglang/pull/57304) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg) | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` |
| 2026-12-15 | [#58241](https://github.com/sgl-project/sglang/pull/58241) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 GB300 Dynamo, DSV4.1 B200/GB200 Dynamo, Muse Spark GB300 retune) | `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` |
| 2026-12-17 | [#58138](https://github.com/sgl-project/sglang/pull/58138) | merged | [Doc] cookbook: Recommend --enable-strict-thinking for Qwen3.8-Flash-Next coding agents | `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` |
| 2026-12-22 | [#56782](https://github.com/sgl-project/sglang/pull/56782) | merged | [Fix] [NVIDIA] qsa: Serve Qwen3.8 SM121 sparse decode at TP4/TP8 and past the KDA contract | `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/README.md`, `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py`, `python/sglang/kernels/ops/attention/__init__.py` |

## 逐 PR diff 审计卡

### PR #34587 - [Docs] Add Qwen3.8 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/34587
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；关联提交 `8e7c07fae734`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 9 个文件，+1305/-6，可读 patch 1368 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add Qwen3.8 cookbook」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`；技术摘要: 覆盖「[Docs] Add Qwen3.8 cookbook」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` added +939/-0 (939 lines); hunks: -0,0 +1,939；`docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23；`docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` added +315/-0 (315 lines); hunks: -0,0 +1,315。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8.jsx` added +939/-0 (939 lines); hunks: -0,0 +1,939
  - `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` added +315/-0 (315 lines); hunks: -0,0 +1,315
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8.jsx
@@ -0,0 +1,939 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// Qwen3.8-2.4T-A95B: 92 layers as 23 repeats of (3 x Gated DeltaNet -> MoE, then
+// 1 x Gated Attention -> MoE), so 69 linear-attention layers to 23 full-attention
+// ones; MoE with 512 experts, 10 routed + 1 shared active; 2.4T total / 95B
diff -- docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx
@@ -0,0 +1,23 @@
+// One entry per cell `match` tuple (same 5 keys as config cells). Every entry is
+// a bare match with no numbers, so the card shows "pending".
+export const benchmarks = [
+  { match: { hw: "h200", variant: "default", quant: "fp8", strategy: "balanced", nodes: "multi-4" } },
+  { match: { hw: "b200", variant: "default", quant: "fp8", strategy: "balanced", nodes: "multi-2" } },
+  { match: { hw: "b200", variant: "default", quant: "nvfp4", strategy: "balanced", nodes: "multi-2" } },
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx
@@ -0,0 +1,315 @@
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` added +939/-0; `docs/src/snippets/configs/Qwen/qwen3.8-benchmarks.jsx` added +23/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` added +315/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34590 - [Docs] Rename Qwen3.8-Max-DSpark to Qwen3.8-2.4T-A95B-DSpark

- 链接: https://github.com/sgl-project/sglang/pull/34590
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；关联提交 `d21eefc94ff8`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+7/-7，可读 patch 63 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Rename Qwen3.8-Max-DSpark to Qwen3.8-2.4T-A95B-DSpark」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`；技术摘要: 覆盖「[Docs] Rename Qwen3.8-Max-DSpark to Qwen3.8-2.4T-A95B-DSpark」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +5/-5 (10 lines); hunks: -215,7 +215,7 @@ export const config = {; -825,7 +825,7 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +2/-2 (4 lines); hunks: -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -295,7 +295,7 @@ We trained a **DSpark** draft model for Qwen3.8 with SpecFor...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +5/-5 (10 lines); hunks: -215,7 +215,7 @@ export const config = {; -825,7 +825,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +2/-2 (4 lines); hunks: -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -295,7 +295,7 @@ We trained a **DSpark** draft model for Qwen3.8 with SpecFor...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8.jsx
@@ -215,7 +215,7 @@ export const config = {
-                  "--speculative-draft-model-path RadixArk/Qwen3.8-Max-DSpark"],
+                  "--speculative-draft-model-path RadixArk/Qwen3.8-2.4T-A95B-DSpark"],
@@ -825,7 +825,7 @@ export const config = {
-        "--speculative-draft-model-path RadixArk/Qwen3.8-Max-DSpark",
+        "--speculative-draft-model-path RadixArk/Qwen3.8-2.4T-A95B-DSpark",
@@ -858,7 +858,7 @@ export const config = {
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx
@@ -95,7 +95,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-**Resources:** Each precision is its own repo — [BF16](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [FP8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8) · [NVFP4, NVIDIA B
+**Resources:** Each precision is its own repo — [BF16](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [FP8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8) · [NVFP4, NVIDIA B
@@ -295,7 +295,7 @@ We trained a **DSpark** draft model for Qwen3.8 with SpecForge. Turn it on with
+--speculative-draft-model-path RadixArk/Qwen3.8-2.4T-A95B-DSpark
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +5/-5; `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34601 - docs: update Qwen3.8 disaggregated serving configs

- 链接: https://github.com/sgl-project/sglang/pull/34601
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；关联提交 `e6250c7c70b0`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+15/-0，可读 patch 36 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: update Qwen3.8 disaggregated serving configs」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`；技术摘要: 覆盖「docs: update Qwen3.8 disaggregated serving configs」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +3/-0 (3 lines); hunks: -272,13 +272,16 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +12/-0 (12 lines); hunks: -179,6 +179,18 @@ Balanced and High Throughput share one shape and differ onl...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +3/-0 (3 lines); hunks: -272,13 +272,16 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +12/-0 (12 lines); hunks: -179,6 +179,18 @@ Balanced and High Throughput share one shape and differ onl...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8.jsx
@@ -272,13 +272,16 @@ export const config = {
+      // In PD mode, --policy is the prefill fallback; keep decode explicit.
+  --policy round_robin \\
+  --decode-policy round_robin \\
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx
@@ -179,6 +179,18 @@ Balanced and High Throughput share one shape and differ only in capacity. Low La
+### GB300 PD disaggregation layouts
+The PD role selector adds the role and transfer flags to the selected base recipe. It does not resize the prefill and decode workers. Use separate workers with the layouts below f
+| Checkpoint and operating point | Prefill workers | Decode worker | Capacity setting |
+|---|---|---|---|
+| FP8, high throughput | 2 × TP1 / PP16 | DP4-attention / TP4 / EP16, DeepEP v2 + EPLB | Keep frontend concurrency above the decode MRR so prefill remains queued |
+| NVFP4, high throughput | 2 × TP1 / PP6 | DP2-attention / TP4 / EP8, FlashInfer one-sided A2A | Prefill MRR 128 per worker; decode MRR 512; frontend concurrency 1536 |
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +3/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +12/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34836 - [NPU] [DOC] Add Qwen3.8-Max deployment tutorial on Ascend NPUs

- 链接: https://github.com/sgl-project/sglang/pull/34836
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`；关联提交 `fe0c18effd21`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+288/-1，可读 patch 297 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] [DOC] Add Qwen3.8-Max deployment tutorial on Ascend NPUs」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`；技术摘要: 覆盖「[NPU] [DOC] Add Qwen3.8-Max deployment tutorial on Ascend NPUs」；主要实现面是 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` added +286/-0 (286 lines); hunks: -0,0 +1,286。
- 代码 diff 细节:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` added +286/-0 (286 lines); hunks: -0,0 +1,286
- 关键代码摘录:

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx
@@ -0,0 +1,286 @@
+---
+title: "Qwen3.8-Max"
+metatags:
+  description: "Deploy Qwen3.8-Max model with SGLang on Ascend NPUs, including multi-node deployment mode."
+---
+## Introduction
```

- 已读文件:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` added +286/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/docs.json`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34860 - [Docs] Add Qwen3.8-27B cookbook page

- 链接: https://github.com/sgl-project/sglang/pull/34860
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `29c6be15a4ef`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+1203/-1，可读 patch 1228 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add Qwen3.8-27B cookbook page」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`；技术摘要: 覆盖「[Docs] Add Qwen3.8-27B cookbook page」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` added +435/-0 (435 lines); hunks: -0,0 +1,435；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` added +391/-0 (391 lines); hunks: -0,0 +1,391; symbols: GPUs，涉及 `GPUs`；`docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` added +359/-0 (359 lines); hunks: -0,0 +1,359；`docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` added +435/-0 (435 lines); hunks: -0,0 +1,435
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` added +391/-0 (391 lines); hunks: -0,0 +1,391; symbols: GPUs
  - `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` added +359/-0 (359 lines); hunks: -0,0 +1,359
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -0,0 +1,435 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// Qwen3.8-27B: DENSE hybrid Gated Delta Networks VISION-LANGUAGE model — a 27B
+// causal LM plus a vision encoder, served through SGLang's Qwen3-VL path
+// (Qwen3_5ForConditionalGeneration extends Qwen3VLForConditionalGeneration and
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -0,0 +1,391 @@
+---
+title: Qwen3.8-27B
+description: "Deploy Qwen3.8-27B with SGLang — dense hybrid GDN vision-language model with BF16/FP8/NVFP4 W4A4 checkpoints and in-checkpoint MTP, single-GPU on H200, RTX PRO 6000,
+tag: NEW
+---
+## Deployment
diff -- docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx
@@ -0,0 +1,359 @@
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` added +435/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` added +391/-0; `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` added +359/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/docs.json`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34863 - [Docs] Add GB300 cells and benchmarks for Qwen3.8-27B

- 链接: https://github.com/sgl-project/sglang/pull/34863
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `70e291b70f5a`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+227/-6，可读 patch 295 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add GB300 cells and benchmarks for Qwen3.8-27B」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[Docs] Add GB300 cells and benchmarks for Qwen3.8-27B」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +118/-3 (121 lines); hunks: -37,7 +37,7; -69,6 +69,7 @@ export const config = {；`docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` added +106/-0 (106 lines); hunks: -0,0 +1,106；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +3/-3 (6 lines); hunks: -161,9 +161,9 @@ checkpoint's calibration scales automatically.。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +118/-3 (121 lines); hunks: -37,7 +37,7; -69,6 +69,7 @@ export const config = {
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` added +106/-0 (106 lines); hunks: -0,0 +1,106
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +3/-3 (6 lines); hunks: -161,9 +161,9 @@ checkpoint's calibration scales automatically.
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -37,7 +37,7 @@
-  supportedHardware: ["h200", "rtx6000", "rtx5090", "dgx-spark"],
+  supportedHardware: ["h200", "rtx6000", "rtx5090", "dgx-spark", "gb300"],
@@ -69,6 +69,7 @@ export const config = {
+    { id: "high-throughput", label: "High-Throughput" },
@@ -130,6 +131,7 @@ export const config = {
+    gb300:   "lmsysorg/sglang:dev",
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx
@@ -0,0 +1,106 @@
+// Qwen3.8-27B per-cell benchmark numbers, keyed by the same `match` tuple as
+// qwen3.8-27b.jsx cells. See _deployment.jsx for the speed/accuracy schema.
+//
+// All six rows are ONE-BATCH measurements (sglang.bench_serving --flush-cache,
+// random dataset, ISL=1024 / OSL=1024, --random-range-ratio 1, request-rate inf,
+// max_concurrency 1/16/64, n=64/64/256 respectively) on a single GB300 GPU
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -161,9 +161,9 @@ checkpoint's calibration scales automatically.
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +118/-3; `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` added +106/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35064 - docs: fix Qwen3.8-27B mamba ratio calculator for speculative decoding

- 链接: https://github.com/sgl-project/sglang/pull/35064
- 状态/时间: merged / 2026-08-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`；关联提交 `07a28ec5cf3a`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+62/-21，可读 patch 137 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: fix Qwen3.8-27B mamba ratio calculator for speculative decoding」；模型线: Qwen3.8；类别: 缺陷修复；主要 diff: `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「docs: fix Qwen3.8-27B mamba ratio calculator for speculative decoding」；主要实现面是 `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +46/-15 (61 lines); hunks: -73,7 +73,7 @@ export const Qwen38MambaRatioCalculator = () => {; -115,21 +115,42 @@ export const Qwen38MambaRatioCalculator = () => {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6 (22 lines); hunks: -73,20 +73,30 @@ ratio = (S + D) x state_bytes / (L x kv_bytes_per_token)。
- 代码 diff 细节:
  - `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +46/-15 (61 lines); hunks: -73,7 +73,7 @@ export const Qwen38MambaRatioCalculator = () => {; -115,21 +115,42 @@ export const Qwen38MambaRatioCalculator = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6 (22 lines); hunks: -73,20 +73,30 @@ ratio = (S + D) x state_bytes / (L x kv_bytes_per_token)
- 关键代码摘录:

```diff
diff -- docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx
@@ -73,7 +73,7 @@ export const Qwen38MambaRatioCalculator = () => {
-  const derive = (flags) => {
+  const derive = (flags, env) => {
@@ -115,21 +115,42 @@ export const Qwen38MambaRatioCalculator = () => {
-    // S mirrors kv_cache_configurator._calculate_mamba_ratio (single GPU,
-    // overlap scheduler on): extra_buffer=5, extra_buffer_lazy=4,
-    // no_buffer=3, radix cache disabled=1.
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -73,20 +73,30 @@ ratio = (S + D) x state_bytes / (L x kv_bytes_per_token)
-  `extra_buffer_lazy=4`, `no_buffer=3`, disabled radix cache `=1`.
+  `extra_buffer_lazy=4`, `no_buffer=3`, disabled radix cache `=1`. For the two
+  `extra_buffer` strategies, `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` frees one
+  slot, and `extra_buffer` frees one more with the overlap scheduler off; the
+  calculator reads both knobs.
-  `--speculative-num-draft-tokens` (4 at the recommended EAGLE 3/1/4), 0 otherwise.
```

- 已读文件:
  - docs: `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +46/-15; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35065 - docs(cookbook): Qwen3.8-27B deployment grid rework

- 链接: https://github.com/sgl-project/sglang/pull/35065
- 状态/时间: merged / 2026-08-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `e03c53fc13ab`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+263/-174，可读 patch 672 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): Qwen3.8-27B deployment grid rework」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「docs(cookbook): Qwen3.8-27B deployment grid rework」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +212/-171 (383 lines); hunks: -1,38 +1,16; -49,32 +27,141 @@ export const config = {；`docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +12/-2 (14 lines); hunks: -1,5 +1,15；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +39/-1 (40 lines); hunks: -56,6 +56,14 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -188,7 +196,19 @@ checkpoint's calibration scales automatically.; symbols: GPUs，涉及 `GPUs`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +212/-171 (383 lines); hunks: -1,38 +1,16; -49,32 +27,141 @@ export const config = {
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +12/-2 (14 lines); hunks: -1,5 +1,15
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +39/-1 (40 lines); hunks: -56,6 +56,14 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -188,7 +196,19 @@ checkpoint's calibration scales automatically.; symbols: GPUs
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -1,38 +1,16 @@
-// Qwen3.8-27B: DENSE hybrid Gated Delta Networks VISION-LANGUAGE model — a 27B
-// causal LM plus a vision encoder, served through SGLang's Qwen3-VL path
-// (Qwen3_5ForConditionalGeneration extends Qwen3VLForConditionalGeneration and
-// is registered in the multimodal arch lists). 64 layers as 16 repeats of
-// 3 x (Gated DeltaNet -> FFN) then 1 x (Gated Attention -> FFN): 48
-// linear-attention layers to 16 full-attention. GDN runs 48 value heads and 16
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx
@@ -1,5 +1,15 @@
-// Qwen3.8-27B per-cell benchmark numbers, keyed by the same `match` tuple as
-// qwen3.8-27b.jsx cells. See _deployment.jsx for the speed/accuracy schema.
+// Qwen3.8-27B per-cell benchmark numbers. See _deployment.jsx for the
+// speed/accuracy schema.
+//
+// STRUCTURALLY UNMATCHED since the strategy->overlay migration: every entry
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -56,6 +56,14 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qwen38_mamba_ratio_ca
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +212/-171; `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +12/-2; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +39/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35121 - docs(cookbook): add Qwen3.8-27B DGX Spark configs

- 链接: https://github.com/sgl-project/sglang/pull/35121
- 状态/时间: merged / 2026-08-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `b956e916ae33`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+44/-21，可读 patch 134 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): add Qwen3.8-27B DGX Spark configs」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「docs(cookbook): add Qwen3.8-27B DGX Spark configs」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +28/-15 (43 lines); hunks: -338,8 +338,9 @@ export const config = {; -480,21 +481,30 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6 (22 lines); hunks: -59,7 +59,10 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -179,9 +182,17 @@ checkpoint's calibration scales automatically.。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +28/-15 (43 lines); hunks: -338,8 +338,9 @@ export const config = {; -480,21 +481,30 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6 (22 lines); hunks: -59,7 +59,10 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -179,9 +182,17 @@ checkpoint's calibration scales automatically.
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -338,8 +338,9 @@ export const config = {
-  // non-default overlay picks there are valid but unmeasured. DGX Spark stays
-  // unverified (SM121 / aarch64 unvalidated).
+  // non-default overlay picks there are valid but unmeasured. DGX Spark was
+  // measured across its whole overlay envelope too, but to a weaker standard
+  // (boot-and-serve only — see the cell block comment below).
@@ -480,21 +481,30 @@ export const config = {
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -59,7 +59,10 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qwen38_mamba_ratio_ca
-  ISL 8192 / OSL 1024, concurrency 1. The other platforms' recipes carry their
+  ISL 8192 / OSL 1024, concurrency 1. The DGX Spark cells cover that same full
+  combination set, but to a weaker standard: each was confirmed to **boot and
+  serve** at ISL 8192 / OSL 1024, concurrency 1, with no throughput or
+  acceptance-length numbers taken. The remaining platforms' recipes carry their
@@ -179,9 +182,17 @@ checkpoint's calibration scales automatically.
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +28/-15; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +16/-6
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35663 - [docs] Add DFlash2 speculative cells to the Qwen3.8-27B cookbook

- 链接: https://github.com/sgl-project/sglang/pull/35663
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `d9f6861359ce`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+79/-3，可读 patch 117 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Add DFlash2 speculative cells to the Qwen3.8-27B cookbook」；模型线: Qwen3.8；类别: 性能/后端优化；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[docs] Add DFlash2 speculative cells to the Qwen3.8-27B cookbook」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +48/-0 (48 lines); hunks: -116,6 +116,49 @@ export const config = {; -260,6 +303,11 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +31/-3 (34 lines); hunks: -59,8 +59,12 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -89,7 +93,8 @@ ratio = (S + D) x state_bytes / (L x kv_bytes_per_token); symbols: GPUs，涉及 `GPUs`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +48/-0 (48 lines); hunks: -116,6 +116,49 @@ export const config = {; -260,6 +303,11 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +31/-3 (34 lines); hunks: -59,8 +59,12 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qw...; -89,7 +93,8 @@ ratio = (S + D) x state_bytes / (L x kv_bytes_per_token); symbols: GPUs
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -116,6 +116,49 @@ export const config = {
+        {
+          id: "dflash", label: "DFLASH2",
+          // Trained block-diffusion draft, a separate checkpoint. The
+          // selector projects through the target lm_head — including
+          // quantized heads — so it runs on the NVFP4 checkpoint too.
+          // Validated on the SM120 pair (NVFP4 measured end to end; the
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -59,8 +59,12 @@ import { Qwen38MambaRatioCalculator } from "/src/snippets/_qwen38_mamba_ratio_ca
-  ISL 8192 / OSL 1024, concurrency 1. The DGX Spark cells cover that same full
-  combination set, but to a weaker standard: each was confirmed to **boot and
+  ISL 8192 / OSL 1024, concurrency 1 — for DFLASH2, to that full standard on
+  NVFP4, and to boot-and-serve on the RTX PRO 6000 BF16/FP8 cells. On the
+  remaining platforms the DFLASH2 pick is offered but not yet exercised, and
+  the composed command carries a `# DFLASH2 on this platform: final
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +48/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +31/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35753 - [docs] Tell Qwen3.8-27B DFLASH2 users to build from main

- 链接: https://github.com/sgl-project/sglang/pull/35753
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `1a138e13b936`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+122/-25，可读 patch 300 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Tell Qwen3.8-27B DFLASH2 users to build from main」；模型线: Qwen3.8；类别: 性能/后端优化；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[docs] Tell Qwen3.8-27B DFLASH2 users to build from main」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +35/-8 (43 lines); hunks: -122,17 +122,12 @@ export const config = {; -405,6 +400,10 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +45/-12 (57 lines); hunks: -20,6 +20,9 @@ For all methods and hardware platforms, see the [official SGLa...; -30,6 +33,10 @@ Then run the **Python** output of the command panel below in...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +35/-8 (43 lines); hunks: -122,17 +122,12 @@ export const config = {; -405,6 +400,10 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +45/-12 (57 lines); hunks: -20,6 +20,9 @@ For all methods and hardware platforms, see the [official SGLa...; -30,6 +33,10 @@ Then run the **Python** output of the command panel below in...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -122,17 +122,12 @@ export const config = {
-          // RTX PRO 6000 BF16/FP8 cells boot-and-serve). On the other
-          // platforms the pick is offered with the in-progress hint below
-          // — the recipe composes from validated cells but has not been
-          // exercised there yet.
+          // RTX PRO 6000 BF16/FP8 cells boot-and-serve). The platforms where
+          // it has not been exercised carry verificationStatus "in-progress"
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -20,6 +20,9 @@ For all methods and hardware platforms, see the [official SGLang installation gu
+# For the DFLASH2 cells only — DFlash2 selector support is newer than the
+# latest release, so install from source (Method 2) instead of the line above.
@@ -30,6 +33,10 @@ Then run the **Python** output of the command panel below in that environment.
+# For the DFLASH2 cells only — that tag predates DFlash2 selector support,
+# so pull a nightly built from main instead:
+# docker pull lmsysorg/sglang:dev-nightly-0820
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +35/-8; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +45/-12
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/scripts/check_cookbook_configs.mjs`, `docs/src/snippets/_deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35767 - [docs] Point the Qwen3.8-27B DFLASH2 note back at the rolling dev image tag

- 链接: https://github.com/sgl-project/sglang/pull/35767
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；关联提交 `14795dcb1afb`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Point the Qwen3.8-27B DFLASH2 note back at the rolling dev image tag」；模型线: Qwen3.8；类别: 性能/后端优化；主要 diff: `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[docs] Point the Qwen3.8-27B DFLASH2 note back at the rolling dev image tag」；主要实现面是 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +1/-1 (2 lines); hunks: -36,7 +36,7 @@ docker pull lmsysorg/sglang:qwen38-27b。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +1/-1 (2 lines); hunks: -36,7 +36,7 @@ docker pull lmsysorg/sglang:qwen38-27b
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -36,7 +36,7 @@ docker pull lmsysorg/sglang:qwen38-27b
-# docker pull lmsysorg/sglang:dev-nightly-0820
+# docker pull lmsysorg/sglang:dev
```

- 已读文件:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35786 - [docs] Retune the Qwen3.8-27B RTX 5090 DFLASH2 cells against 1cf2b8c

- 链接: https://github.com/sgl-project/sglang/pull/35786
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `3efa0574496b`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+71/-37，可读 patch 160 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Retune the Qwen3.8-27B RTX 5090 DFLASH2 cells against 1cf2b8c」；模型线: Qwen3.8；类别: 性能/后端优化；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[docs] Retune the Qwen3.8-27B RTX 5090 DFLASH2 cells against 1cf2b8c」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +39/-13 (52 lines); hunks: -128,10 +128,8 @@ export const config = {; -142,15 +140,19 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +32/-24 (56 lines); hunks: -22,7 +22,11 @@ pip install uv; -34,9 +38,11 @@ Then run the **Python** output of the command panel below in...; symbols: GPUs，涉及 `GPUs`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +39/-13 (52 lines); hunks: -128,10 +128,8 @@ export const config = {; -142,15 +140,19 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +32/-24 (56 lines); hunks: -22,7 +22,11 @@ pip install uv; -34,9 +38,11 @@ Then run the **Python** output of the command panel below in...; symbols: GPUs
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -128,10 +128,8 @@ export const config = {
-          // 5090: mem-fraction re-pins like DSPARK's, and fp32 additionally
-          // re-pins the ratio — the balanced L=9216 value leaves the state
-          // pool one slot short at every serviceable mem-fraction (see the
-          // DFlash2 bullet in Configuration Tips).
+          // fp32 is the one case that needs the balanced ratio overridden, so
+          // that family is stripped too and re-emitted below.
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -22,7 +22,11 @@ pip install uv
-# latest release, so install from source (Method 2) instead of the line above.
+# latest release, so build from the commit those cells were validated on
+# instead of the line above:
+# git clone https://github.com/sgl-project/sglang.git && cd sglang
+# git checkout 1cf2b8c54d81802abc15dcf23a29b9cc687bc01e   # PR #35496
+# uv pip install -e "python[all]"
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +39/-13; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +32/-24
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35825 - [docs] Re-measure the Qwen3.8-27B RTX 5090, RTX PRO 6000 and DGX Spark grids on 1cf2b8c

- 链接: https://github.com/sgl-project/sglang/pull/35825
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `4cb5aebfe08f`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+119/-150，可读 patch 408 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Re-measure the Qwen3.8-27B RTX 5090, RTX PRO 6000 and DGX Spark grids on 1cf2b8c」；模型线: Qwen3.8；类别: 文档/测试/CI；主要 diff: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`；技术摘要: 覆盖「[docs] Re-measure the Qwen3.8-27B RTX 5090, RTX PRO 6000 and DGX Spark grids on 1cf2b8c」；主要实现面是 `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +73/-73 (146 lines); hunks: -83,12 +83,14 @@ export const config = {; -107,13 +109,13 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +46/-77 (123 lines); hunks: -19,14 +19,10 @@ For all methods and hardware platforms, see the [official SG...; -36,13 +32,7 @@ Then run the **Python** output of the command panel below in...; symbols: GPUs，涉及 `GPUs`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +73/-73 (146 lines); hunks: -83,12 +83,14 @@ export const config = {; -107,13 +109,13 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +46/-77 (123 lines); hunks: -19,14 +19,10 @@ For all methods and hardware platforms, see the [official SG...; -36,13 +32,7 @@ Then run the **Python** output of the command panel below in...; symbols: GPUs
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -83,12 +83,14 @@ export const config = {
-            // Measured on the 5090: bf16 state serves at 0.92, fp32 needs
-            // 0.94 (an fp32 slot is 146.81 MiB vs bf16's 74.81).
+            // Measured on the 5090 at commit 1cf2b8c: fp32 serves at 0.94,
+            // bf16 at 0.93. bf16 moved UP from 0.92 with the dense-lm_head
+            // checkpoint -- the heavier weights need a larger static budget
+            // before the state pool fits.
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -19,14 +19,10 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-uv pip install --prerelease=allow sglang
-# For the DFLASH2 cells only — DFlash2 selector support is newer than the
-# latest release, so build from the commit those cells were validated on
-# instead of the line above:
-# git clone https://github.com/sgl-project/sglang.git && cd sglang
-# git checkout 1cf2b8c54d81802abc15dcf23a29b9cc687bc01e   # PR #35496
```

- 已读文件:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +73/-73; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +46/-77
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35383 - [AMD][CI] Add the Qwen3.8 MXFP4 MI35x nightly

- 链接: https://github.com/sgl-project/sglang/pull/35383
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py`；关联提交 `20064623ab46`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+368/-78，可读 patch 583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: TestQwen38Mxfp4MI35x, setUpClass, test_a_gsm8k_accuracy, test_b_serving_perf，涉及 `TestQwen38Mxfp4MI35x, setUpClass, test_a_gsm8k_accuracy`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: TestQwen38Mxfp4MI35x, setUpClass, test_a_gsm8k_accuracy, test_b_serving_perf
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py
@@ -0,0 +1,214 @@
+"""MI35x Qwen3.8-2.4T-A95B MXFP4 GSM8K accuracy + serving-perf test (8-GPU)
+Tests amd/Qwen3.8-2.4T-A95B-Quark-MXFP4, AMD's day-0 Quark quantization of
+Qwen/Qwen3.8-2.4T-A95B-FP8, on a single 8-GPU MI35x node.
+Qwen3.8 is a 2.4T-parameter / 95B-active hybrid MoE: 23 repeats of 3 x Gated
+DeltaNet -> MoE then 1 x Gated Attention -> MoE, 512 experts with 10 routed + 1
+shared active. It reuses the Qwen3.5 architecture -- the checkpoint reports
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` added +214/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py`, `test/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36020 - [docs] Split the Qwen3.8-27B NVFP4 cells by lm_head precision

- 链接: https://github.com/sgl-project/sglang/pull/36020
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `5030637c65ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+188/-30，可读 patch 359 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +162/-17 (179 lines); hunks: -44,7 +44,13 @@ export const config = {; -62,7 +68,7 @@ export const config = {；`docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -30,7 +30,7; -44,7 +44,7 @@ export const benchmarks = [；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +22/-9 (31 lines); hunks: -168,14 +168,25 @@ context from earlier messages.; -251,12 +262,14 @@ checkpoint's calibration scales automatically.; symbols: GPUs，涉及 `GPUs`；`docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +2/-2 (4 lines); hunks: -56,7 +56,7 @@ export const Qwen38MambaRatioCalculator = () => {; -99,7 +99,7 @@ export const Qwen38MambaRatioCalculator = () => {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +162/-17 (179 lines); hunks: -44,7 +44,13 @@ export const config = {; -62,7 +68,7 @@ export const config = {
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -30,7 +30,7; -44,7 +44,7 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +22/-9 (31 lines); hunks: -168,14 +168,25 @@ context from earlier messages.; -251,12 +262,14 @@ checkpoint's calibration scales automatically.; symbols: GPUs
  - `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +2/-2 (4 lines); hunks: -56,7 +56,7 @@ export const Qwen38MambaRatioCalculator = () => {; -99,7 +99,7 @@ export const Qwen38MambaRatioCalculator = () => {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -44,7 +44,13 @@ export const config = {
-      { id: "nvfp4", label: "NVFP4" },
+      // Two NVFP4 exports ship separately, differing only in the lm_head:
+      // one keeps it dense bf16, the other packs it to FP4. The bf16 head is
+      // ~1.7GB larger on disk (~3.2GB at runtime), so it is strictly the
+      // harder of the two to fit -- which is why the FP4-head cells reuse the
+      // BF16-head recipes verbatim.
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx
@@ -30,7 +30,7 @@
-    match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "balanced", nodes: "single" },
+    match: { hw: "gb300", variant: "default", quant: "nvfp4-fp4-head", strategy: "balanced", nodes: "single" },
@@ -44,7 +44,7 @@ export const benchmarks = [
-    match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "high-throughput", nodes: "single" },
+    match: { hw: "gb300", variant: "default", quant: "nvfp4-fp4-head", strategy: "high-throughput", nodes: "single" },
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -168,14 +168,25 @@ context from earlier messages.
-      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Qwen3.8-27B-NVFP4</td>
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +162/-17; `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx` modified +2/-2; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +22/-9; `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36496 - Add Qwen3.8-Flash-Next cookbook

- 链接: https://github.com/sgl-project/sglang/pull/36496
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `c7b5e76fa925`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1027/-10，可读 patch 1074 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` added +723/-0 (723 lines); hunks: -0,0 +1,723；`docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` added +72/-0 (72 lines); hunks: -0,0 +1,72；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` added +222/-0 (222 lines); hunks: -0,0 +1,222；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` added +723/-0 (723 lines); hunks: -0,0 +1,723
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` added +72/-0 (72 lines); hunks: -0,0 +1,72
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` added +222/-0 (222 lines); hunks: -0,0 +1,222
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx
@@ -0,0 +1,723 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// Qwen3.8-Flash-Next: 176B total params (51B of that is the N-gram embedding
+// table) with 6B active per token. Hybrid linear/full attention — 3 of every 4
+// layers are Gated DeltaNet, the 4th is global attention running Qwen Sparse
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx
@@ -0,0 +1,72 @@
+export const benchmarks = [
+  {
+    match: { hw: "h200", variant: "default", quant: "bf16", strategy: "low-latency", nodes: "single" },
+    sglang_version: "qwen4-main @ e17062a1d",
+    accuracy: { gsm8k_pct: 97.73, aime26_pct: 97.92 },
+  },
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -0,0 +1,222 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` added +723/-0; `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` added +72/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` added +222/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36499 - docs: point the Qwen3.8-Flash-Next cookbook at model support PR #36497

- 链接: https://github.com/sgl-project/sglang/pull/36499
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `8eaffdf382e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-3 (6 lines); hunks: -23,15 +23,15 @@ pip install -U uv。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-3 (6 lines); hunks: -23,15 +23,15 @@ pip install -U uv
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -23,15 +23,15 @@ pip install -U uv
-# https://github.com/sgl-project/sglang/pull/<PR-NUMBER>
+# https://github.com/sgl-project/sglang/pull/36497
-git fetch origin pull/<PR-NUMBER>/head && git checkout FETCH_HEAD
+git fetch origin pull/36497/head && git checkout FETCH_HEAD
-`<PR-NUMBER>` is a placeholder — substitute the number of the SGLang PR that adds Qwen3.8-Flash-Next model support. Once that PR is in a release, `uv pip install sglang` is enough
+Model support lands in [#36497](https://github.com/sgl-project/sglang/pull/36497). Once it is in a release, `uv pip install sglang` is enough and this whole step goes away.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36611 - docs(cookbook): fix Qwen3.8 Flash Next H200 MTP verify with BF16 SSM state

- 链接: https://github.com/sgl-project/sglang/pull/36611
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `536f570e6692`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +2/-0 (2 lines); hunks: -202,6 +202,7 @@ export const config = {; -443,6 +444,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +2/-0 (2 lines); hunks: -202,6 +202,7 @@ export const config = {; -443,6 +444,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx
@@ -202,6 +202,7 @@ export const config = {
+        "--linear-attn-verify-backend triton",
@@ -443,6 +444,7 @@ export const config = {
+        "--linear-attn-verify-backend triton",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +2/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37995 - docs(cookbook): Qwen3.8-Flash-Next NVFP4 recipes for DGX Spark (1x, 2x) and RTX PRO 6000

- 链接: https://github.com/sgl-project/sglang/pull/37995
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `f4b75b5c36ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+791/-13，可读 patch 912 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +562/-9 (571 lines); hunks: -7,29 +7,49; -39,8 +59,11 @@ export const config = {；`docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +181/-0 (181 lines); hunks: -65,6 +65,187 @@ export const benchmarks = [；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +48/-4 (52 lines); hunks: -40,13 +40,19 @@ Then run the **Python** output of the command panel below in...; -68,6 +74,39 @@ import { benchmarks } from "/src/snippets/configs/Qwen/qwen3....。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +562/-9 (571 lines); hunks: -7,29 +7,49; -39,8 +59,11 @@ export const config = {
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +181/-0 (181 lines); hunks: -65,6 +65,187 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +48/-4 (52 lines); hunks: -40,13 +40,19 @@ Then run the **Python** output of the command panel below in...; -68,6 +74,39 @@ import { benchmarks } from "/src/snippets/configs/Qwen/qwen3....
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx
@@ -7,29 +7,49 @@
-// Every recipe on this page is single-node: BF16 and FP8 run TP4 (so four GPUs
-// of an 8-GPU H200/B200/B300 host, or a whole 4-GPU GB300 node), NVFP4 runs on
-// a single GPU, and the AMD cells run TP8. That fits because 6B active params
-// keeps compute small and the N-gram table is the only large weight block.
+// Every datacenter recipe on this page is single-node: BF16 and FP8 run TP4 (so
+// four GPUs of an 8-GPU H200/B200/B300 host, or a whole 4-GPU GB300 node), NVFP4
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx
@@ -65,6 +65,187 @@ export const benchmarks = [
+  // 2x DGX Spark, TP=2, lmsysorg/sglang:qwen38flashnext (SGLang 593134d17a),
+  // 2026-09-04. GSM8K is the full 1,319-question set via the chat API (thinking
+  // off, greedy, 8192 max tokens) on lmsysorg/sglang:dev-qwen38-next-local
+  // (qwen4-main-squashed 4ccff141db). AIME26 and MMMU-Pro not run.
+  {
+    match: { hw: "dgx-spark", variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "multi-2" },
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -40,13 +40,19 @@ Then run the **Python** output of the command panel below in that environment.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +562/-9; `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +181/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +48/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36497 - Introduce Qwen 3.8 Flash Next

- 链接: https://github.com/sgl-project/sglang/pull/36497
- 状态/时间: closed / 2026-09-08
- 反查来源: 保留自原 history/skill 显式引用
- 自动提取（不是人工审计）: GitHub files API，115 个文件，+20609/-116，可读补丁 22023 行。

- `python/sglang/srt/models/qwen4_exp.py` added +2182/-0 (2182 lines); hunks: -0,0 +1,2182; symbols: _ple_table_is_fp8, _get_ple_forward_mode, _get_processed_token_count, _PLEBatch
- `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` added +1883/-0 (1883 lines); hunks: -0,0 +1,1883; symbols: _resolve_trtllm_sparse_decode, _resolve_flash_attn_varlen_func, flash_attn_varlen_func, QwenSparseAttnMetadata
- `python/sglang/srt/layers/attention/qsa/qsa_indexer.py` added +652/-0 (652 lines); hunks: -0,0 +1,652; symbols: _qsa_prefill_row_chunk_size, QSAIndexer, __init__, _validate_config
- `python/sglang/srt/models/qwen4_exp_ple_table.py` added +483/-0 (483 lines); hunks: -0,0 +1,483; symbols: PleFilePrefetcher, __init__, pages_for_rows, _advise
- `python/sglang/srt/layers/attention/qsa/sparse_attn.py` added +456/-0 (456 lines); hunks: -0,0 +1,456; symbols: _get_best_config, _sparse_gqa_prefill, sparse_gqa_fwd_interface_triton, _sparse_gqa_chunk_prefill
- `python/sglang/srt/layers/attention/qsa/mqa.py` added +422/-0 (422 lines); hunks: -0,0 +1,422; symbols: _validate_q, _validate_k, torch_qsa_mqa_prefill, _validate_decode_inputs
- `python/sglang/srt/layers/attention/qsa/dsa_indexer.py` added +369/-0 (369 lines); hunks: -0,0 +1,369; symbols: torch_dsa_weighted_mqa_logits, QwenDSAIndexer, __init__, project_qkw
- `python/sglang/srt/layers/attention/qsa/kernel.py` added +354/-0 (354 lines); hunks: -0,0 +1,354; symbols: average_pool_qsa_keys, qsa_fast_topk, _rerank_qsa_topk_candidates, torch_expand_qsa_block_indices

```diff
diff -- python/sglang/srt/models/qwen4_exp.py
@@ -0,0 +1,2182 @@
+"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""
+import math
+from contextlib import nullcontext
+from typing import Any, Iterable, Optional, Set, Tuple
+import msgspec
+import sympy
diff -- python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
@@ -0,0 +1,1883 @@
+"""Sparse-attention backend for Qwen4-Exp models with an indexer.
+The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
+linear-attention layers continue to use GDN.
+"""
+from __future__ import annotations
+import logging
diff -- python/sglang/srt/layers/attention/qsa/qsa_indexer.py
@@ -0,0 +1,652 @@
```

### PR #38611 - [docs] Add the NVIDIA NVFP4 export to the Qwen3.8-27B cookbook

- 链接: https://github.com/sgl-project/sglang/pull/38611
- 状态/时间: merged / 2026-09-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；关联提交 `df6424967ab8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+283/-96，可读 patch 601 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +203/-47 (250 lines); hunks: -28,10 +28,11 @@ export const config = {; -51,6 +52,15 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +73/-44 (117 lines); hunks: -19,9 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...; -31,7 +29,7 @@ Then run the **Python** output of the command panel below in t...；`docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +7/-5 (12 lines); hunks: -89,17 +89,19 @@ export const Qwen38MambaRatioCalculator = () => {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +203/-47 (250 lines); hunks: -28,10 +28,11 @@ export const config = {; -51,6 +52,15 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +73/-44 (117 lines); hunks: -19,9 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...; -31,7 +29,7 @@ Then run the **Python** output of the command panel below in t...
  - `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +7/-5 (12 lines); hunks: -89,17 +89,19 @@ export const Qwen38MambaRatioCalculator = () => {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx
@@ -28,10 +28,11 @@ export const config = {
-  // (sign-off recorded in the PR description). NVFP4: a no-op made visible
-  // (the checkpoint's `kv_cache_quant_algo: FP8` already resolved `auto` to
-  // fp8_e4m3). BF16/FP8: a real quality/capacity trade — halves
-  // kv_bytes_per_token but those checkpoints carry no fp8 KV calibration.
+  // (sign-off recorded in the PR description). The two RadixArk NVFP4 exports:
+  // a no-op made visible (their `kv_cache_quant_algo: FP8` already resolved
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx
@@ -19,9 +19,7 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-git clone https://github.com/sgl-project/sglang.git && cd sglang
-git checkout 1cf2b8c54d81802abc15dcf23a29b9cc687bc01e
-uv pip install --prerelease=allow -e "python[all]"
+uv pip install --prerelease=allow sglang
@@ -31,7 +29,7 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev-qwen38-27b-dflash2
diff -- docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx
@@ -89,17 +89,19 @@ export const Qwen38MambaRatioCalculator = () => {
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx` modified +203/-47; `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx` modified +73/-44; `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx` modified +7/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx`, `docs/src/snippets/_qwen38_mamba_ratio_calculator.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-27b.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41046 - [Docs] Enable Qwen3.8 Flash Next NVIDIA NVFP4 on B200/B300/GB300

- 链接: https://github.com/sgl-project/sglang/pull/41046
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `a1eb691ab51b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+120/-52，可读 patch 213 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +117/-3 (120 lines); hunks: -8,8 +8,9; -44,7 +45,7 @@ export const config = {；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-49 (52 lines); hunks: -10,59 +10,13 @@ tag: NEW。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +117/-3 (120 lines); hunks: -8,8 +8,9; -44,7 +45,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-49 (52 lines); hunks: -10,59 +10,13 @@ tag: NEW
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx
@@ -8,8 +8,9 @@
-// four GPUs of an 8-GPU H200/B200/B300 host, or a whole 4-GPU GB300 node), NVFP4
-// runs on a single GPU, and the AMD cells run TP8. That fits because 6B active
+// four GPUs of an 8-GPU H200/B200/B300 host, or a whole 4-GPU GB300 node).
+// Both RadixArk and NVIDIA NVFP4 recipes use TP1. The AMD cells run TP8.
+// That fits because 6B active
@@ -44,7 +45,7 @@ export const config = {
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -10,59 +10,13 @@ tag: NEW
-For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The two paths below match the **Python / Docker** toggle i
-<Tabs>
-<Tab title="Python (pip / uv)">
-Qwen3.8-Flash-Next support is not in a tagged release yet, so build the model-support PR rather than installing from PyPI:
+Use an SGLang build that includes Qwen3.8-Flash-Next support (v0.5.20 or later).
-pip install -U uv
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +117/-3; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +3/-49
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36901 - [AMD] Add Qwen3.8-Flash-Next-FP8 nightly validation

- 链接: https://github.com/sgl-project/sglang/pull/36901
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py`；关联提交 `b87a241a6f97`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+331/-0，可读 patch 353 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: TestQwen38FlashNextFP8AMD, _assert_multimodal_generation, test_gsm8k_accuracy，涉及 `TestQwen38FlashNextFP8AMD, _assert_multimodal_generation, test_gsm8k_accuracy`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py` added +229/-0 (229 lines); hunks: -0,0 +1,229; symbols: TestQwen38FlashNextFP8AMD, _assert_multimodal_generation, test_gsm8k_accuracy
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py
@@ -0,0 +1,229 @@
+"""AMD Qwen3.8-Flash-Next-FP8 graph-mode GSM8K accuracy test.
+The released FP8 checkpoint uses TP1 on gfx950 and TP2+EP2 on gfx942, where
+the 192 GiB device capacity cannot hold the target, MTP draft, and graph/KV
+state on one GPU. These nightly tests pin the checkpoint revision and exercise
+the same AITER-attention decode-graph path with EAGLE speculation on both
+architectures. SGLANG_USE_AITER=0 keeps direct AITER paged QSA disabled so the
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py` added +229/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/test_qwen38_flash_next_fp8_eval.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43159 - docs(cookbook): add Qwen3.8 GB300 long-context recipe

- 链接: https://github.com/sgl-project/sglang/pull/43159
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `2b94cb4eb5fb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+94/-5，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +52/-5 (57 lines)；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +42/-0 (42 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +52/-5 (57 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +42/-0 (42 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +52/-5; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +42/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43083 - [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/43083
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `1fc6b8962c02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+14703/-1042，可读 patch 5223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +1/-1 (2 lines); hunks: -812,7 +812,7 @@ export const config = {；`docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` added +1046/-0 (1046 lines); hunks: -0,0 +1,1046；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-43 (57 lines); hunks: -26,7 +26,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -69,6 +69,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +1/-1 (2 lines); hunks: -812,7 +812,7 @@ export const config = {
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` added +1046/-0 (1046 lines); hunks: -0,0 +1,1046
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-43 (57 lines); hunks: -26,7 +26,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -69,6 +69,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx
@@ -812,7 +812,7 @@ export const config = {
-      warn: "Long-context recipe: reserve 224 GiB of host RAM for HiCache, approximately 48 GiB for pinned PLE offload, and loading headroom. See [GB300 configuration notes](#23-g
+      warn: "Long-context recipe: reserve 224 GiB of host RAM for HiCache, approximately 48 GiB for pinned PLE offload, and loading headroom. See the [Agentic Long-Context Deploym
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx
@@ -0,0 +1,1046 @@
+// GENERATED by the sa-infx-cookbook sync scripts — do not edit by hand.
+// Launch commands mirrored from SemiAnalysis InferenceX AgentX submissions
+// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
+export const agentx = {
+ "model": "Qwen3.8-Flash-Next",
+ "generatedOn": "2026-10-08",
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -26,7 +26,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";
-<Deployment config={config} benchmarks={benchmarks} />
+<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />
@@ -69,6 +69,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +1/-1; `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` added +1046/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-43
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43689 - [Feat] sgl-router: Render Qwen3.8 (Max, 27B, Flash-Next) through sglang-processor

- 链接: https://github.com/sgl-project/sglang/pull/43689
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/qwen38.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-flash-next.json`；关联提交 `817781b8285e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+5695/-106，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/render/models/qwen38.rs` added +351/-0 (351 lines)；`rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json` added +1299/-0 (1299 lines)；`rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json` added +138/-0 (138 lines)；`rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json` added +138/-0 (138 lines)。
- 代码 diff 细节:
  - `rust/sglang-processor/src/render/models/qwen38.rs` added +351/-0 (351 lines)
  - `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json` added +1299/-0 (1299 lines)
  - `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json` added +138/-0 (138 lines)
  - `rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json` added +138/-0 (138 lines)
  - `rust/sglang-processor/tests/fixtures/parity/qwen3.8-flash-next.json` added +138/-0 (138 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/render/models/qwen38.rs` added +351/-0
  - tests: `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json` added +1299/-0; `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json` added +138/-0; `rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json` added +138/-0; `rust/sglang-processor/tests/fixtures/parity/qwen3.8-flash-next.json` added +138/-0
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/openai_parity/qwen3.8-27b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-2.4t-a95b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-27b.json`, `rust/sglang-processor/tests/fixtures/parity/qwen3.8-flash-next.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45039 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.8-Flash-Next H200 (v0.5.22, TP2 points)

- 链接: https://github.com/sgl-project/sglang/pull/45039
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；关联提交 `7b1710324c08`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+187/-63，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +187/-63 (250 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +187/-63 (250 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +187/-63
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45245 - [Doc] cookbook: Default Qwen3.8-Flash-Next datacenter recipes to FP8 KV cache and QSA indexer

- 链接: https://github.com/sgl-project/sglang/pull/45245
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`；关联提交 `28448a86d47e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+72/-21，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +71/-20 (91 lines)；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +71/-20 (91 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +71/-20; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45574 - [Doc] [NPU] docs: reference released Qwen3.8-Max W4A8 checkpoint in tutorial

- 链接: https://github.com/sgl-project/sglang/pull/45574
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`；关联提交 `fda84f80b7f9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+4/-3，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` modified +4/-3 (7 lines)。
- 代码 diff 细节:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` modified +4/-3 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx` modified +4/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8_max.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41899 - [Perf] [AMD] quark/Qwen3.8: Quantize the BF16 shared expert of Quark MXFP4 checkpoints to MXFP4 while loading for shared-expert fusion

- 链接: https://github.com/sgl-project/sglang/pull/41899
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py`；关联提交 `0cd2a63b3634`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+1470/-19，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` modified +103/-6 (109 lines)；`python/sglang/srt/layers/quantization/quark/quark.py` modified +211/-7 (218 lines)；`python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +81/-0 (81 lines)；`python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py` modified +52/-0 (52 lines)。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` modified +103/-6 (109 lines)
  - `python/sglang/srt/layers/quantization/quark/quark.py` modified +211/-7 (218 lines)
  - `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +81/-0 (81 lines)
  - `python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py` modified +52/-0 (52 lines)
  - `python/sglang/srt/arg_groups/fields/exec_.py` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py` modified +103/-6
  - runtime: `python/sglang/srt/layers/quantization/quark/quark.py` modified +211/-7; `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +81/-0; `python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4_moe.py` modified +52/-0; `python/sglang/srt/arg_groups/fields/exec_.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/accuracy/mi35x/test_qwen38_mxfp4_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47520 - [Doc] [AMD] cookbook: Add Qwen3.8-Flash-Next MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/47520
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `1f152be6c5e1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+46/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +46/-0 (46 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +46/-0 (46 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +46/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47560 - [Doc] cookbook: Add Qwen3.8-Flash-Next B300 NVFP4 AgentX recipes

- 链接: https://github.com/sgl-project/sglang/pull/47560
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `26452a6cfa87`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+437/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +6/-1 (7 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +6/-1 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +6/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47951 - [Doc] [AMD] cookbook: Qwen3.8-Flash-Next MI355X, add the monokernel command for concurrency 1-8

- 链接: https://github.com/sgl-project/sglang/pull/47951
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `251eb36da0b7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+40/-5，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +40/-5 (45 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +40/-5 (45 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +40/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48432 - [Doc] [AMD] cookbook: Qwen3.8-Flash-Next MI355X, add the HiCache commands for concurrency 24-80

- 链接: https://github.com/sgl-project/sglang/pull/48432
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `c67efab427ac`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+140/-5，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +140/-5 (145 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +140/-5 (145 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +140/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #48879 - [Doc] cookbook: Fix Qwen3.8-Flash-Next thinking-mode description

- 链接: https://github.com/sgl-project/sglang/pull/48879
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `76dafba55a5e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+14/-8，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-8 (22 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-8 (22 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +14/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55406 - [Doc] [AMD] cookbook: Qwen3.8-Flash-Next, add the MXFP4 option on MI355X with the v1.0.0 image recipe

- 链接: https://github.com/sgl-project/sglang/pull/55406
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx`, `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx`, `python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json`；关联提交 `67897c4f828e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+175/-61，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +137/-4 (141 lines)；`docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +2/-0 (2 lines)；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +32/-57 (89 lines)；`python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json` added +4/-0 (4 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +137/-4 (141 lines)
  - `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +2/-0 (2 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +32/-57 (89 lines)
  - `python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json` added +4/-0 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` modified +137/-4; `docs/src/snippets/configs/Qwen/qwen3.8-flash-next-benchmarks.jsx` modified +2/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +32/-57
  - runtime: `python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json` added +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/amd--Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45594 - [Doc] [NPU] cookbook: add A3 deployment scenario to Qwen3.8

- 链接: https://github.com/sgl-project/sglang/pull/45594
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`, `docs/src/snippets/configs/Qwen/qwen3.8.jsx`；关联提交 `e01dffb63324`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+139/-26，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +112/-24 (136 lines)；`docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +26/-1 (27 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +112/-24 (136 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +26/-1 (27 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/Qwen/qwen3.8.jsx` modified +112/-24; `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx` modified +26/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/Qwen/qwen3.8.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56171 - [Doc] [AMD] cookbook: Add single-GPU Qwen3.8-Flash-Next FP8 AgentX recipe on MI355X

- 链接: https://github.com/sgl-project/sglang/pull/56171
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`, `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx`；关联提交 `83f2bd6a5428`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+265/-185，可读 patch 469 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` added +242/-0 (242 lines); hunks: -0,0 +1,242；`docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +23/-185 (208 lines); hunks: -71,202 +71,40 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` added +242/-0 (242 lines); hunks: -0,0 +1,242
  - `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +23/-185 (208 lines); hunks: -71,202 +71,40 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx
@@ -0,0 +1,242 @@
+const checkpoint = "Qwen/Qwen3.8-Flash-Next-FP8";
+const configKey = "qwen3.8next-fp8-mi355x-sglang-agentic-mtp";
+const mxfp4Checkpoint = "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8";
+const mxfp4ConfigKey = "qwen3.8next-fp4-mi355x-sglang-agentic-mtp";
+const hiCache = {
+  "--enable-hierarchical-cache": [],
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -71,202 +71,40 @@ import { Playground } from "/src/snippets/_playground.jsx";
-Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+Agentic workloads reuse long prompt prefixes across turns. Select hardware, checkpoint, deployment shape, and concurrency to see the linked [InferenceX](https://inferencex.semiana
-- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind a router wh
-- **KV offload.** Choose among these KV cache offloading mechanisms: none (GPU KV only), HiCache (host DRAM), or a Mooncake store attached through the external linker. The Mooncak
-- **Container image.** Run the commands inside the image listed for each configuration. Several are SGLang nightly images, so flag names follow that image.
+- **Router.** Choose SGLang or Dynamo where available.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` added +242/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +23/-185
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56356 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200)

- 链接: https://github.com/sgl-project/sglang/pull/56356
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；关联提交 `7f61bb6e6291`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2258/-389，可读 patch 3761 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +542/-33 (575 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +542/-33 (575 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx
@@ -1,36 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
- "generatedOn": "2026-12-04",
+ "generatedOn": "2026-12-08",
-  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
+  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +542/-33
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56364 - [Doc] cookbook: Restore the Qwen3.8-Flash-Next Mintlify preview

- 链接: https://github.com/sgl-project/sglang/pull/56364
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx`；关联提交 `93b812f0dff2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+224/-108，可读 patch 392 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` modified +224/-108 (332 lines); hunks: -1,116 +1,31; -120,7 +35,88 @@ export const agentxMi355x = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` modified +224/-108 (332 lines); hunks: -1,116 +1,31; -120,7 +35,88 @@ export const agentxMi355x = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx
@@ -1,116 +1,31 @@
-const checkpoint = "Qwen/Qwen3.8-Flash-Next-FP8";
-const configKey = "qwen3.8next-fp8-mi355x-sglang-agentic-mtp";
-const mxfp4Checkpoint = "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8";
-const mxfp4ConfigKey = "qwen3.8next-fp4-mi355x-sglang-agentic-mtp";
-const hiCache = {
-  "--enable-hierarchical-cache": [],
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx` modified +224/-108
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next-mi355x.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56672 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 H200 concurrency points, Muse Spark GB300 on main)

- 链接: https://github.com/sgl-project/sglang/pull/56672
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；关联提交 `3d3b1897043c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+678/-130，可读 patch 1294 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +571/-36 (607 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +571/-36 (607 lines); hunks: -1,13 +1,18; -20,7 +25,7 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx
@@ -1,13 +1,18 @@
-// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
- "generatedOn": "2026-12-08",
+ "generatedOn": "2026-12-09",
-  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
+  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +571/-36
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #57304 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg)

- 链接: https://github.com/sgl-project/sglang/pull/57304
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；关联提交 `ddaf8161086f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2442/-1012，可读 patch 5107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +1217/-60 (1277 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +1217/-60 (1277 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx
@@ -1,16 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
- "generatedOn": "2026-12-09",
+ "generatedOn": "2026-12-11",
-  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
+  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +1217/-60
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #58241 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 GB300 Dynamo, DSV4.1 B200/GB200 Dynamo, Muse Spark GB300 retune)

- 链接: https://github.com/sgl-project/sglang/pull/58241
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx`；关联提交 `5c83724d04c7`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+5058/-1280，可读补丁 8780 行。

- `docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx` modified +1632/-224 (1856 lines); hunks: -1,33 +1,48; -50,7 +65,12 @@ export const agentx = {

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.8-flash-next.jsx
@@ -1,33 +1,48 @@
-// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@5e77d54f62af plus open PRs #5095, #5312, #5346, #5417, #5418, #5419, #5432, #5433, #5506, #5516, #5605, #5623, #5630), with SA-specific settings
- "generatedOn": "2026-12-11",
+ "generatedOn": "2026-12-14",
-  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
+  "main": "5e77d54f62af21c864b51dae64aa1a6b5a89bdba",
```

### PR #58138 - [Doc] cookbook: Recommend --enable-strict-thinking for Qwen3.8-Flash-Next coding agents

- 链接: https://github.com/sgl-project/sglang/pull/58138
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`；关联提交 `25f3a2c048b1`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+1/-0，可读补丁 8 行。

- `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx` modified +1/-0 (1 lines); hunks: -79,6 +79,7 @@ Agentic workloads reuse long prompt prefixes across turns. Sel...

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx
@@ -79,6 +79,7 @@ Agentic workloads reuse long prompt prefixes across turns. Select hardware, chec
+- **Coding agents.** Add `--enable-strict-thinking` when serving Codex or another agent over `/v1/responses` or `/v1/chat/completions`. Without it, the model can emit `<|im_end|>`
```

### PR #56782 - [Fix] [NVIDIA] qsa: Serve Qwen3.8 SM121 sparse decode at TP4/TP8 and past the KDA contract

- 链接: https://github.com/sgl-project/sglang/pull/56782
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/README.md`, `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py`, `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/kernel.py`；关联提交 `26216445bdd0`
- 自动提取（不是人工审计）: GitHub files API，5 个文件，+202/-28，可读补丁 351 行。

- `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/README.md` modified +16/-10 (26 lines); hunks: -9,21 +9,27 @@ The kernel is specialized for the packed QSA decode tensors ca...
- `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py` modified +21/-4 (25 lines); hunks: -9,13 +9,23; -33,7 +43,7 @@ def can_use_qwen38_qsa_sm121(; symbols: is_supported_head_topology, can_use_qwen38_qsa_sm121, qwen38_qsa_sm121
- `python/sglang/kernels/ops/attention/__init__.py` modified +3/-9 (12 lines); hunks: -94,7 +94,7 @@ def can_use_kda_qwen38_qsa_sm121(; -114,17 +114,11 @@ def qwen38_qsa_sm121_varlen(; symbols: can_use_kda_qwen38_qsa_sm121, qwen38_qsa_sm121_varlen
- `python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/kernel.py` modified +3/-0 (3 lines); hunks: -229,6 +229,9 @@ def qwen38_qsa_sm121(; symbols: qwen38_qsa_sm121

```diff
diff -- python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/README.md
@@ -9,21 +9,27 @@ The kernel is specialized for the packed QSA decode tensors captured from
-- 12 query heads per KV head: TP1 uses 24Q/2KV and TP2 uses 12Q/1KV
+- one or two KV heads per rank and up to 16 query heads per KV head
+- TP1 uses 24Q/2KV and TP2 uses 12Q/1KV. TP4 (6Q/1KV) and TP8 (3Q/1KV)
+  replicate KV heads across ranks.
-The implementation groups the 12 query heads that share one KV head into one
-CTA, uses BF16 tensor-core QK/PV products with FP32 online-softmax state, and
diff -- python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py
@@ -9,13 +9,23 @@
-_SUPPORTED_HEAD_TOPOLOGIES = frozenset({(12, 1), (24, 2)})
+# One CTA holds a whole GQA group in its 16-row tile (kernel._BLOCK_M);
+# the split scratch holds two KV-head slots per sequence (kernel._MAX_KV_HEADS).
+_MAX_QUERIES_PER_KV = 16
+_MAX_KV_HEADS = 2
+def is_supported_head_topology(num_q_heads: int, num_kv_heads: int) -> bool:
diff -- python/sglang/kernels/ops/attention/__init__.py
@@ -94,7 +94,7 @@ def can_use_kda_qwen38_qsa_sm121(
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
