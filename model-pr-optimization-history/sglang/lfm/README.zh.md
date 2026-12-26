# SGLang LiquidAI LFM2/LFM3 模型 PR 优化历史

## LFM2 prefill 如何判断卷积状态能否复用

[LFM2 PR #24717](https://github.com/sgl-project/sglang/pull/24717) 于 2026-05-14 UTC 合并。已读完 `models/lfm2.py` 与 `models/lfm2_moe.py` 两个文件的全部 53 行 diff，+6/−2。

一个状态槽位可能残留上一请求的卷积历史，仅靠槽位编号无法区分新请求和续用缓存前缀的请求。补丁用 `has_initial_state = forward_batch.extend_prefix_lens > 0` 给 prefill 卷积传入逐请求的标志，单序列分支取第一行。当前代码改由共享的短卷积后端构造同一条件，LFM2 dense 和 MoE 调用方从元数据中读取。验证时应把已使用的槽位分给新请求，再单独测一个有前缀的续算请求，两者分别与独立执行比对；只测全新槽位很难发现串请求污染。这个 PR 的适用范围是 LFM2。[当前元数据](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/layers/attention/linear/short_conv_backend.py) · [Dense 调用方](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/lfm2.py) · [MoE 调用方](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/lfm2_moe.py)

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#46859](https://github.com/sgl-project/sglang/pull/46859), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989), [#59225](https://github.com/sgl-project/sglang/pull/59225), [#60045](https://github.com/sgl-project/sglang/pull/60045) |
| `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` | [#46859](https://github.com/sgl-project/sglang/pull/46859), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58989](https://github.com/sgl-project/sglang/pull/58989), [#59225](https://github.com/sgl-project/sglang/pull/59225) |
| `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#37504](https://github.com/sgl-project/sglang/pull/37504), [#47370](https://github.com/sgl-project/sglang/pull/47370), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#51074](https://github.com/sgl-project/sglang/pull/51074), [#56776](https://github.com/sgl-project/sglang/pull/56776), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989), [#60045](https://github.com/sgl-project/sglang/pull/60045) |
| `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` | [#46859](https://github.com/sgl-project/sglang/pull/46859) |
| `docs/src/snippets/configs/LiquidAI/lfm3.jsx` | [#46859](https://github.com/sgl-project/sglang/pull/46859), [#50671](https://github.com/sgl-project/sglang/pull/50671), [#56374](https://github.com/sgl-project/sglang/pull/56374), [#56776](https://github.com/sgl-project/sglang/pull/56776), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-230M.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-350M.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-8B-A1B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#51517](https://github.com/sgl-project/sglang/pull/51517) |
| `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#51517](https://github.com/sgl-project/sglang/pull/51517) |
| `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/kernels/ops/mamba/lfm_short_conv.py` | [#37622](https://github.com/sgl-project/sglang/pull/37622), [#54336](https://github.com/sgl-project/sglang/pull/54336) |
| `python/sglang/srt/arg_groups/model_overrides/lfm2.py` | [#37087](https://github.com/sgl-project/sglang/pull/37087), [#40971](https://github.com/sgl-project/sglang/pull/40971) |
| `python/sglang/srt/arg_groups/model_overrides/lfm3.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858), [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `python/sglang/srt/configs/lfm2.py` | [#16890](https://github.com/sgl-project/sglang/pull/16890), [#17626](https://github.com/sgl-project/sglang/pull/17626), [#17777](https://github.com/sgl-project/sglang/pull/17777), [#18532](https://github.com/sgl-project/sglang/pull/18532), [#30492](https://github.com/sgl-project/sglang/pull/30492), [#50804](https://github.com/sgl-project/sglang/pull/50804), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/configs/lfm2_moe.py` | [#17997](https://github.com/sgl-project/sglang/pull/17997), [#30492](https://github.com/sgl-project/sglang/pull/30492), [#43939](https://github.com/sgl-project/sglang/pull/43939), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/configs/lfm2_vl.py` | [#21230](https://github.com/sgl-project/sglang/pull/21230), [#30492](https://github.com/sgl-project/sglang/pull/30492), [#50804](https://github.com/sgl-project/sglang/pull/50804), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/configs/lfm3.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/configs/lfm3_audio.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/configs/lfm3_omni.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/configs/lfm3_vl.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/entrypoints/openai/transcription_adapters/lfm3_audio.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/function_call/lfm2_detector.py` | [#16890](https://github.com/sgl-project/sglang/pull/16890), [#27614](https://github.com/sgl-project/sglang/pull/27614), [#28370](https://github.com/sgl-project/sglang/pull/28370), [#34237](https://github.com/sgl-project/sglang/pull/34237), [#50804](https://github.com/sgl-project/sglang/pull/50804) |
| `python/sglang/srt/models/lfm2.py` | [#16890](https://github.com/sgl-project/sglang/pull/16890), [#17777](https://github.com/sgl-project/sglang/pull/17777), [#17784](https://github.com/sgl-project/sglang/pull/17784), [#21230](https://github.com/sgl-project/sglang/pull/21230), [#23975](https://github.com/sgl-project/sglang/pull/23975), [#24717](https://github.com/sgl-project/sglang/pull/24717), [#25983](https://github.com/sgl-project/sglang/pull/25983), [#26187](https://github.com/sgl-project/sglang/pull/26187), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#28691](https://github.com/sgl-project/sglang/pull/28691), [#29867](https://github.com/sgl-project/sglang/pull/29867), [#31041](https://github.com/sgl-project/sglang/pull/31041), ... (17 total) |
| `python/sglang/srt/models/lfm2_dspark.py` | [#31041](https://github.com/sgl-project/sglang/pull/31041) |
| `python/sglang/srt/models/lfm2_moe.py` | [#17997](https://github.com/sgl-project/sglang/pull/17997), [#23975](https://github.com/sgl-project/sglang/pull/23975), [#24717](https://github.com/sgl-project/sglang/pull/24717), [#25983](https://github.com/sgl-project/sglang/pull/25983), [#26187](https://github.com/sgl-project/sglang/pull/26187), [#28567](https://github.com/sgl-project/sglang/pull/28567), [#29659](https://github.com/sgl-project/sglang/pull/29659), [#29867](https://github.com/sgl-project/sglang/pull/29867), [#31041](https://github.com/sgl-project/sglang/pull/31041), [#37622](https://github.com/sgl-project/sglang/pull/37622), [#40068](https://github.com/sgl-project/sglang/pull/40068), [#42588](https://github.com/sgl-project/sglang/pull/42588), ... (16 total) |
| `python/sglang/srt/models/lfm2_vl.py` | [#21230](https://github.com/sgl-project/sglang/pull/21230), [#22448](https://github.com/sgl-project/sglang/pull/22448), [#40357](https://github.com/sgl-project/sglang/pull/40357), [#40651](https://github.com/sgl-project/sglang/pull/40651), [#44845](https://github.com/sgl-project/sglang/pull/44845), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `python/sglang/srt/models/lfm3.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858), [#55842](https://github.com/sgl-project/sglang/pull/55842) |
| `python/sglang/srt/models/lfm3_audio.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/models/lfm3_omni.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/models/lfm3_vl.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/models/lfm3_vl_vision.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/multimodal/lfm3_audio.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/multimodal/processors/lfm2_vl.py` | [#21230](https://github.com/sgl-project/sglang/pull/21230), [#22448](https://github.com/sgl-project/sglang/pull/22448), [#24751](https://github.com/sgl-project/sglang/pull/24751), [#35342](https://github.com/sgl-project/sglang/pull/35342), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#50804](https://github.com/sgl-project/sglang/pull/50804) |
| `python/sglang/srt/multimodal/processors/lfm3_audio.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/multimodal/processors/lfm3_omni.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `python/sglang/srt/multimodal/processors/lfm3_vl.py` | [#46858](https://github.com/sgl-project/sglang/pull/46858) |
| `test/registered/kernels/ops/mamba/test_lfm_short_conv.py` | [#37622](https://github.com/sgl-project/sglang/pull/37622), [#54336](https://github.com/sgl-project/sglang/pull/54336) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 65
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 65
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-01-22 | [#16890](https://github.com/sgl-project/sglang/pull/16890) | merged | Add Liquid Foundation Model (LFM2) | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/configs/lfm2.py` |
| 2026-01-23 | [#17626](https://github.com/sgl-project/sglang/pull/17626) | merged | Lazy import torchao | `python/sglang/srt/configs/lfm2.py` |
| 2026-02-08 | [#17777](https://github.com/sgl-project/sglang/pull/17777) | merged | Add tensor parallelism support to LFM2 ShortConv layers | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/configs/lfm2.py` |
| 2026-02-10 | [#18532](https://github.com/sgl-project/sglang/pull/18532) | merged | fix(config): Support setting Mamba state dtype via config file | `python/sglang/srt/configs/lfm2.py` |
| 2026-02-11 | [#17997](https://github.com/sgl-project/sglang/pull/17997) | merged | Add LMF2 MoE model architecture | `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_moe.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/lfm2.py` |
| 2026-04-04 | [#21230](https://github.com/sgl-project/sglang/pull/21230) | merged | Add LFM2-VL (Liquid Foundation Model 2 Vision-Language) support | `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py` |
| 2026-04-15 | [#22448](https://github.com/sgl-project/sglang/pull/22448) | merged | [Bugfix] Fix LFM2-VL offline inference and GPU JPEG decode | `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py` |
| 2026-04-30 | [#23975](https://github.com/sgl-project/sglang/pull/23975) | merged | Fix LFM2 ShortConv Mamba State Indexing | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-05-14 | [#24717](https://github.com/sgl-project/sglang/pull/24717) | merged | LFM2: pass has_initial_state to causal_conv1d_fn for prefill | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-05-21 | [#25983](https://github.com/sgl-project/sglang/pull/25983) | merged | feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-05-22 | [#24751](https://github.com/sgl-project/sglang/pull/24751) | merged | fix(mm): make multimodal data loading non-blocking to prevent health check stalls | `python/sglang/srt/multimodal/processors/lfm2_vl.py` |
| 2026-05-26 | [#26187](https://github.com/sgl-project/sglang/pull/26187) | merged | Wire YARN rope_parameters through LFM2 and LFM2-MoE attention | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2.py` |
| 2026-07-02 | [#29867](https://github.com/sgl-project/sglang/pull/29867) | merged | feat(short-conv): shared ShortConvAttnBackend for ZAYA1 CCA + LFM2 short conv | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-07-02 | [#29659](https://github.com/sgl-project/sglang/pull/29659) | merged | [LFM2-MoE] Support Transformers v5 packed MoE expert weights | `python/sglang/srt/models/lfm2_moe.py` |
| 2026-07-09 | [#30492](https://github.com/sgl-project/sglang/pull/30492) | merged | [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface | `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_moe.py` |
| 2026-07-28 | [#28370](https://github.com/sgl-project/sglang/pull/28370) | merged | Fix invalid escape warnings in tool parsers | `python/sglang/srt/function_call/lfm2_detector.py` |
| 2026-07-29 | [#28691](https://github.com/sgl-project/sglang/pull/28691) | merged | Add LFM2.5 embedding model support | `python/sglang/srt/models/lfm2.py` |
| 2026-07-30 | [#27614](https://github.com/sgl-project/sglang/pull/27614) | merged | Fix LFM 2 tool parser. | `python/sglang/srt/function_call/lfm2_detector.py` |
| 2026-08-03 | [#32123](https://github.com/sgl-project/sglang/pull/32123) | merged | [Docs] Rename docs_new/ to docs/ | `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` |
| 2026-08-21 | [#35920](https://github.com/sgl-project/sglang/pull/35920) | merged | [Docs] Add --prerelease=allow to cookbook uv install commands | `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` |
| 2026-08-23 | [#34237](https://github.com/sgl-project/sglang/pull/34237) | merged | [Fix] lfm2 detector: recover tool calls dropped by common model-outpu… | `python/sglang/srt/function_call/lfm2_detector.py` |
| 2026-08-27 | [#35342](https://github.com/sgl-project/sglang/pull/35342) | merged | [VLM] Route every multimodal processor through the worker pool's call site | `python/sglang/srt/multimodal/processors/lfm2_vl.py` |
| 2026-08-30 | [#37087](https://github.com/sgl-project/sglang/pull/37087) | merged | [Config] Round 5.2: the per-model declarations get their own modules | `python/sglang/srt/arg_groups/model_overrides/lfm2.py` |
| 2026-08-31 | [#31041](https://github.com/sgl-project/sglang/pull/31041) | merged | [Spec] Add LFM2 and LFM2-MoE DSpark speculative decoding support | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_dspark.py` |
| 2026-09-02 | [#37504](https://github.com/sgl-project/sglang/pull/37504) | merged | [CI] Install sgl-eval from PyPI through the test extra | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `python/pyproject.toml`, `python/pyproject_cpu.toml` |
| 2026-09-05 | [#37622](https://github.com/sgl-project/sglang/pull/37622) | merged | perf(lfm2): fuse gating and short convolution on SM90 | `python/sglang/srt/models/lfm2_moe.py` |
| 2026-09-19 | [#40068](https://github.com/sgl-project/sglang/pull/40068) | merged | Read process groups through the runtime context | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-09-22 | [#40651](https://github.com/sgl-project/sglang/pull/40651) | merged | [LFM2-VL] Add DSpark speculative decoding | `python/sglang/srt/models/lfm2_vl.py` |
| 2026-09-22 | [#40357](https://github.com/sgl-project/sglang/pull/40357) | merged | [MM] Keep scheduler padding in packed token arrays | `python/sglang/srt/models/lfm2_vl.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/lfm2.py` |
| 2026-10-07 | [#42588](https://github.com/sgl-project/sglang/pull/42588) | merged | [Refactor] Retain process groups in parallel linear layers | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py` |
| 2026-10-13 | [#43939](https://github.com/sgl-project/sglang/pull/43939) | merged | Reuse Hugging Face LFM2-MoE configuration | `python/sglang/srt/configs/lfm2_moe.py` |
| 2026-10-17 | [#44845](https://github.com/sgl-project/sglang/pull/44845) | merged | [Refactor] multimodal: Replace padding strategies with helpers | `python/sglang/srt/models/lfm2_vl.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/lfm2_moe.py` |
| 2026-10-27 | [#46859](https://github.com/sgl-project/sglang/pull/46859) | merged | [Doc] cookbook: Add LFM3 cookbook | `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `python/sglang/srt/models/deepseek_v4.py` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/lfm2_vl.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_vl.py` |
| 2026-11-16 | [#50671](https://github.com/sgl-project/sglang/pull/50671) | merged | [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router | `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py` |
| 2026-11-16 | [#46858](https://github.com/sgl-project/sglang/pull/46858) | merged | [Feat] lfm3: Add text, vision, audio and Omni support | `python/sglang/srt/models/lfm3.py`, `python/sglang/srt/models/lfm3_vl_vision.py`, `python/sglang/srt/models/lfm3_audio.py` |
| 2026-11-18 | [#51074](https://github.com/sgl-project/sglang/pull/51074) | merged | [Refactor] server_args: Remove deprecated flags, choice values and environment variables | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `python/sglang/srt/entrypoints/http_server.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json`, `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` |
| 2026-11-19 | [#51517](https://github.com/sgl-project/sglang/pull/51517) | merged | [Fix] cli: resync Cookbook command registry with main | `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`, `python/sglang/srt/configs/lfm2.py` |
| 2026-11-28 | [#52305](https://github.com/sgl-project/sglang/pull/52305) | merged | [Fix] compressed-tensors: Expand fused layers in the ignore list without a packed_modules_mapping | `python/sglang/srt/models/lfm2_moe.py` |
| 2026-11-30 | [#47370](https://github.com/sgl-project/sglang/pull/47370) | merged | [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/lfm3.py` |
| 2026-12-07 | [#54336](https://github.com/sgl-project/sglang/pull/54336) | merged | [Fix] lfm2_moe: Write back ShortConv state in the first prefill tile | `test/registered/kernels/ops/mamba/test_lfm_short_conv.py`, `python/sglang/kernels/ops/mamba/lfm_short_conv.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/lfm2_moe.py` |
| 2026-12-09 | [#56623](https://github.com/sgl-project/sglang/pull/56623) | merged | [Fix] linear-attn: Write verify scratch at PP-stable rows in Mamba2, LFM2 and Lightning | `python/sglang/srt/models/lfm2.py` |
| 2026-12-10 | [#56374](https://github.com/sgl-project/sglang/pull/56374) | merged | [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3 | `docs/src/snippets/configs/LiquidAI/lfm3.jsx` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `python/sglang/srt/models/torch_native_llama.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` |
| 2026-12-17 | [#56776](https://github.com/sgl-project/sglang/pull/56776) | merged | [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for LiquidAI LFM2.5 and LFM3 | `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` |
| 2026-12-18 | [#59225](https://github.com/sgl-project/sglang/pull/59225) | merged | [Doc] docs: Polish site-wide layout, accessibility, icons, and configs | `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `python/sglang/srt/mem_cache/storage/flexkv/README.md` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_moe.py` |
| 2026-12-21 | [#60045](https://github.com/sgl-project/sglang/pull/60045) | merged | [CI] docker: Drop redundant CUDA suffixes from nightly and stable image tags | `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` |
| 2026-12-24 | [#60271](https://github.com/sgl-project/sglang/pull/60271) | merged | [Refactor] env: Remove redundant runtime switches and unused private arguments | `python/sglang/srt/arg_groups/model_overrides/lfm3.py` |

## 逐 PR diff 审计卡

### PR #16890 - Add Liquid Foundation Model (LFM2)

- 链接: https://github.com/sgl-project/sglang/pull/16890
- 状态/时间: merged / 2026-01-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/models/lfm2.py`；关联提交 `d6e2b88288ff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1493/-7，可读 patch 1604 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` added +566/-0 (566 lines); hunks: -0,0 +1,566; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP，涉及 `Lfm2RMSNorm, __init__, forward`；`python/sglang/srt/function_call/lfm2_detector.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: Lfm2Detector, __init__, has_tool_call, _get_parameter_value，涉及 `Lfm2Detector, __init__, has_tool_call`；`python/sglang/srt/configs/lfm2.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Lfm2Config, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size，涉及 `Lfm2Config, full_attention_layer_ids, linear_layer_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` added +566/-0 (566 lines); hunks: -0,0 +1,566; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP
  - `python/sglang/srt/function_call/lfm2_detector.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: Lfm2Detector, __init__, has_tool_call, _get_parameter_value
  - `python/sglang/srt/configs/lfm2.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Lfm2Config, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -0,0 +1,566 @@
+"""
+LFM2 (Liquid Foundation Model 2) implementation for SGLang.
+This is a hybrid architecture with both attention and short conv layers.
+- Attention layers use standard KV cache (RadixAttention)
+- Conv layers use MambaPool for state caching (via HybridReqToTokenPool)
+The model uses a gated 1D causal convolution (kernel=3) instead of attention
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -0,0 +1,387 @@
+"""
+Detector for LFM2 (Liquid Foundation Model 2) function call format.
+Format Structure (Pythonic style):
+'''
+<|tool_call_start|>[function_name(arg1="value1", arg2="value2")]<|tool_call_end|>
+'''
diff -- python/sglang/srt/configs/lfm2.py
@@ -0,0 +1,102 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` added +566/-0; `python/sglang/srt/function_call/lfm2_detector.py` added +387/-0; `python/sglang/srt/configs/lfm2.py` added +102/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/configs/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17626 - Lazy import torchao

- 链接: https://github.com/sgl-project/sglang/pull/17626
- 状态/时间: merged / 2026-01-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`；关联提交 `56e6652d1d3f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+5/-6，可读 patch 43 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/lfm2.py` modified +0/-1 (1 lines); hunks: -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params，涉及 `mamba2_cache_params`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/lfm2.py` modified +0/-1 (1 lines); hunks: -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/lfm2.py
@@ -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-logger.info("Registered SGLang Lfm2Config to override HuggingFace's version")
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17777 - Add tensor parallelism support to LFM2 ShortConv layers

- 链接: https://github.com/sgl-project/sglang/pull/17777
- 状态/时间: merged / 2026-02-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/models/lfm2.py`；关联提交 `656a3d742edb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+48/-60，可读 patch 229 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +45/-57 (102 lines); hunks: -19,14 +19,15; -39,30 +40,15; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP，涉及 `Lfm2RMSNorm, __init__, forward`；`python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -65,9 +65,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; -77,11 +75,13 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params，涉及 `mamba2_cache_params`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +45/-57 (102 lines); hunks: -19,14 +19,15; -39,30 +40,15; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP
  - `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -65,9 +65,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; -77,11 +75,13 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -19,14 +19,15 @@
-from sglang.srt.distributed import get_pp_group
+from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
+    MergedColumnParallelLinear,
@@ -39,30 +40,15 @@
-from sglang.srt.model_loader.weight_utils import default_weight_loader
-from sglang.srt.utils import add_prefix, make_layers
diff -- python/sglang/srt/configs/lfm2.py
@@ -65,9 +65,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        # conv_L_cache in config is kernel_size (e.g., 3)
-        L_cache = conv_kernel - 1  # actual cache size (e.g., 2 for kernel=3)
@@ -77,11 +75,13 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
+        # We pass num_heads=tp_size so divide(tp_size, tp_size)=1 always works.
+        # Since state_size=0, the temporal state shape has zero elements anyway.
-            num_heads=1,  # ShortConv is not multi-head
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +45/-57; `python/sglang/srt/configs/lfm2.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/configs/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18532 - fix(config): Support setting Mamba state dtype via config file

- 链接: https://github.com/sgl-project/sglang/pull/18532
- 状态/时间: merged / 2026-02-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`；关联提交 `44603764d65e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+103/-19，可读 patch 244 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/lfm2.py` modified +6/-3 (9 lines); hunks: -20,7 +20,11; -87,11 +91,10 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params，涉及 `mamba2_cache_params`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/lfm2.py` modified +6/-3 (9 lines); hunks: -20,7 +20,11; -87,11 +91,10 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/lfm2.py
@@ -20,7 +20,11 @@
-from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
+from sglang.srt.configs.mamba_utils import (
+    Mamba2CacheParams,
+    Mamba2StateShape,
+    mamba2_state_dtype,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +6/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17997 - Add LMF2 MoE model architecture

- 链接: https://github.com/sgl-project/sglang/pull/17997
- 状态/时间: merged / 2026-02-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `ded068a76e00`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+913/-1，可读 patch 950 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` added +679/-0 (679 lines); hunks: -0,0 +1,679; symbols: Lfm2MoeMLP, __init__, forward, Lfm2MoeSparseMoeBlock，涉及 `Lfm2MoeMLP, __init__, forward`；`python/sglang/srt/configs/lfm2_moe.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, linear_layer_ids，涉及 `Lfm2MoeConfig, __init__, full_attention_layer_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` added +679/-0 (679 lines); hunks: -0,0 +1,679; symbols: Lfm2MoeMLP, __init__, forward, Lfm2MoeSparseMoeBlock
  - `python/sglang/srt/configs/lfm2_moe.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, linear_layer_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -0,0 +1,679 @@
+"""
+LFM2-MoE (Liquid Foundation Model 2 - Mixture of Experts) implementation for SGLang.
+This is a hybrid architecture with attention, ShortConv, and MoE layers:
+- Attention layers use standard KV cache (RadixAttention)
+- Conv layers use MambaPool for state caching (via HybridReqToTokenPool)
+- First `num_dense_layers` use dense MLP, rest use MoE with sigmoid routing
diff -- python/sglang/srt/configs/lfm2_moe.py
@@ -0,0 +1,192 @@
+# Copyright 2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` added +679/-0; `python/sglang/srt/configs/lfm2_moe.py` added +192/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17784 - Upgrade transformers==5.3.0

- 链接: https://github.com/sgl-project/sglang/pull/17784
- 状态/时间: merged / 2026-03-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`；关联提交 `d1e95af28206`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+1136/-343，可读 patch 2752 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -124,13 +124,13 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -124,13 +124,13 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -124,13 +124,13 @@ def __init__(
-            rope_theta = getattr(config, "rope_theta", 10000)
+            rope_theta = config.rope_parameters["rope_theta"]
-            rope_scaling=getattr(config, "rope_scaling", None),
+            rope_scaling=config.rope_parameters,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21230 - Add LFM2-VL (Liquid Foundation Model 2 Vision-Language) support

- 链接: https://github.com/sgl-project/sglang/pull/21230
- 状态/时间: merged / 2026-04-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `b5e8c4b9e3f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1149/-5，可读 patch 1238 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: Lfm2VlMultiModalProjector, __init__, forward, Lfm2VlForConditionalGeneration，涉及 `Lfm2VlMultiModalProjector, __init__, forward`；`python/sglang/srt/configs/lfm2_vl.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size，涉及 `Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids`；`python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: Lfm2VlImageProcessor, load_mm_data, __init__, process_mm_data_async，涉及 `Lfm2VlImageProcessor, load_mm_data, __init__`；`python/sglang/srt/models/lfm2.py` modified +7/-4 (11 lines); hunks: -424,10 +424,10 @@ def forward(; -474,16 +474,19 @@ def __init__(; symbols: forward, __init__, get_num_kv_cache_layers, get_input_embeddings，涉及 `forward, __init__, get_num_kv_cache_layers`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: Lfm2VlMultiModalProjector, __init__, forward, Lfm2VlForConditionalGeneration
  - `python/sglang/srt/configs/lfm2_vl.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: Lfm2VlImageProcessor, load_mm_data, __init__, process_mm_data_async
  - `python/sglang/srt/models/lfm2.py` modified +7/-4 (11 lines); hunks: -424,10 +424,10 @@ def forward(; -474,16 +474,19 @@ def __init__(; symbols: forward, __init__, get_num_kv_cache_layers, get_input_embeddings
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -0,0 +1,348 @@
+# Copyright 2026 Liquid AI. All rights reserved.
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/configs/lfm2_vl.py
@@ -0,0 +1,109 @@
+# Copyright 2026 Liquid AI. All rights reserved.
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -0,0 +1,84 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` added +348/-0; `python/sglang/srt/configs/lfm2_vl.py` added +109/-0; `python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0; `python/sglang/srt/models/lfm2.py` modified +7/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22448 - [Bugfix] Fix LFM2-VL offline inference and GPU JPEG decode

- 链接: https://github.com/sgl-project/sglang/pull/22448
- 状态/时间: merged / 2026-04-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `46c8a597ef5f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-1，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, forward，涉及 `get_image_feature, forward`；`python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):; symbols: Lfm2VlImageProcessor, __init__，涉及 `Lfm2VlImageProcessor, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, forward
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):; symbols: Lfm2VlImageProcessor, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
-    @torch.inference_mode()
+    @torch.no_grad()
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):
+    gpu_image_decode = False
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +1/-1; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23975 - Fix LFM2 ShortConv Mamba State Indexing

- 链接: https://github.com/sgl-project/sglang/pull/23975
- 状态/时间: merged / 2026-04-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `d57671527abc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+12/-6，可读 patch 67 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +6/-3 (9 lines); hunks: -266,6 +266,9 @@ def forward(; -280,7 +283,7 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/lfm2_moe.py` modified +6/-3 (9 lines); hunks: -329,6 +329,9 @@ def forward(; -341,7 +344,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +6/-3 (9 lines); hunks: -266,6 +266,9 @@ def forward(; -280,7 +283,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +6/-3 (9 lines); hunks: -329,6 +329,9 @@ def forward(; -341,7 +344,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -266,6 +266,9 @@ def forward(
+        mamba_indices = forward_batch.req_to_token_pool.get_mamba_indices(
+            req_pool_indices
+        )
@@ -280,7 +283,7 @@ def forward(
-                conv_state_indices=req_pool_indices.to(torch.int32),
+                conv_state_indices=mamba_indices.to(torch.int32),
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -329,6 +329,9 @@ def forward(
+        mamba_indices = forward_batch.req_to_token_pool.get_mamba_indices(
+            req_pool_indices
+        )
@@ -341,7 +344,7 @@ def forward(
-                conv_state_indices=req_pool_indices.to(torch.int32),
+                conv_state_indices=mamba_indices.to(torch.int32),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +6/-3; `python/sglang/srt/models/lfm2_moe.py` modified +6/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24717 - LFM2: pass has_initial_state to causal_conv1d_fn for prefill

- 链接: https://github.com/sgl-project/sglang/pull/24717
- 状态/时间: merged / 2026-05-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `a6a6c3119bd1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-2，可读 patch 45 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +3/-1 (4 lines); hunks: -302,19 +302,21 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/lfm2_moe.py` modified +3/-1 (4 lines); hunks: -360,18 +360,20 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +3/-1 (4 lines); hunks: -302,19 +302,21 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +3/-1 (4 lines); hunks: -360,18 +360,20 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -302,19 +302,21 @@ def forward(
+                has_initial_state = forward_batch.extend_prefix_lens > 0
+                has_initial_state = forward_batch.extend_prefix_lens[:1] > 0
-                has_initial_state=None,
+                has_initial_state=has_initial_state,
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -360,18 +360,20 @@ def forward(
+                has_initial_state = forward_batch.extend_prefix_lens > 0
+                has_initial_state = forward_batch.extend_prefix_lens[:1] > 0
-                has_initial_state=None,
+                has_initial_state=has_initial_state,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +3/-1; `python/sglang/srt/models/lfm2_moe.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #25983 - feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext

- 链接: https://github.com/sgl-project/sglang/pull/25983
- 状态/时间: merged / 2026-05-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `c5251a98a9d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+1227/-905，可读 patch 5236 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +3/-4 (7 lines); hunks: -40,6 +40,7; -263,12 +264,10 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/lfm2_moe.py` modified +3/-4 (7 lines); hunks: -42,6 +42,7; -326,12 +327,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +3/-4 (7 lines); hunks: -40,6 +40,7; -263,12 +264,10 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +3/-4 (7 lines); hunks: -42,6 +42,7; -326,12 +327,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -40,6 +40,7 @@
+from sglang.srt.model_executor.forward_context import get_req_to_token_pool
@@ -263,12 +264,10 @@ def forward(
-        layer_cache = forward_batch.req_to_token_pool.mamba2_layer_cache(self.layer_idx)
+        layer_cache = get_req_to_token_pool().mamba2_layer_cache(self.layer_idx)
-        mamba_indices = forward_batch.req_to_token_pool.get_mamba_indices(
-            req_pool_indices
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -42,6 +42,7 @@
+from sglang.srt.model_executor.forward_context import get_req_to_token_pool
@@ -326,12 +327,10 @@ def forward(
-        layer_cache = forward_batch.req_to_token_pool.mamba2_layer_cache(self.layer_idx)
+        layer_cache = get_req_to_token_pool().mamba2_layer_cache(self.layer_idx)
-        mamba_indices = forward_batch.req_to_token_pool.get_mamba_indices(
-            req_pool_indices
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +3/-4; `python/sglang/srt/models/lfm2_moe.py` modified +3/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #24751 - fix(mm): make multimodal data loading non-blocking to prevent health check stalls

- 链接: https://github.com/sgl-project/sglang/pull/24751
- 状态/时间: merged / 2026-05-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `4374789abf17`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+45/-44，可读 patch 401 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -68,7 +68,7 @@ async def process_mm_data_async(
-        base_output = self.load_mm_data(
+        base_output = await self.load_mm_data(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26187 - Wire YARN rope_parameters through LFM2 and LFM2-MoE attention

- 链接: https://github.com/sgl-project/sglang/pull/26187
- 状态/时间: merged / 2026-05-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `468c565168c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-3，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -125,13 +125,13 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -125,13 +125,13 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -125,13 +125,13 @@ def __init__(
-            rope_theta = config.rope_parameters["rope_theta"]
+            rope_theta = getattr(config, "rope_theta", 1000000.0)
-            rope_scaling=config.rope_parameters,
+            rope_scaling=rope_parameters or getattr(config, "rope_scaling", None),
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -196,7 +196,7 @@ def __init__(
-            rope_scaling=getattr(config, "rope_scaling", None),
+            rope_scaling=rope_parameters or getattr(config, "rope_scaling", None),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-2; `python/sglang/srt/models/lfm2_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `53318911cab4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -18,7 +18,7; -47,6 +47,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/lfm2.py` modified +3/-2 (5 lines); hunks: -19,7 +19,7; -45,6 +45,7; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -18,7 +18,7; -47,6 +47,7; symbols: __init__
  - `python/sglang/srt/models/lfm2.py` modified +3/-2 (5 lines); hunks: -19,7 +19,7; -45,6 +45,7; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -18,7 +18,7 @@
-from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_pp_group
@@ -47,6 +47,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -103,7 +104,7 @@ def __init__(
-        self.tp_size = get_tensor_model_parallel_world_size()
diff -- python/sglang/srt/models/lfm2.py
@@ -19,7 +19,7 @@
-from sglang.srt.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from sglang.srt.distributed import get_pp_group
@@ -45,6 +45,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -223,7 +224,7 @@ def __init__(
-        tp_size = get_tensor_model_parallel_world_size()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +4/-3; `python/sglang/srt/models/lfm2.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29867 - feat(short-conv): shared ShortConvAttnBackend for ZAYA1 CCA + LFM2 short conv

- 链接: https://github.com/sgl-project/sglang/pull/29867
- 状态/时间: merged / 2026-07-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `b558cc1abb0b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+644/-330，可读 patch 1188 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +10/-31 (41 lines); hunks: -40,7 +40,7; -265,10 +265,11 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/lfm2_moe.py` modified +10/-28 (38 lines); hunks: -42,7 +42,7; -328,10 +328,11 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +10/-31 (41 lines); hunks: -40,7 +40,7; -265,10 +265,11 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +10/-28 (38 lines); hunks: -42,7 +42,7; -328,10 +328,11 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -40,7 +40,7 @@
-from sglang.srt.model_executor.forward_context import get_req_to_token_pool
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -265,10 +265,11 @@ def forward(
-        layer_cache = get_req_to_token_pool().mamba2_layer_cache(self.layer_idx)
-        conv_state = layer_cache.conv[0]
-        req_pool_indices = forward_batch.req_pool_indices
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -42,7 +42,7 @@
-from sglang.srt.model_executor.forward_context import get_req_to_token_pool
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -328,10 +328,11 @@ def forward(
-        layer_cache = get_req_to_token_pool().mamba2_layer_cache(self.layer_idx)
-        conv_state = layer_cache.conv[0]
-        req_pool_indices = forward_batch.req_pool_indices
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +10/-31; `python/sglang/srt/models/lfm2_moe.py` modified +10/-28
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #29659 - [LFM2-MoE] Support Transformers v5 packed MoE expert weights

- 链接: https://github.com/sgl-project/sglang/pull/29659
- 状态/时间: merged / 2026-07-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_moe.py`；关联提交 `26b15a0825e3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+76/-0，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` modified +76/-0 (76 lines); hunks: -613,6 +613,82 @@ def load_weights(; symbols: load_weights，涉及 `load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` modified +76/-0 (76 lines); hunks: -613,6 +613,82 @@ def load_weights(; symbols: load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -613,6 +613,82 @@ def load_weights(
+            # Transformers >= v5.0 packs MoE expert weights into a single 3D tensor
+            # per projection (experts.gate_up_proj / experts.down_proj) instead of
+            # per-expert weights (experts.{i}.w{1,2,3}.weight). This is the layout an
+            # in-memory Transformers model exposes -- e.g. the update_weights_from_tensor
+            # / RLHF weight-sync path -- so map the packed tensors onto the fused
+            # FusedMoE params (w13_weight / w2_weight) per expert. LFM2-MoE packs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +76/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30492 - [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface

- 链接: https://github.com/sgl-project/sglang/pull/30492
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_vl.py`；关联提交 `e703f9e566a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 71 个文件，+341/-415，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -25,6 +25,7; -62,7 +63,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params，涉及 `mamba2_cache_params`；`python/sglang/srt/configs/lfm2_vl.py` modified +3/-3 (6 lines); hunks: -19,6 +19,7; -65,7 +66,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params，涉及 `mamba2_cache_params`；`python/sglang/srt/configs/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -23,6 +23,7; -149,7 +150,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, mamba2_cache_params，涉及 `Lfm2MoeConfig, mamba2_cache_params`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -25,6 +25,7; -62,7 +63,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
  - `python/sglang/srt/configs/lfm2_vl.py` modified +3/-3 (6 lines); hunks: -19,6 +19,7; -65,7 +66,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
  - `python/sglang/srt/configs/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -23,6 +23,7; -149,7 +150,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/lfm2.py
@@ -25,6 +25,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -62,7 +63,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        from sglang.srt.layers.dp_attention import get_attention_tp_size
@@ -71,9 +71,9 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        # get_attention_tp_size() requires initialization, default to 1 if not available
+        # get_parallel().attn_tp_size requires initialization, default to 1 if not available
diff -- python/sglang/srt/configs/lfm2_vl.py
@@ -19,6 +19,7 @@
+from sglang.srt.runtime_context import get_parallel
@@ -65,7 +66,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        from sglang.srt.layers.dp_attention import get_attention_tp_size
@@ -75,9 +75,9 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        # get_attention_tp_size() requires initialization, default to 1 if not available
+        # get_parallel().attn_tp_size requires initialization, default to 1 if not available
diff -- python/sglang/srt/configs/lfm2_moe.py
@@ -23,6 +23,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +3/-3; `python/sglang/srt/configs/lfm2_vl.py` modified +3/-3; `python/sglang/srt/configs/lfm2_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28370 - Fix invalid escape warnings in tool parsers

- 链接: https://github.com/sgl-project/sglang/pull/28370
- 状态/时间: merged / 2026-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/lfm2_detector.py`；关联提交 `ee236086db41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+218/-23，可读 patch 479 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1 (3 lines); hunks: -32,6 +32,7; -172,7 +173,7 @@ def _parse_pythonic_content(; symbols: _parse_pythonic_content，涉及 `_parse_pythonic_content`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1 (3 lines); hunks: -32,6 +32,7; -172,7 +173,7 @@ def _parse_pythonic_content(; symbols: _parse_pythonic_content
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -32,6 +32,7 @@
+from sglang.srt.function_call.utils import safe_ast_parse
@@ -172,7 +173,7 @@ def _parse_pythonic_content(
-            module = ast.parse(content)
+            module = safe_ast_parse(content)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/lfm2_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #28691 - Add LFM2.5 embedding model support

- 链接: https://github.com/sgl-project/sglang/pull/28691
- 状态/时间: merged / 2026-07-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`；关联提交 `d254ec9ff816`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+164/-4，可读 patch 250 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +163/-4 (167 lines); hunks: -32,8 +32,9; -111,6 +112,7 @@ def __init__(; symbols: __init__, forward, Lfm2BidirectionalShortConv，涉及 `__init__, forward, Lfm2BidirectionalShortConv`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +163/-4 (167 lines); hunks: -32,8 +32,9; -111,6 +112,7 @@ def __init__(; symbols: __init__, forward, Lfm2BidirectionalShortConv
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -32,8 +32,9 @@
+from sglang.srt.layers.pooler import EmbeddingPoolerOutput, Pooler, PoolingType
-from sglang.srt.layers.radix_attention import RadixAttention
+from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
@@ -111,6 +112,7 @@ def __init__(
+        attn_type: AttentionType = AttentionType.DECODER,
@@ -167,6 +169,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +163/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27614 - Fix LFM 2 tool parser.

- 链接: https://github.com/sgl-project/sglang/pull/27614
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/lfm2_detector.py`；关联提交 `1f04eaab6ac5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+32/-13，可读 patch 77 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13 (45 lines); hunks: -37,6 +37,16; -87,15 +97,12 @@ def _get_parameter_value(self, val: ast.AST) -> Any:; symbols: Lfm2Detector, _get_parameter_value, _get_function_name, _parse_pythonic_call，涉及 `Lfm2Detector, _get_parameter_value, _get_function_name`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13 (45 lines); hunks: -37,6 +37,16; -87,15 +97,12 @@ def _get_parameter_value(self, val: ast.AST) -> Any:; symbols: Lfm2Detector, _get_parameter_value, _get_function_name, _parse_pythonic_call
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -37,6 +37,16 @@
+_PYTHONIC_NAME_LITERALS = {
+    "True": True,
+    "False": False,
+    "None": None,
+    "true": True,
+    "false": False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/lfm2_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32123 - [Docs] Rename docs_new/ to docs/

- 链接: https://github.com/sgl-project/sglang/pull/32123
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `b819d2fb5bbd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 491 个文件，+122/-102，可读 patch 741 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0 (0 lines)；`docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0 (0 lines)；`docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0 (0 lines)；`python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen，涉及 `gen`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0 (0 lines)
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0 (0 lines)
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0 (0 lines)
  - `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen
  - `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/lang/api.py
@@ -97,7 +97,7 @@ def gen(
-    """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+    """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/lang/ir.py
@@ -473,7 +473,7 @@ def __init__(
-        """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+        """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/srt/disaggregation/ascend/transfer_engine.py
@@ -31,7 +31,7 @@ def __init__(
-                "Please install memfabric_hybrid, for details, see docs_new/docs/advanced_features/pd_disaggregation.mdx"
+                "Please install memfabric_hybrid, for details, see docs/docs/advanced_features/pd_disaggregation.mdx"
diff -- python/sglang/srt/sampling/sampling_params.py
@@ -46,7 +46,7 @@ class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
-    See docs_new/docs/basic_usage/sampling_params.mdx
+    See docs/docs/basic_usage/sampling_params.mdx
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- 链接: https://github.com/sgl-project/sglang/pull/35920
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`；关联提交 `fe8f9d7457c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+36/-32，可读 patch 276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-uv pip install sglang
+uv pip install --prerelease=allow sglang
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34237 - [Fix] lfm2 detector: recover tool calls dropped by common model-outpu…

- 链接: https://github.com/sgl-project/sglang/pull/34237
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/lfm2_detector.py`；关联提交 `27aa48bca1b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+774/-18，可读 patch 914 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13 (500 lines); hunks: -19,6 +19,7; -46,6 +47,387; symbols: _rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped, _escape_nested_quotes_in_strings，涉及 `_rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13 (500 lines); hunks: -19,6 +19,7; -46,6 +47,387; symbols: _rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped, _escape_nested_quotes_in_strings
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -19,6 +19,7 @@
+import keyword as _python_keyword
@@ -46,6 +47,387 @@
+_QUOTE_FOLLOWERS = {",", ")", "]", "}", ":"}
+_RESERVED_KW_SUFFIX = "_pyreservedkw_"
+def _rename_reserved_kwargs(text: str) -> Tuple[str, bool]:
+    """Rename Python-keyword parameter names so the text parses.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/lfm2_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35342 - [VLM] Route every multimodal processor through the worker pool's call site

- 链接: https://github.com/sgl-project/sglang/pull/35342
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `07570202f0f4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+130/-33，可读 patch 395 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -74,7 +74,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`。
- 代码 diff 细节:
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -74,7 +74,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- 关键代码摘录:

```diff
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -74,7 +74,7 @@ async def process_mm_data_async(
-        mm_items, input_ids, ret = self.process_and_combine_mm_data(
+        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/multimodal/processors/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- 链接: https://github.com/sgl-project/sglang/pull/37087
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/lfm2.py`；关联提交 `e51a3ae65e34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+2898/-1730，可读 patch 5205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _lfm2_overrides，涉及 `_lfm2_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _lfm2_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/lfm2.py
@@ -0,0 +1,20 @@
+"""Config-time override declarations for lfm2.
+Architectures: Lfm2ForCausalLM, Lfm2MoeForCausalLM.
+"""
+from typing import Any
+from sglang.srt.arg_groups.model_override_base import (
+    _register_for,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31041 - [Spec] Add LFM2 and LFM2-MoE DSpark speculative decoding support

- 链接: https://github.com/sgl-project/sglang/pull/31041
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_dspark.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `046454404a2a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+221/-16，可读 patch 488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +115/-4 (119 lines); hunks: -12,12 +12,15; -40,6 +43,7; symbols: forward, register_shortconv_verify_buffers, shortconv_target_verify, Lfm2ShortConv，涉及 `forward, register_shortconv_verify_buffers, shortconv_target_verify`；`python/sglang/srt/models/lfm2_moe.py` modified +68/-4 (72 lines); hunks: -12,7 +12,7; -47,6 +47,10; symbols: __init__, forward，涉及 `__init__, forward`；`python/sglang/srt/models/lfm2_dspark.py` added +16/-0 (16 lines); hunks: -0,0 +1,16; symbols: Lfm2DSparkDraftModel，涉及 `Lfm2DSparkDraftModel`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +115/-4 (119 lines); hunks: -12,12 +12,15; -40,6 +43,7; symbols: forward, register_shortconv_verify_buffers, shortconv_target_verify, Lfm2ShortConv
  - `python/sglang/srt/models/lfm2_moe.py` modified +68/-4 (72 lines); hunks: -12,7 +12,7; -47,6 +47,10; symbols: __init__, forward
  - `python/sglang/srt/models/lfm2_dspark.py` added +16/-0 (16 lines); hunks: -0,0 +1,16; symbols: Lfm2DSparkDraftModel
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -12,12 +12,15 @@
-from typing import Iterable, Optional, Set, Tuple
+from typing import TYPE_CHECKING, Iterable, List, Optional, Set, Tuple
+from sglang.kernels.ops.mamba.causal_conv1d_triton import (
+    causal_conv1d_update as causal_conv1d_update_triton,
+)
@@ -40,6 +43,7 @@
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -12,7 +12,7 @@
-from typing import Iterable, Optional, Set, Tuple
+from typing import Iterable, List, Optional, Set, Tuple
@@ -47,6 +47,10 @@
+from sglang.srt.models.lfm2 import (
+    register_shortconv_verify_buffers,
+    shortconv_target_verify,
diff -- python/sglang/srt/models/lfm2_dspark.py
@@ -0,0 +1,16 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +115/-4; `python/sglang/srt/models/lfm2_moe.py` modified +68/-4; `python/sglang/srt/models/lfm2_dspark.py` added +16/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37504 - [CI] Install sgl-eval from PyPI through the test extra

- 链接: https://github.com/sgl-project/sglang/pull/37504
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `ebfd8c60e53e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+52/-80，可读 patch 480 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4 (8 lines); hunks: -71,26 +71,26 @@ export const config = {；`python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [；`python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [；`python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4 (8 lines); hunks: -71,26 +71,26 @@ export const config = {
  - `python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [
  - `python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [
  - `python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [
  - `python/pyproject_other.toml` modified +1/-0 (1 lines); hunks: -197,6 +197,7 @@ test = [
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -71,26 +71,26 @@ export const config = {
-`# To install sgl-eval: pip install git+https://github.com/sgl-project/sgl-eval
+`# To install sgl-eval: pip install sgl-eval
-`# To install sgl-eval: pip install git+https://github.com/sgl-project/sgl-eval
+`# To install sgl-eval: pip install sgl-eval
-`# To install sgl-eval: pip install git+https://github.com/sgl-project/sgl-eval
+`# To install sgl-eval: pip install sgl-eval
diff -- python/pyproject.toml
@@ -172,11 +172,8 @@ test = [
-  # raises ImportError on 4.7.x), so a `sglang[test]` environment is already
-  # compatible when sgl-eval is installed on top of it.
-  # Do NOT declare sgl-eval itself here: it is git-only, and PyPI rejects any
-  # uploaded distribution whose metadata carries a direct URL requirement.
-  # CUDA CI installs it in scripts/ci/cuda/ci_install_dependency.sh.
+  # raises ImportError on 4.7.x); pinned here so other test deps cannot pull
diff -- python/pyproject_cpu.toml
@@ -109,6 +109,7 @@ test = [
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4
  - runtime: `python/pyproject.toml` modified +6/-5; `python/pyproject_cpu.toml` modified +1/-0; `python/pyproject_npu.toml` modified +1/-0; `python/pyproject_other.toml` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/pyproject.toml`, `python/pyproject_cpu.toml`, `python/pyproject_npu.toml`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37622 - perf(lfm2): fuse gating and short convolution on SM90

- 链接: https://github.com/sgl-project/sglang/pull/37622
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_moe.py`；关联提交 `dc2843801d02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+658/-3，可读 patch 698 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` modified +47/-3 (50 lines); hunks: -17,6 +17,11; -342,9 +347,26 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` modified +47/-3 (50 lines); hunks: -17,6 +17,11; -342,9 +347,26 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -17,6 +17,11 @@
+from sglang.kernels.ops.mamba.lfm_short_conv import (
+    can_dispatch_fused_lfm_short_conv,
+    fused_lfm_short_conv_decode,
+    fused_lfm_short_conv_prefill,
+)
@@ -342,9 +347,26 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +47/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40068 - Read process groups through the runtime context

- 链接: https://github.com/sgl-project/sglang/pull/40068
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `afe71f4b9e9c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 165 个文件，+569/-608，可读 patch 4904 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +1/-2 (3 lines); hunks: -22,7 +22,6; -688,7 +687,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -23,7 +23,6; -598,7 +597,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +1/-2 (3 lines); hunks: -22,7 +22,6; -688,7 +687,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -23,7 +23,6; -598,7 +597,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -22,7 +22,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -688,7 +687,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -23,7 +23,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -598,7 +597,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +1/-2; `python/sglang/srt/models/lfm2_moe.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40651 - [LFM2-VL] Add DSpark speculative decoding

- 链接: https://github.com/sgl-project/sglang/pull/40651
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`；关联提交 `b01961e295db`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-0，可读 patch 15 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +8/-0 (8 lines); hunks: -180,6 +180,14 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, lm_head, set_dflash_layers_to_capture，涉及 `pad_input_ids, get_input_embeddings, lm_head`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +8/-0 (8 lines); hunks: -180,6 +180,14 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, lm_head, set_dflash_layers_to_capture
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -180,6 +180,14 @@ def pad_input_ids(
+    @property
+    def lm_head(self):
+        return self.language_model.lm_head
+    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
+        # Lfm2ForCausalLM applies the HF-layer-k -> "before layer k+1" shift.
+        self.language_model.set_dflash_layers_to_capture(layer_ids)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +8/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- 链接: https://github.com/sgl-project/sglang/pull/40357
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`；关联提交 `b77833c50462`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 64 个文件，+376/-110，可读 patch 1458 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -20,6 +20,7; -170,9 +171,7 @@ def __init__(; symbols: __init__, pad_input_ids，涉及 `__init__, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -20,6 +20,7; -170,9 +171,7 @@ def __init__(; symbols: __init__, pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -20,6 +20,7 @@
+from array import array
@@ -170,9 +171,7 @@ def __init__(
-    def pad_input_ids(
-        self, input_ids: List[int], mm_inputs: MultimodalInputs
-    ) -> List[int]:
+    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- 链接: https://github.com/sgl-project/sglang/pull/40971
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/lfm2.py`；关联提交 `f766397f2eda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+256/-1199，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/lfm2.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for lfm2.
-Architectures: Lfm2ForCausalLM, Lfm2MoeForCausalLM.
-"""
+"""Config-time override declarations for lfm2."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- 链接: https://github.com/sgl-project/sglang/pull/42588
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；关联提交 `64c7f65eaccc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+1244/-738，可读 patch 3897 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +6/-2 (8 lines); hunks: -304,11 +304,15 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -319,11 +319,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +6/-2 (8 lines); hunks: -304,11 +304,15 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -319,11 +319,15 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -304,11 +304,15 @@ def __init__(
-        set_weight_attrs(self.conv_weight, {"weight_loader": sharded_weight_loader(0)})
+        set_weight_attrs(
+            self.conv_weight,
+            {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
+        )
-                self.conv_bias, {"weight_loader": sharded_weight_loader(0)}
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -319,11 +319,15 @@ def __init__(
-        set_weight_attrs(self.conv_weight, {"weight_loader": sharded_weight_loader(0)})
+        set_weight_attrs(
+            self.conv_weight,
+            {"weight_loader": sharded_weight_loader(0, parallel_group="tp")},
+        )
-                self.conv_bias, {"weight_loader": sharded_weight_loader(0)}
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +6/-2; `python/sglang/srt/models/lfm2_moe.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43939 - Reuse Hugging Face LFM2-MoE configuration

- 链接: https://github.com/sgl-project/sglang/pull/43939
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2_moe.py`；关联提交 `40f5d9411f0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-109，可读 patch 135 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109 (115 lines); hunks: -10,117 +10,19; -183,10 +85,5 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, mamba2_cache_params，涉及 `Lfm2MoeConfig, __init__, full_attention_layer_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109 (115 lines); hunks: -10,117 +10,19; -183,10 +85,5 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, mamba2_cache_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/lfm2_moe.py
@@ -10,117 +10,19 @@
-"""LFM2-MoE (Liquid Foundation Model 2 - Mixture of Experts) configuration
-Note: HF transformers has Lfm2MoeConfig in v5.0.0rc2 (unreleased).
-Once released, we could inherit from it like Lfm2Config does with HFLfm2Config.
-For now, we define a standalone config to support the model immediately.
-"""
+"""LFM2-MoE configuration with SGLang hybrid-cache properties."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- 链接: https://github.com/sgl-project/sglang/pull/44845
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`；关联提交 `e01dfd3cbc53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 60 个文件，+424/-280，可读 patch 1714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -32,8 +32,8; -172,8 +172,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_input_embeddings，涉及 `__init__, pad_input_ids, get_input_embeddings`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -32,8 +32,8; -172,8 +172,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_input_embeddings
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -32,8 +32,8 @@
-    MultiModalityDataPaddingPatternMultimodalTokens,
+    pad_mm_tokens,
@@ -172,8 +172,7 @@ def __init__(
-        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
-        result = pattern.pad_input_tokens(input_ids, mm_inputs)
+        result = pad_mm_tokens(input_ids, mm_inputs)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- 链接: https://github.com/sgl-project/sglang/pull/44993
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_moe.py`；关联提交 `4f8f06faf3ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+2599/-372，可读 patch 4583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -162,6 +162,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -162,6 +162,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -162,6 +162,7 @@ def __init__(
+        self.topk.bind_runner_backend(self.experts.runner_backend)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46859 - [Doc] cookbook: Add LFM3 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/46859
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`, `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；关联提交 `33e8e0fabd24`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+820/-2，可读 patch 846 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0 (468 lines); hunks: -0,0 +1,468；`docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33；`docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317；`docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0 (468 lines); hunks: -0,0 +1,468
  - `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33
  - `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm3.jsx
@@ -0,0 +1,468 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// LFM3 note: both variants run on ONE GPU (TP=1, TP=2 verified on the text
+// model), so the matrix is hw × variant only (single quant / strategy /
+// nodes). The attention backend resolves to flashinfer via the LFM3 model
diff -- docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx
@@ -0,0 +1,33 @@
+// One entry per cell `match` tuple (same 5 keys as the config cells). A bare
+// `match` stub renders as "pending". GSM8K: sgl-eval full 1319 (temp 1.0,
+// top_p 0.95), measured through SGLang on H200 — 93.63% with 100% stop rate,
+// 0 truncated, 1319/1319 completions.
+export const benchmarks = [
+  {
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -0,0 +1,317 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0; `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -35,10 +35,8；`python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -14,8 +14,9。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -35,10 +35,8
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -14,8 +14,9
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -35,10 +35,8 @@
-from sglang.srt.managers.schedule_batch import (
-    MultimodalDataItem,
-    MultimodalInputs,
-)
+from sglang.srt.managers.req_types import MultimodalDataItem
+from sglang.srt.managers.schedule_batch import MultimodalInputs
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -14,8 +14,9 @@
-from sglang.srt.managers.schedule_batch import Modality, MultimodalProcessorOutput
+from sglang.srt.managers.req_types import MultimodalProcessorOutput
+from sglang.srt.multimodal.modality import Modality
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-4; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5；`docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ export const config = {；`python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19；`python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ export const config = {
  - `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19
  - `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0
  - `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx
@@ -1,5 +1,5 @@
-// measured with python3 -m sglang.bench_serving on Modal cloud GPUs (one GPU,
+// measured with python3 -m sglang.benchmark.serving on Modal cloud GPUs (one GPU,
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -62,7 +62,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -91,7 +91,11 @@
-from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
+from sglang.srt.layers.linear import (
+    ColumnParallelLinear,
+    ReplicatedLinear,
+    RowParallelLinear,
+)
diff -- python/sglang/srt/layers/attention/nsa/__init__.py
@@ -1,11 +0,0 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +14/-11; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/transform_index.py` removed +0/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py`, `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- 链接: https://github.com/sgl-project/sglang/pull/48087
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_vl.py`；关联提交 `751fa99d7e9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 134 个文件，+646/-672，可读 patch 2382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_vl.py` modified +1/-2 (3 lines); hunks: -35,8 +35,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-2 (3 lines); hunks: -35,8 +35,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -35,8 +35,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_vl.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +2/-1 (3 lines); hunks: -38,6 +38,8; -50,7 +52,6；`python/sglang/srt/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -41,6 +41,8; -56,7 +58,6; symbols: Lfm2MoeMLP，涉及 `Lfm2MoeMLP`；`python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -31,6 +31,7; -40,7 +41,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +2/-1 (3 lines); hunks: -38,6 +38,8; -50,7 +52,6
  - `python/sglang/srt/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -41,6 +41,8; -56,7 +58,6; symbols: Lfm2MoeMLP
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -31,6 +31,7; -40,7 +41,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -38,6 +38,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -50,7 +52,6 @@
-from sglang.srt.utils import add_prefix, make_layers, set_weight_attrs
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -41,6 +41,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -56,7 +58,6 @@
-from sglang.srt.utils import add_prefix, make_layers, set_weight_attrs
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -31,6 +31,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -40,7 +41,6 @@
-from sglang.srt.utils import add_prefix
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-1; `python/sglang/srt/models/lfm2_moe.py` modified +2/-1; `python/sglang/srt/models/lfm2_vl.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_vl.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- 链接: https://github.com/sgl-project/sglang/pull/50671
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；关联提交 `b947a615f62b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 170 个文件，+2180/-4980，可读 patch 7906 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4 (8 lines); hunks: -112,10 +112,10 @@ sgl-eval run gsm8k \\；`python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results，涉及 `_start_sidecar_server, _add_metrics_routes, metrics_handler`；`python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest，涉及 `BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields`；`python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate，涉及 `get_all_child_pids, _resolve_routed_dp_rank, generate`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4 (8 lines); hunks: -112,10 +112,10 @@ sgl-eval run gsm8k \\
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
  - `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate
  - `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -260,7 +261,7 @@ def extract_custom_labels(self, raw_request):; symbols: extract_custom_labels, extract_routing_key, extract_routed_dp_rank_from_header
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm3.jsx
@@ -112,10 +112,10 @@ sgl-eval run gsm8k \\
-`python3 -m sglang_router.launch_router \\
-  --pd-disaggregation \\
-  --prefill http://<prefill-host>:{{PREFILL_PORT}} 8998 \\
-  --decode http://<decode-host>:{{DECODE_PORT}} \\
+`sgl-router \\
+  --model-id {{MODEL_NAME}} \\
diff -- python/sglang/srt/entrypoints/grpc_server.py
@@ -1,271 +0,0 @@
-"""
-Thin gRPC server wrapper — delegates to smg-grpc-servicer package.
-A lightweight HTTP sidecar is started alongside the gRPC server to expose:
-- /metrics (Prometheus, when --enable-metrics is set)
-- /start_profile, /stop_profile (profiling control)
-The sidecar is started on --smg-http-sidecar-port (default: --port + 1)
diff -- python/sglang/srt/entrypoints/openai/protocol.py
@@ -369,20 +369,6 @@ class BatchResponse(BaseModel):
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1; `python/sglang/srt/entrypoints/EngineBase.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46858 - [Feat] lfm3: Add text, vision, audio and Omni support

- 链接: https://github.com/sgl-project/sglang/pull/46858
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/lfm3.py`, `python/sglang/srt/configs/lfm3.py`, `python/sglang/srt/configs/lfm3_audio.py`, `python/sglang/srt/configs/lfm3_omni.py`, `python/sglang/srt/configs/lfm3_vl.py` 等 15 个文件；关联提交 `47361c57be9f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+3424/-8，可读 patch 3590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm3.py` added +968/-0 (968 lines); hunks: -0,0 +1,968; symbols: _lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch, _ones_flags，涉及 `_lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch`；`python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: ViT, _apply_rope_2d, Lfm3VlVisionMLP, __init__，涉及 `ViT, _apply_rope_2d, Lfm3VlVisionMLP`；`python/sglang/srt/models/lfm3_audio.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Lfm3AudioDownsampler, __init__, forward, Lfm3AudioLfmEncoder，涉及 `Lfm3AudioDownsampler, __init__, forward`；`python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload, process_mm_data，涉及 `Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm3.py` added +968/-0 (968 lines); hunks: -0,0 +1,968; symbols: _lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch, _ones_flags
  - `python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: ViT, _apply_rope_2d, Lfm3VlVisionMLP, __init__
  - `python/sglang/srt/models/lfm3_audio.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Lfm3AudioDownsampler, __init__, forward, Lfm3AudioLfmEncoder
  - `python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload, process_mm_data
  - `python/sglang/srt/models/lfm3_vl.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: Lfm3VisionFeaturesMixin, _visual_features, _as_tensor, get_image_feature
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm3.py
@@ -0,0 +1,968 @@
+"""
+LFM3 (Liquid Foundation Model 3) implementation for SGLang.
+Hybrid architecture with three layer flavors:
+  - `full_attention`: GQA with partial-RoPE (global rope_theta, e.g. 1e6)
+  - `sliding_attention`: GQA with full-RoPE (SWA rope_theta, e.g. 1e4)
+                        + RadixAttention sliding_window_size
diff -- python/sglang/srt/models/lfm3_vl_vision.py
@@ -0,0 +1,563 @@
+"""
+LFM3-VL vision tower (the LFM2.5-230M-class ViT) and vision->language projector.
+Not a SigLIP2 NaFlex tower like LFM2-VL's: this encoder is a Liquid hybrid built
+from the LFM3 operator alphabet -- 8 gated depthwise 3x3 conv2d layers over the
+(h, w) patch grid interleaved with 6 bidirectional GQA layers (16 q / 8 kv, per-head
+q/k RMSNorm, 2D RoPE). Patch embedding is a plain `Linear` over Qwen2-VL-preprocessed
diff -- python/sglang/srt/models/lfm3_audio.py
@@ -0,0 +1,237 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm3.py` added +968/-0; `python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0; `python/sglang/srt/models/lfm3_audio.py` added +237/-0; `python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0; `python/sglang/srt/models/lfm3_vl.py` added +183/-0; `python/sglang/srt/configs/lfm3.py` added +147/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm3.py`, `python/sglang/srt/models/lfm3_vl_vision.py`, `python/sglang/srt/models/lfm3_audio.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- 链接: https://github.com/sgl-project/sglang/pull/51074
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `7946e589c54d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 392 个文件，+1478/-2385，可读 patch 10590 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6 (12 lines); hunks: -244,10 +244,10 @@ sgl-eval run aime25 \\; -260,10 +260,10 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ The Deploy panel above covers the eight serving variants; **...；`python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request，涉及 `parse_function_call_request`；`python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend，涉及 `create_qsa_backend, _create_nsa_compat, create_dsv4_backend`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6 (12 lines); hunks: -244,10 +244,10 @@ sgl-eval run aime25 \\; -260,10 +260,10 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ The Deploy panel above covers the eight serving variants; **...
  - `python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request
  - `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend
  - `python/sglang/srt/entrypoints/engine.py` modified +7/-1 (8 lines); hunks: -143,7 +143,12; -311,6 +316,7 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -244,10 +244,10 @@ sgl-eval run aime25 \\
-        "SGLANG_USE_CUDA_IPC_TRANSPORT=1",
+        "--mm-feature-transport cuda_ipc",
@@ -260,10 +260,10 @@ sgl-eval run aime25 \\
-        "SGLANG_USE_CUDA_IPC_TRANSPORT=1",
+        "--mm-feature-transport cuda_ipc",
@@ -361,10 +361,10 @@ sgl-eval run aime25 \\
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -214,7 +214,7 @@ The Deploy panel above covers the eight serving variants; **LFM2.5-1.2B-JP** (or
-- **VL multimodal feature transport**: the generator launches the VL models with `SGLANG_USE_CUDA_IPC_TRANSPORT=1 SGLANG_USE_IPC_POOL_HANDLE_CACHE=1`. The first moves the processo
+- **VL multimodal feature transport**: the generator launches the VL models with `--mm-feature-transport cuda_ipc` and `SGLANG_USE_IPC_POOL_HANDLE_CACHE=1`. The first moves the pr
diff -- python/sglang/srt/entrypoints/http_server.py
@@ -1750,18 +1750,18 @@ async def parse_function_call_request(
+        if text_parser is None:
+            # 1) Initialize the parser based on the request body
+            parser = FunctionCallParser(
+                tools=obj.tools,
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1
  - runtime: `python/sglang/srt/entrypoints/http_server.py` modified +7/-7; `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12; `python/sglang/srt/entrypoints/engine.py` modified +7/-1; `python/sglang/srt/function_call/function_call_parser.py` modified +5/-3; `python/sglang/srt/models/sarvam_moe.py` modified +1/-4; `python/sglang/srt/multimodal/token_space_mm_process/serving_processor.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/entrypoints/engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-230M.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-350M.json` 等 10 个文件；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13；`python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13；`python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0 (5 lines); hunks: -0,0 +1,5；`python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0 (5 lines); hunks: -0,0 +1,5。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13
  - `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json
@@ -0,0 +1,13 @@
+[
+  {"hw":"h200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=h200&variant=1.7b&quant=bf16&strate
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=h100&variant=1.7b&quant=bf16&stra
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=b200&variant=1.7b&quant=bf16&stra
+  {"hw":"b300","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=b300&variant=1.7b&quant=bf16&stra
+  {"hw":"gb200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=gb200&variant=1.7b&quant=bf16&st
diff -- python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json
@@ -0,0 +1,13 @@
+[
+  {"hw":"h200","mode":"balanced","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=h200&variant=vl&quant=bf16&strategy
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=h100&variant=vl&quant=bf16&strate
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=b200&variant=vl&quant=bf16&strate
+  {"hw":"b300","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=b300&variant=vl&quant=bf16&strate
+  {"hw":"gb200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM3#hw=gb200&variant=vl&quant=bf16&stra
diff -- python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json
@@ -0,0 +1,5 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0; `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-230M.json` added +5/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json`, `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51517 - [Fix] cli: resync Cookbook command registry with main

- 链接: https://github.com/sgl-project/sglang/pull/51517
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json`；关联提交 `33315670abdc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+93/-34，可读 patch 203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5；`python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
- 关键代码摘录:

```diff
diff -- python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json
@@ -1,5 +1,5 @@
-  {"hw":"h100","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
-  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
-  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
+  {"hw":"h100","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=h
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=h
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=b
diff -- python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json
@@ -1,5 +1,5 @@
-  {"hw":"h100","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
-  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
-  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_CUDA_IPC_TRANSPORT":"1","SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook
+  {"hw":"h100","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=h
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=h
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{"SGLANG_USE_IPC_POOL_HANDLE_CACHE":"1"},"url":"https://docs.sglang.io/cookbook/autoregressive/LiquidAI/LFM2.5#hw=b
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3; `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12 (17 lines); hunks: -799,7 +799,6 @@ def parse_streaming_increment(; -824,17 +823,7 @@ def parse_streaming_increment(; symbols: parse_streaming_increment，涉及 `parse_streaming_increment`；`python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5 (13 lines); hunks: -59,15 +59,18 @@ async def process_mm_data_async(; symbols: process_mm_data_async，涉及 `process_mm_data_async`；`python/sglang/srt/configs/lfm2.py` modified +0/-3 (3 lines); hunks: -18,7 +18,6; -27,8 +26,6; symbols: Lfm2Config，涉及 `Lfm2Config`；`python/sglang/srt/configs/lfm2_vl.py` modified +0/-3 (3 lines); hunks: -16,13 +16,10; symbols: Lfm2VlConfig，涉及 `Lfm2VlConfig`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12 (17 lines); hunks: -799,7 +799,6 @@ def parse_streaming_increment(; -824,17 +823,7 @@ def parse_streaming_increment(; symbols: parse_streaming_increment
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5 (13 lines); hunks: -59,15 +59,18 @@ async def process_mm_data_async(; symbols: process_mm_data_async
  - `python/sglang/srt/configs/lfm2.py` modified +0/-3 (3 lines); hunks: -18,7 +18,6; -27,8 +26,6; symbols: Lfm2Config
  - `python/sglang/srt/configs/lfm2_vl.py` modified +0/-3 (3 lines); hunks: -16,13 +16,10; symbols: Lfm2VlConfig
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -799,7 +799,6 @@ def parse_streaming_increment(
-        partial_eot = self._ends_with_partial_token(self._buffer, self.eot_token)
@@ -824,17 +823,7 @@ def parse_streaming_increment(
-            # No end token yet - check if we might have a partial one
-            if partial_eot:
-                # Hold back the partial token, but we need to keep buffering
-                # Just emit any normal text before the tool call
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -59,15 +59,18 @@ async def process_mm_data_async(
+        if audio_data or getattr(request_obj, "video_data", None):
+            raise ValueError("LFM2-VL only supports image media inputs")
-            return {
-                "input_ids": input_ids.squeeze(0).tolist(),
-                "mm_items": [],
-                "im_token_id": self.IMAGE_TOKEN_ID,
diff -- python/sglang/srt/configs/lfm2.py
@@ -18,7 +18,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5; `python/sglang/srt/configs/lfm2.py` modified +0/-3; `python/sglang/srt/configs/lfm2_vl.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`, `python/sglang/srt/configs/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #52305 - [Fix] compressed-tensors: Expand fused layers in the ignore list without a packed_modules_mapping

- 链接: https://github.com/sgl-project/sglang/pull/52305
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2_moe.py`；关联提交 `6d4f5750618f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+430/-43，可读 patch 591 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2_moe.py` modified +22/-2 (24 lines); hunks: -12,6 +12,7; -57,8 +58,13; symbols: Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__, load_weights，涉及 `Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2_moe.py` modified +22/-2 (24 lines); hunks: -12,6 +12,7; -57,8 +58,13; symbols: Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -12,6 +12,7 @@
+import re
@@ -57,8 +58,13 @@
+from sglang.srt.models.utils import WeightsMapper
+# The checkpoint names the dense MLP's down projection w2.
+_CKPT_DENSE_DOWN_PROJ = "feed_forward.w2"
+_DENSE_DOWN_PROJ = "feed_forward.down_proj"
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +22/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47370 - [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs

- 链接: https://github.com/sgl-project/sglang/pull/47370
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `f0df902bf48b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+340/-50，可读 patch 866 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1 (90 lines); hunks: -14,7 +14,9 @@ export const config = {; -157,6 +159,92 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1 (90 lines); hunks: -14,7 +14,9 @@ export const config = {; -157,6 +159,92 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -14,7 +14,9 @@ export const config = {
-  supportedHardware: ["h100", "h200", "b200"],
+  supportedHardware: ["h100", "h200", "b200", "arc_b"],
+  hardware: [{ id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" }],
+  runModes: (selection) => selection.hw === "arc_b" ? ["python"] : ["python", "docker"],
@@ -157,6 +159,92 @@ sgl-eval run aime25 \\
+    {
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7；`docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- 链接: https://github.com/sgl-project/sglang/pull/55842
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm3.py`；关联提交 `a64280166190`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+854/-1102，可读 patch 2985 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm3.py` modified +1/-1 (2 lines); hunks: -43,6 +43,7; -67,7 +68,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm3.py` modified +1/-1 (2 lines); hunks: -43,6 +43,7; -67,7 +68,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm3.py
@@ -43,6 +43,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -67,7 +68,6 @@
-from sglang.srt.models.utils import apply_qk_norm
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm3.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54336 - [Fix] lfm2_moe: Write back ShortConv state in the first prefill tile

- 状态/时间: merged / 2026-12-07T08:18:36Z
- 已逐行审阅两个变更文件的完整 diff，共 246 行，+183/−21。[SGLang PR #54336](https://github.com/sgl-project/sglang/pull/54336)

续写的 chunk 跨多个 token tile 时，末尾 CTA 可能先覆写缓存的两个门控输入，开头 CTA 随后读到本次 chunk 自己的尾部。即使最后的状态正确，前两个 token 的输出也会随 CTA 调度顺序变化。

在 `kernels/ops/mamba/lfm_short_conv.py` 的 `_lfm_short_conv_prefill_kernel` 中，第零个 token tile 从当前 chunk 最后两行输入计算新状态。单 token 续写直接把最近的历史 BF16 值复制到较旧槽位。CTA 内 barrier 确保先读完历史再写回。`Lfm2MoeShortConv.forward` 在满足 fused prefill 条件且具有前缀元数据时走这条路径。[固定版本调用方](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/lfm2_moe.py#L395-L413)

```python
tl.debug_barrier()
tl.store(state_ptr + state_base, final_prev, mask=final_mask)
```

`test/registered/kernels/ops/mamba/test_lfm_short_conv.py` 的 `test_prefill_tail_before_head` 将 65 个 token 按 tile 2、0、1 的顺序执行，同时检查前两个输出 (−23, −1) 和最终状态 (2, 2)。另两项测试比较分块续写与整段卷积，并在更换输入后重放 CUDA Graph，按位检查 BF16 历史状态中的负零。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #56623 - [Fix] linear-attn: Write verify scratch at PP-stable rows in Mamba2, LFM2 and Lightning

- 链接: https://github.com/sgl-project/sglang/pull/56623
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/lfm2.py`；关联提交 `d6d3bbaa4125`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+427/-18，可读 patch 553 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/lfm2.py` modified +8/-5 (13 lines); hunks: -240,10 +240,13 @@ def shortconv_target_verify(; -252,7 +255,7 @@ def shortconv_target_verify(; symbols: shortconv_target_verify，涉及 `shortconv_target_verify`。
- 代码 diff 细节:
  - `python/sglang/srt/models/lfm2.py` modified +8/-5 (13 lines); hunks: -240,10 +240,13 @@ def shortconv_target_verify(; -252,7 +255,7 @@ def shortconv_target_verify(; symbols: shortconv_target_verify
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -240,10 +240,13 @@ def shortconv_target_verify(
-    if conv._intermediate_state_indices.shape[0] < bs:
-        conv._intermediate_state_indices = torch.arange(
-            bs, dtype=torch.int32, device=Bx.device
-        )
+    scratch_rows = meta.verify_scratch_rows
+    if scratch_rows is None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/lfm2.py` modified +8/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/lfm2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56374 - [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3

- 链接: https://github.com/sgl-project/sglang/pull/56374
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；关联提交 `3cb2ac5a0e30`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+115/-10，可读 patch 275 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4 (44 lines); hunks: -15,7 +15,11 @@ export const config = {; -82,7 +86,7 @@ sgl-eval run gsm8k \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4 (44 lines); hunks: -15,7 +15,11 @@ export const config = {; -82,7 +86,7 @@ sgl-eval run gsm8k \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm3.jsx
@@ -15,7 +15,11 @@ export const config = {
-    "mi300x", "mi325x", "mi350x", "mi355x",
+    "mi300x", "mi325x", "mi350x", "mi355x", "xeon",
+  ],
+  hardware: [
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
@@ -82,7 +86,7 @@ sgl-eval run gsm8k \\
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- 链接: https://github.com/sgl-project/sglang/pull/57391
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `c1e8dcc57aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 352 个文件，+8440/-8966，可读 patch 17764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5；`docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ export const config = {；`python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10；`python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx
@@ -1,5 +1,5 @@
-// measured with python3 -m sglang.benchmark.serving on Modal cloud GPUs (one GPU,
+// measured with python3 -m sglang.benchmark.server_traffic on Modal cloud GPUs (one GPU,
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -64,7 +64,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
+`python3 -m sglang.benchmark.server_traffic \\
diff -- python/sglang/srt/models/torch_native_llama.py
@@ -30,10 +30,10 @@
-An end-to-end example can be found in `python/sglang/benchmark/one_batch.py`.
+An end-to-end example can be found in `python/sglang/benchmark/model_batch.py`.
-$ python3 -m sglang.benchmark.one_batch --correct \
+$ python3 -m sglang.benchmark.model_batch --correct \
diff -- python/sglang/srt/models/zaya.py
@@ -497,7 +497,7 @@ def __init__(
-        # (1.6-2.25x slower than ReplicatedLinear in bench_one_batch), so the
+        # (1.6-2.25x slower than ReplicatedLinear in model_batch), so the
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- 链接: https://github.com/sgl-project/sglang/pull/54831
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；关联提交 `4629df29925d`
- 自动提取（不是人工审计）: GitHub files API，128 个文件，+1671/-381，可读补丁 2898 行。

- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: LFM3

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -2,6 +2,7 @@
+capabilities: [vlm, mllm, vqa]
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -3,6 +3,7 @@ title: LFM3
+capabilities: [vlm, mllm, vqa, video-understanding]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +3/-1 (4 lines); hunks: -2,9 +2,11
- `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: LFM3

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -2,9 +2,11 @@
-capabilities: [vlm, mllm, vqa]
+capabilities: [vlm, mllm, vqa, moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -3,9 +3,11 @@ title: LFM3
-capabilities: [vlm, mllm, vqa, video-understanding]
+capabilities: [vlm, mllm, vqa, video-understanding, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #56776 - [Doc] [Intel] cookbook: Add Intel Arc B-Series (BMG) configs for LiquidAI LFM2.5 and LFM3

- 链接: https://github.com/sgl-project/sglang/pull/56776
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；关联提交 `7da648775cf2`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+69/-10，可读补丁 209 行。

- `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +38/-3 (41 lines); hunks: -15,11 +15,12 @@ export const config = {; -86,7 +87,7 @@ sgl-eval run gsm8k \\
- `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +31/-7 (38 lines); hunks: -152,6 +152,7 @@ sgl-eval run aime25 \\; -161,86 +162,109 @@ sgl-eval run aime25 \\

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm3.jsx
@@ -15,11 +15,12 @@ export const config = {
-    "mi300x", "mi325x", "mi350x", "mi355x", "xeon",
+    "mi300x", "mi325x", "mi350x", "mi355x", "xeon", "arc_b",
+    { id: "arc_b", label: "BMG", vram: "GPU", vendor: "intel" },
@@ -86,7 +87,7 @@ sgl-eval run gsm8k \\
-  runModes: (s) => (["mi300x", "mi325x", "mi350x", "mi355x", "xeon"].includes(s.hw)
+  runModes: (s) => (["mi300x", "mi325x", "mi350x", "mi355x", "xeon", "arc_b"].includes(s.hw)
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -152,6 +152,7 @@ sgl-eval run aime25 \\
+      showWhen: (base) => base.hw !== "arc_b",
@@ -161,86 +162,109 @@ sgl-eval run aime25 \\
-      verified: false,
+      verified: true,
+        "--trust-remote-code",
+        "--tp 1",
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

- `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +2/-2 (4 lines); hunks: -61,7 +61,7 @@ export const config = {; -107,7 +107,7 @@ sgl-eval run aime25 \\
- `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +2/-2 (4 lines); hunks: -114,7 +114,7 @@ sgl-eval run gsm8k \\; -132,7 +132,7 @@ sgl-eval run gsm8k \\
- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +4/-4 (8 lines); hunks: -72,9 +72,9 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm...; -92,7 +92,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +4/-4 (8 lines); hunks: -55,9 +55,9 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm...; -78,7 +78,7 @@ import { Playground } from "/src/snippets/_playground.jsx";

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -61,7 +61,7 @@ export const config = {
-  // Reproduce commands for the Benchmark card's "⚡ Reproduce" modal.
+  // Reproduce commands for the Benchmark card's "Reproduce" modal.
@@ -107,7 +107,7 @@ sgl-eval run aime25 \\
-  // The eval set rendered in the benchmark card + "⚡ Reproduce" (the engine
+  // The eval set rendered in the benchmark card + "Reproduce" (the engine
diff -- docs/src/snippets/configs/LiquidAI/lfm3.jsx
@@ -114,7 +114,7 @@ sgl-eval run gsm8k \\
-        { id: "nixl",     label: "NiXL" },
+        { id: "nixl",     label: "NIXL" },
@@ -132,7 +132,7 @@ sgl-eval run gsm8k \\
-        { id: "nixl",     label: "NiXL" },
+        { id: "nixl",     label: "NIXL" },
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -72,9 +72,9 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx
-    <li style={{marginBottom: "0.2rem"}}><strong>⧉ Copy</strong> — copies the current command (with whichever framing is active) to your clipboard.</li>
-    <li style={{marginBottom: "0.2rem"}}><strong>$ cURL</strong> — a sample request against <code>localhost:30000</code> to confirm the server is up.</li>
```

### PR #59225 - [Doc] docs: Polish site-wide layout, accessibility, icons, and configs

- 链接: https://github.com/sgl-project/sglang/pull/59225
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`；关联提交 `5c9fe937312f`
- 自动提取（不是人工审计）: GitHub files API，129 个文件，+2562/-1586，可读补丁 8848 行。

- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +2/-2 (4 lines); hunks: -68,7 +68,7 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm...; -91,7 +91,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +2/-2 (4 lines); hunks: -51,7 +51,7 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm...; -77,7 +77,7 @@ import { Playground } from "/src/snippets/_playground.jsx";

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -68,7 +68,7 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx
-<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
+<div className="sg-muted-note">
@@ -91,7 +91,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
+<div className="sg-muted-note">
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -51,7 +51,7 @@ import { benchmarks } from "/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx";
-<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
+<div className="sg-muted-note">
@@ -77,7 +77,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-<div style={{fontSize: "0.85em", lineHeight: "1.55", color: "#6b7280", margin: "0.5rem 0 1rem 0"}}>
+<div className="sg-muted-note">
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- 链接: https://github.com/sgl-project/sglang/pull/58324
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `7ee124b5277c`
- 自动提取（不是人工审计）: GitHub files API，57 个文件，+158/-136，可读补丁 846 行。

- `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +3/-3 (6 lines); hunks: -137,9 +137,9 @@ sgl-eval run aime25 \\
- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +2/-2 (4 lines); hunks: -38,7 +38,7 @@ Then run the **Python** output of the command panel below in t...; -50,7 +50,7 @@ docker run --gpus all \
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -137,9 +137,9 @@ sgl-eval run aime25 \\
-    h100: "lmsysorg/sglang:dev-cu13",
-    h200: "lmsysorg/sglang:dev-cu13",
-    b200: "lmsysorg/sglang:dev-cu13",
+    h100: "lmsysorg/sglang-nightly:dev-cu13",
+    h200: "lmsysorg/sglang-nightly:dev-cu13",
+    b200: "lmsysorg/sglang-nightly:dev-cu13",
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -38,7 +38,7 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev-cu13
+docker pull lmsysorg/sglang-nightly:dev-cu13
@@ -50,7 +50,7 @@ docker run --gpus all \
-    lmsysorg/sglang:dev-cu13 \
+    lmsysorg/sglang-nightly:dev-cu13 \
diff -- python/sglang/srt/mem_cache/storage/flexkv/README.md
@@ -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.
-* `lmsysorg/sglang:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/models/lfm2.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/configs/lfm2.py` modified +1/-20 (21 lines); hunks: -24,7 +24,6; -68,25 +67,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2Config, mamba2_cache_params
- `python/sglang/srt/configs/lfm2_vl.py` modified +1/-20 (21 lines); hunks: -18,7 +18,6; -72,25 +71,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2VlConfig, mamba2_cache_params
- `python/sglang/srt/configs/lfm2_moe.py` modified +1/-15 (16 lines); hunks: -18,7 +18,6; -62,20 +61,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, mamba2_cache_params
- `python/sglang/srt/models/lfm2.py` modified +3/-10 (13 lines); hunks: -47,6 +47,7; -634,11 +635,7 @@ def forward(; symbols: forward, load_weights

```diff
diff -- python/sglang/srt/configs/lfm2.py
@@ -24,7 +24,6 @@
-from sglang.srt.runtime_context import get_parallel
@@ -68,25 +67,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        # get_parallel().attn_tp_size requires initialization, default to 1 if not available
-        try:
-            tp_size = get_parallel().attn_tp_size
-        except (AssertionError, RuntimeError):
diff -- python/sglang/srt/configs/lfm2_vl.py
@@ -18,7 +18,6 @@
-from sglang.srt.runtime_context import get_parallel
@@ -72,25 +71,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-        # get_parallel().attn_tp_size requires initialization, default to 1 if not available
-        try:
-            tp_size = get_parallel().attn_tp_size
-        except (AssertionError, RuntimeError):
diff -- python/sglang/srt/configs/lfm2_moe.py
@@ -18,7 +18,6 @@
```

### PR #60045 - [CI] docker: Drop redundant CUDA suffixes from nightly and stable image tags

- 链接: https://github.com/sgl-project/sglang/pull/60045
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`；关联提交 `9900208af462`
- 自动提取（不是人工审计）: GitHub files API，17 个文件，+74/-127，可读补丁 523 行。

- `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +3/-3 (6 lines); hunks: -137,9 +137,9 @@ sgl-eval run aime25 \\
- `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +3/-3 (6 lines); hunks: -35,10 +35,10 @@ Then run the **Python** output of the command panel below in...; -50,7 +50,7 @@ docker run --gpus all \

```diff
diff -- docs/src/snippets/configs/LiquidAI/lfm2.5.jsx
@@ -137,9 +137,9 @@ sgl-eval run aime25 \\
-    h100: "lmsysorg/sglang-nightly:dev-cu13",
-    h200: "lmsysorg/sglang-nightly:dev-cu13",
-    b200: "lmsysorg/sglang-nightly:dev-cu13",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
+    b200: "lmsysorg/sglang-nightly:dev",
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -35,10 +35,10 @@ Then run the **Python** output of the command panel below in that environment.
-LFM2.5 support ships in the pinned SGLang dev image:
+LFM2.5 support ships in the SGLang nightly image.
-docker pull lmsysorg/sglang-nightly:dev-cu13
+docker pull lmsysorg/sglang-nightly:dev
@@ -50,7 +50,7 @@ docker run --gpus all \
-    lmsysorg/sglang-nightly:dev-cu13 \
```

### PR #60271 - [Refactor] env: Remove redundant runtime switches and unused private arguments

- 链接: https://github.com/sgl-project/sglang/pull/60271
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/lfm3.py`；关联提交 `2bc4165345a5`
- 自动提取（不是人工审计）: GitHub files API，321 个文件，+1749/-2781，可读补丁 11192 行。

- `python/sglang/srt/arg_groups/model_overrides/lfm3.py` modified +1/-2 (3 lines); hunks: -34,8 +34,7 @@ def _lfm3_overrides(server_args: Any, hf_config: Any) -> dict:; symbols: _lfm3_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/lfm3.py
@@ -34,8 +34,7 @@ def _lfm3_overrides(server_args: Any, hf_config: Any) -> dict:
-        if not envs.SGLANG_FLASHINFER_USE_PAGED.is_set():
-            envs.SGLANG_FLASHINFER_USE_PAGED.set(True)
+        if envs.SGLANG_FLASHINFER_USE_PAGED.set_if_unset(True):
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
