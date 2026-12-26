# SGLang LiquidAI LFM2/LFM3 Model PR Optimization History

## Reusing convolution state on an LFM2 prefill

[LFM2 PR #24717](https://github.com/sgl-project/sglang/pull/24717) merged on 2026-05-14 UTC. Reviewed all 53 diff lines across `models/lfm2.py` and `models/lfm2_moe.py` (+6/−2).

A state-cache row can still contain the previous request's convolution history. Its slot index alone cannot distinguish a new sequence from one that continues a cached prefix. The patch passes `has_initial_state = forward_batch.extend_prefix_lens > 0` into the prefill convolution, slicing the mask to the first row in the single-sequence branch. The current shared short-convolution backend prepares that same predicate, which the LFM2 dense and MoE callers consume as metadata. To validate, reuse a dirty state slot for a zero-prefix request and separately resume a genuine nonzero prefix; compare both against isolated reference runs. A fresh slot alone cannot expose the bug. This PR covers LFM2. [Current metadata](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/layers/attention/linear/short_conv_backend.py) · [Dense caller](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/lfm2.py) · [MoE caller](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/lfm2_moe.py)

## Implementation File Coverage

| File | Git-traced PRs |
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

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 65
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 65
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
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

## Per-PR Diff Audit Cards

### PR #16890 - Add Liquid Foundation Model (LFM2)

- Link: https://github.com/sgl-project/sglang/pull/16890
- Status/date: merged / 2026-01-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/models/lfm2.py`; associated commits `d6e2b88288ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1493/-7, 1604 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` added +566/-0 (566 lines); hunks: -0,0 +1,566; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP, touching `Lfm2RMSNorm, __init__, forward`; `python/sglang/srt/function_call/lfm2_detector.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: Lfm2Detector, __init__, has_tool_call, _get_parameter_value, touching `Lfm2Detector, __init__, has_tool_call`; `python/sglang/srt/configs/lfm2.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Lfm2Config, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size, touching `Lfm2Config, full_attention_layer_ids, linear_layer_ids`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` added +566/-0 (566 lines); hunks: -0,0 +1,566; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP
  - `python/sglang/srt/function_call/lfm2_detector.py` added +387/-0 (387 lines); hunks: -0,0 +1,387; symbols: Lfm2Detector, __init__, has_tool_call, _get_parameter_value
  - `python/sglang/srt/configs/lfm2.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: Lfm2Config, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` added +566/-0; `python/sglang/srt/function_call/lfm2_detector.py` added +387/-0; `python/sglang/srt/configs/lfm2.py` added +102/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/configs/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17626 - Lazy import torchao

- Link: https://github.com/sgl-project/sglang/pull/17626
- Status/date: merged / 2026-01-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`; associated commits `56e6652d1d3f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +5/-6, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/lfm2.py` modified +0/-1 (1 lines); hunks: -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params, touching `mamba2_cache_params`.
- Code diff details:
  - `python/sglang/srt/configs/lfm2.py` modified +0/-1 (1 lines); hunks: -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- Key code excerpts:

```diff
diff -- python/sglang/srt/configs/lfm2.py
@@ -99,4 +99,3 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
-logger.info("Registered SGLang Lfm2Config to override HuggingFace's version")
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17777 - Add tensor parallelism support to LFM2 ShortConv layers

- Link: https://github.com/sgl-project/sglang/pull/17777
- Status/date: merged / 2026-02-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/models/lfm2.py`; associated commits `656a3d742edb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +48/-60, 229 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +45/-57 (102 lines); hunks: -19,14 +19,15; -39,30 +40,15; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP, touching `Lfm2RMSNorm, __init__, forward`; `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -65,9 +65,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; -77,11 +75,13 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params, touching `mamba2_cache_params`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +45/-57 (102 lines); hunks: -19,14 +19,15; -39,30 +40,15; symbols: Lfm2RMSNorm, __init__, forward, Lfm2MLP
  - `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -65,9 +65,7 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; -77,11 +75,13 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +45/-57; `python/sglang/srt/configs/lfm2.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/configs/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18532 - fix(config): Support setting Mamba state dtype via config file

- Link: https://github.com/sgl-project/sglang/pull/18532
- Status/date: merged / 2026-02-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`; associated commits `44603764d65e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +103/-19, 244 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/lfm2.py` modified +6/-3 (9 lines); hunks: -20,7 +20,11; -87,11 +91,10 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params, touching `mamba2_cache_params`.
- Code diff details:
  - `python/sglang/srt/configs/lfm2.py` modified +6/-3 (9 lines); hunks: -20,7 +20,11; -87,11 +91,10 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17997 - Add LMF2 MoE model architecture

- Link: https://github.com/sgl-project/sglang/pull/17997
- Status/date: merged / 2026-02-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `ded068a76e00`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +913/-1, 950 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` added +679/-0 (679 lines); hunks: -0,0 +1,679; symbols: Lfm2MoeMLP, __init__, forward, Lfm2MoeSparseMoeBlock, touching `Lfm2MoeMLP, __init__, forward`; `python/sglang/srt/configs/lfm2_moe.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, linear_layer_ids, touching `Lfm2MoeConfig, __init__, full_attention_layer_ids`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` added +679/-0 (679 lines); hunks: -0,0 +1,679; symbols: Lfm2MoeMLP, __init__, forward, Lfm2MoeSparseMoeBlock
  - `python/sglang/srt/configs/lfm2_moe.py` added +192/-0 (192 lines); hunks: -0,0 +1,192; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, linear_layer_ids
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` added +679/-0; `python/sglang/srt/configs/lfm2_moe.py` added +192/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17784 - Upgrade transformers==5.3.0

- Link: https://github.com/sgl-project/sglang/pull/17784
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`; associated commits `d1e95af28206`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +1136/-343, 2752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -124,13 +124,13 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -124,13 +124,13 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/lfm2.py
@@ -124,13 +124,13 @@ def __init__(
-            rope_theta = getattr(config, "rope_theta", 10000)
+            rope_theta = config.rope_parameters["rope_theta"]
-            rope_scaling=getattr(config, "rope_scaling", None),
+            rope_scaling=config.rope_parameters,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21230 - Add LFM2-VL (Liquid Foundation Model 2 Vision-Language) support

- Link: https://github.com/sgl-project/sglang/pull/21230
- Status/date: merged / 2026-04-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `b5e8c4b9e3f8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1149/-5, 1238 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: Lfm2VlMultiModalProjector, __init__, forward, Lfm2VlForConditionalGeneration, touching `Lfm2VlMultiModalProjector, __init__, forward`; `python/sglang/srt/configs/lfm2_vl.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size, touching `Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids`; `python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: Lfm2VlImageProcessor, load_mm_data, __init__, process_mm_data_async, touching `Lfm2VlImageProcessor, load_mm_data, __init__`; `python/sglang/srt/models/lfm2.py` modified +7/-4 (11 lines); hunks: -424,10 +424,10 @@ def forward(; -474,16 +474,19 @@ def __init__(; symbols: forward, __init__, get_num_kv_cache_layers, get_input_embeddings, touching `forward, __init__, get_num_kv_cache_layers`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` added +348/-0 (348 lines); hunks: -0,0 +1,348; symbols: Lfm2VlMultiModalProjector, __init__, forward, Lfm2VlForConditionalGeneration
  - `python/sglang/srt/configs/lfm2_vl.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: Lfm2VlConfig, full_attention_layer_ids, linear_layer_ids, mamba_chunk_size
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: Lfm2VlImageProcessor, load_mm_data, __init__, process_mm_data_async
  - `python/sglang/srt/models/lfm2.py` modified +7/-4 (11 lines); hunks: -424,10 +424,10 @@ def forward(; -474,16 +474,19 @@ def __init__(; symbols: forward, __init__, get_num_kv_cache_layers, get_input_embeddings
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` added +348/-0; `python/sglang/srt/configs/lfm2_vl.py` added +109/-0; `python/sglang/srt/multimodal/processors/lfm2_vl.py` added +84/-0; `python/sglang/srt/models/lfm2.py` modified +7/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22448 - [Bugfix] Fix LFM2-VL offline inference and GPU JPEG decode

- Link: https://github.com/sgl-project/sglang/pull/22448
- Status/date: merged / 2026-04-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `46c8a597ef5f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +2/-1, 17 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, forward, touching `get_image_feature, forward`; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):; symbols: Lfm2VlImageProcessor, __init__, touching `Lfm2VlImageProcessor, __init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem])...; symbols: get_image_feature, forward
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0 (1 lines); hunks: -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):; symbols: Lfm2VlImageProcessor, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -274,7 +274,7 @@ def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
-    @torch.inference_mode()
+    @torch.no_grad()
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -32,6 +32,7 @@ class Lfm2VlImageProcessor(SGLangBaseProcessor):
+    gpu_image_decode = False
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +1/-1; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23975 - Fix LFM2 ShortConv Mamba State Indexing

- Link: https://github.com/sgl-project/sglang/pull/23975
- Status/date: merged / 2026-04-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `d57671527abc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +12/-6, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +6/-3 (9 lines); hunks: -266,6 +266,9 @@ def forward(; -280,7 +283,7 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/lfm2_moe.py` modified +6/-3 (9 lines); hunks: -329,6 +329,9 @@ def forward(; -341,7 +344,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +6/-3 (9 lines); hunks: -266,6 +266,9 @@ def forward(; -280,7 +283,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +6/-3 (9 lines); hunks: -329,6 +329,9 @@ def forward(; -341,7 +344,7 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +6/-3; `python/sglang/srt/models/lfm2_moe.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24717 - LFM2: pass has_initial_state to causal_conv1d_fn for prefill

- Link: https://github.com/sgl-project/sglang/pull/24717
- Status/date: merged / 2026-05-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `a6a6c3119bd1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +6/-2, 45 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +3/-1 (4 lines); hunks: -302,19 +302,21 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/lfm2_moe.py` modified +3/-1 (4 lines); hunks: -360,18 +360,20 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +3/-1 (4 lines); hunks: -302,19 +302,21 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +3/-1 (4 lines); hunks: -360,18 +360,20 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +3/-1; `python/sglang/srt/models/lfm2_moe.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25983 - feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext

- Link: https://github.com/sgl-project/sglang/pull/25983
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `c5251a98a9d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +1227/-905, 5236 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +3/-4 (7 lines); hunks: -40,6 +40,7; -263,12 +264,10 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/lfm2_moe.py` modified +3/-4 (7 lines); hunks: -42,6 +42,7; -326,12 +327,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +3/-4 (7 lines); hunks: -40,6 +40,7; -263,12 +264,10 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +3/-4 (7 lines); hunks: -42,6 +42,7; -326,12 +327,10 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +3/-4; `python/sglang/srt/models/lfm2_moe.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24751 - fix(mm): make multimodal data loading non-blocking to prevent health check stalls

- Link: https://github.com/sgl-project/sglang/pull/24751
- Status/date: merged / 2026-05-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `4374789abf17`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +45/-44, 401 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async, touching `process_mm_data_async`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -68,7 +68,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -68,7 +68,7 @@ async def process_mm_data_async(
-        base_output = self.load_mm_data(
+        base_output = await self.load_mm_data(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26187 - Wire YARN rope_parameters through LFM2 and LFM2-MoE attention

- Link: https://github.com/sgl-project/sglang/pull/26187
- Status/date: merged / 2026-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `468c565168c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-3, 25 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -125,13 +125,13 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +2/-2 (4 lines); hunks: -125,13 +125,13 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-1 (2 lines); hunks: -196,7 +196,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-2; `python/sglang/srt/models/lfm2_moe.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `53318911cab4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -18,7 +18,7; -47,6 +47,7; symbols: __init__, touching `__init__`; `python/sglang/srt/models/lfm2.py` modified +3/-2 (5 lines); hunks: -19,7 +19,7; -45,6 +45,7; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` modified +4/-3 (7 lines); hunks: -18,7 +18,7; -47,6 +47,7; symbols: __init__
  - `python/sglang/srt/models/lfm2.py` modified +3/-2 (5 lines); hunks: -19,7 +19,7; -45,6 +45,7; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +4/-3; `python/sglang/srt/models/lfm2.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29867 - feat(short-conv): shared ShortConvAttnBackend for ZAYA1 CCA + LFM2 short conv

- Link: https://github.com/sgl-project/sglang/pull/29867
- Status/date: merged / 2026-07-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `b558cc1abb0b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +644/-330, 1188 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +10/-31 (41 lines); hunks: -40,7 +40,7; -265,10 +265,11 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/lfm2_moe.py` modified +10/-28 (38 lines); hunks: -42,7 +42,7; -328,10 +328,11 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +10/-31 (41 lines); hunks: -40,7 +40,7; -265,10 +265,11 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/lfm2_moe.py` modified +10/-28 (38 lines); hunks: -42,7 +42,7; -328,10 +328,11 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +10/-31; `python/sglang/srt/models/lfm2_moe.py` modified +10/-28
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29659 - [LFM2-MoE] Support Transformers v5 packed MoE expert weights

- Link: https://github.com/sgl-project/sglang/pull/29659
- Status/date: merged / 2026-07-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_moe.py`; associated commits `26b15a0825e3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +76/-0, 83 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` modified +76/-0 (76 lines); hunks: -613,6 +613,82 @@ def load_weights(; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` modified +76/-0 (76 lines); hunks: -613,6 +613,82 @@ def load_weights(; symbols: load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +76/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30492 - [refactor] Adopt get_parallel() everywhere and close out the parallel wrapper surface

- Link: https://github.com/sgl-project/sglang/pull/30492
- Status/date: merged / 2026-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_vl.py`; associated commits `e703f9e566a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 71 files, +341/-415, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -25,6 +25,7; -62,7 +63,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params, touching `mamba2_cache_params`; `python/sglang/srt/configs/lfm2_vl.py` modified +3/-3 (6 lines); hunks: -19,6 +19,7; -65,7 +66,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params, touching `mamba2_cache_params`; `python/sglang/srt/configs/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -23,6 +23,7; -149,7 +150,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, mamba2_cache_params, touching `Lfm2MoeConfig, mamba2_cache_params`.
- Code diff details:
  - `python/sglang/srt/configs/lfm2.py` modified +3/-3 (6 lines); hunks: -25,6 +25,7; -62,7 +63,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
  - `python/sglang/srt/configs/lfm2_vl.py` modified +3/-3 (6 lines); hunks: -19,6 +19,7; -65,7 +66,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: mamba2_cache_params
  - `python/sglang/srt/configs/lfm2_moe.py` modified +2/-2 (4 lines); hunks: -23,6 +23,7; -149,7 +150,6 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, mamba2_cache_params
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/lfm2.py` modified +3/-3; `python/sglang/srt/configs/lfm2_vl.py` modified +3/-3; `python/sglang/srt/configs/lfm2_moe.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/configs/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28370 - Fix invalid escape warnings in tool parsers

- Link: https://github.com/sgl-project/sglang/pull/28370
- Status/date: merged / 2026-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/lfm2_detector.py`; associated commits `ee236086db41`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +218/-23, 479 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1 (3 lines); hunks: -32,6 +32,7; -172,7 +173,7 @@ def _parse_pythonic_content(; symbols: _parse_pythonic_content, touching `_parse_pythonic_content`.
- Code diff details:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1 (3 lines); hunks: -32,6 +32,7; -172,7 +173,7 @@ def _parse_pythonic_content(; symbols: _parse_pythonic_content
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/lfm2_detector.py
@@ -32,6 +32,7 @@
+from sglang.srt.function_call.utils import safe_ast_parse
@@ -172,7 +173,7 @@ def _parse_pythonic_content(
-            module = ast.parse(content)
+            module = safe_ast_parse(content)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/lfm2_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28691 - Add LFM2.5 embedding model support

- Link: https://github.com/sgl-project/sglang/pull/28691
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`; associated commits `d254ec9ff816`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +164/-4, 250 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +163/-4 (167 lines); hunks: -32,8 +32,9; -111,6 +112,7 @@ def __init__(; symbols: __init__, forward, Lfm2BidirectionalShortConv, touching `__init__, forward, Lfm2BidirectionalShortConv`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +163/-4 (167 lines); hunks: -32,8 +32,9; -111,6 +112,7 @@ def __init__(; symbols: __init__, forward, Lfm2BidirectionalShortConv
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +163/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27614 - Fix LFM 2 tool parser.

- Link: https://github.com/sgl-project/sglang/pull/27614
- Status/date: merged / 2026-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/lfm2_detector.py`; associated commits `1f04eaab6ac5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +32/-13, 77 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13 (45 lines); hunks: -37,6 +37,16; -87,15 +97,12 @@ def _get_parameter_value(self, val: ast.AST) -> Any:; symbols: Lfm2Detector, _get_parameter_value, _get_function_name, _parse_pythonic_call, touching `Lfm2Detector, _get_parameter_value, _get_function_name`.
- Code diff details:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13 (45 lines); hunks: -37,6 +37,16; -87,15 +97,12 @@ def _get_parameter_value(self, val: ast.AST) -> Any:; symbols: Lfm2Detector, _get_parameter_value, _get_function_name, _parse_pythonic_call
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +32/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/lfm2_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32123 - [Docs] Rename docs_new/ to docs/

- Link: https://github.com/sgl-project/sglang/pull/32123
- Status/date: merged / 2026-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `b819d2fb5bbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 491 files, +122/-102, 741 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0 (0 lines); `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0 (0 lines); `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0 (0 lines); `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen, touching `gen`.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0 (0 lines)
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0 (0 lines)
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0 (0 lines)
  - `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen
  - `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` renamed +0/-0; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` renamed +0/-0; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- Link: https://github.com/sgl-project/sglang/pull/35920
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`; associated commits `fe8f9d7457c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +36/-32, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa....
- Code diff details:
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-uv pip install sglang
+uv pip install --prerelease=allow sglang
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34237 - [Fix] lfm2 detector: recover tool calls dropped by common model-outpu…

- Link: https://github.com/sgl-project/sglang/pull/34237
- Status/date: merged / 2026-08-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/lfm2_detector.py`; associated commits `27aa48bca1b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +774/-18, 914 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13 (500 lines); hunks: -19,6 +19,7; -46,6 +47,387; symbols: _rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped, _escape_nested_quotes_in_strings, touching `_rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped`.
- Code diff details:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13 (500 lines); hunks: -19,6 +19,7; -46,6 +47,387; symbols: _rename_reserved_kwargs, _restore_reserved_kwarg_names, _is_escaped, _escape_nested_quotes_in_strings
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +487/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/lfm2_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35342 - [VLM] Route every multimodal processor through the worker pool's call site

- Link: https://github.com/sgl-project/sglang/pull/35342
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `07570202f0f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +130/-33, 395 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -74,7 +74,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async, touching `process_mm_data_async`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -74,7 +74,7 @@ async def process_mm_data_async(; symbols: process_mm_data_async
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/lfm2_vl.py
@@ -74,7 +74,7 @@ async def process_mm_data_async(
-        mm_items, input_ids, ret = self.process_and_combine_mm_data(
+        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- Link: https://github.com/sgl-project/sglang/pull/37087
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/lfm2.py`; associated commits `e51a3ae65e34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +2898/-1730, 5205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _lfm2_overrides, touching `_lfm2_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0 (20 lines); hunks: -0,0 +1,20; symbols: _lfm2_overrides
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` added +20/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31041 - [Spec] Add LFM2 and LFM2-MoE DSpark speculative decoding support

- Link: https://github.com/sgl-project/sglang/pull/31041
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_dspark.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `046454404a2a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +221/-16, 488 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +115/-4 (119 lines); hunks: -12,12 +12,15; -40,6 +43,7; symbols: forward, register_shortconv_verify_buffers, shortconv_target_verify, Lfm2ShortConv, touching `forward, register_shortconv_verify_buffers, shortconv_target_verify`; `python/sglang/srt/models/lfm2_moe.py` modified +68/-4 (72 lines); hunks: -12,7 +12,7; -47,6 +47,10; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/models/lfm2_dspark.py` added +16/-0 (16 lines); hunks: -0,0 +1,16; symbols: Lfm2DSparkDraftModel, touching `Lfm2DSparkDraftModel`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +115/-4 (119 lines); hunks: -12,12 +12,15; -40,6 +43,7; symbols: forward, register_shortconv_verify_buffers, shortconv_target_verify, Lfm2ShortConv
  - `python/sglang/srt/models/lfm2_moe.py` modified +68/-4 (72 lines); hunks: -12,7 +12,7; -47,6 +47,10; symbols: __init__, forward
  - `python/sglang/srt/models/lfm2_dspark.py` added +16/-0 (16 lines); hunks: -0,0 +1,16; symbols: Lfm2DSparkDraftModel
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +115/-4; `python/sglang/srt/models/lfm2_moe.py` modified +68/-4; `python/sglang/srt/models/lfm2_dspark.py` added +16/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_dspark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37504 - [CI] Install sgl-eval from PyPI through the test extra

- Link: https://github.com/sgl-project/sglang/pull/37504
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `ebfd8c60e53e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +52/-80, 480 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4 (8 lines); hunks: -71,26 +71,26 @@ export const config = {; `python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [; `python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [; `python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4 (8 lines); hunks: -71,26 +71,26 @@ export const config = {
  - `python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [
  - `python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [
  - `python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [
  - `python/pyproject_other.toml` modified +1/-0 (1 lines); hunks: -197,6 +197,7 @@ test = [
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +4/-4
  - runtime: `python/pyproject.toml` modified +6/-5; `python/pyproject_cpu.toml` modified +1/-0; `python/pyproject_npu.toml` modified +1/-0; `python/pyproject_other.toml` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/pyproject.toml`, `python/pyproject_cpu.toml`, `python/pyproject_npu.toml`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37622 - perf(lfm2): fuse gating and short convolution on SM90

- Link: https://github.com/sgl-project/sglang/pull/37622
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_moe.py`; associated commits `dc2843801d02`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +658/-3, 698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` modified +47/-3 (50 lines); hunks: -17,6 +17,11; -342,9 +347,26 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` modified +47/-3 (50 lines); hunks: -17,6 +17,11; -342,9 +347,26 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +47/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40068 - Read process groups through the runtime context

- Link: https://github.com/sgl-project/sglang/pull/40068
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `afe71f4b9e9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 165 files, +569/-608, 4904 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +1/-2 (3 lines); hunks: -22,7 +22,6; -688,7 +687,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -23,7 +23,6; -598,7 +597,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +1/-2 (3 lines); hunks: -22,7 +22,6; -688,7 +687,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-2 (3 lines); hunks: -23,7 +23,6; -598,7 +597,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +1/-2; `python/sglang/srt/models/lfm2_moe.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40651 - [LFM2-VL] Add DSpark speculative decoding

- Link: https://github.com/sgl-project/sglang/pull/40651
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`; associated commits `b01961e295db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-0, 15 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +8/-0 (8 lines); hunks: -180,6 +180,14 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, lm_head, set_dflash_layers_to_capture, touching `pad_input_ids, get_input_embeddings, lm_head`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +8/-0 (8 lines); hunks: -180,6 +180,14 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, lm_head, set_dflash_layers_to_capture
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +8/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- Link: https://github.com/sgl-project/sglang/pull/40357
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`; associated commits `b77833c50462`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 64 files, +376/-110, 1458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -20,6 +20,7; -170,9 +171,7 @@ def __init__(; symbols: __init__, pad_input_ids, touching `__init__, pad_input_ids`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -20,6 +20,7; -170,9 +171,7 @@ def __init__(; symbols: __init__, pad_input_ids
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- Link: https://github.com/sgl-project/sglang/pull/40971
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/lfm2.py`; associated commits `f766397f2eda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +256/-1199, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/lfm2.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for lfm2.
-Architectures: Lfm2ForCausalLM, Lfm2MoeForCausalLM.
-"""
+"""Config-time override declarations for lfm2."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/lfm2.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- Link: https://github.com/sgl-project/sglang/pull/42588
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; associated commits `64c7f65eaccc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +1244/-738, 3897 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +6/-2 (8 lines); hunks: -304,11 +304,15 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -319,11 +319,15 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +6/-2 (8 lines); hunks: -304,11 +304,15 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/lfm2_moe.py` modified +6/-2 (8 lines); hunks: -319,11 +319,15 @@ def __init__(; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +6/-2; `python/sglang/srt/models/lfm2_moe.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43939 - Reuse Hugging Face LFM2-MoE configuration

- Link: https://github.com/sgl-project/sglang/pull/43939
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2_moe.py`; associated commits `40f5d9411f0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-109, 135 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109 (115 lines); hunks: -10,117 +10,19; -183,10 +85,5 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, mamba2_cache_params, touching `Lfm2MoeConfig, __init__, full_attention_layer_ids`.
- Code diff details:
  - `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109 (115 lines); hunks: -10,117 +10,19; -183,10 +85,5 @@ def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:; symbols: Lfm2MoeConfig, __init__, full_attention_layer_ids, mamba2_cache_params
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/lfm2_moe.py` modified +6/-109
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- Link: https://github.com/sgl-project/sglang/pull/44845
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`; associated commits `e01dfd3cbc53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +424/-280, 1714 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -32,8 +32,8; -172,8 +172,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_input_embeddings, touching `__init__, pad_input_ids, get_input_embeddings`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-3 (5 lines); hunks: -32,8 +32,8; -172,8 +172,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_input_embeddings
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- Link: https://github.com/sgl-project/sglang/pull/44993
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_moe.py`; associated commits `4f8f06faf3ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +2599/-372, 4583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -162,6 +162,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` modified +1/-0 (1 lines); hunks: -162,6 +162,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/lfm2_moe.py
@@ -162,6 +162,7 @@ def __init__(
+        self.topk.bind_runner_backend(self.experts.runner_backend)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46859 - [Doc] cookbook: Add LFM3 cookbook

- Link: https://github.com/sgl-project/sglang/pull/46859
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`, `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; associated commits `33e8e0fabd24`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +820/-2, 846 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0 (468 lines); hunks: -0,0 +1,468; `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0 (468 lines); hunks: -0,0 +1,468
  - `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0 (33 lines); hunks: -0,0 +1,33
  - `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` added +468/-0; `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx` added +33/-0; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` added +317/-0; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/LiquidAI/lfm3.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3-benchmarks.jsx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- Link: https://github.com/sgl-project/sglang/pull/47731
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `efdcb420c75e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 597 files, +1964/-2096, 9318 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -35,10 +35,8; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -14,8 +14,9.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +2/-4 (6 lines); hunks: -35,10 +35,8
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1 (3 lines); hunks: -14,8 +14,9
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +2/-4; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ export const config = {; `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ export const config = {
  - `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19
  - `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0
  - `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +14/-11; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/transform_index.py` removed +0/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py`, `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- Link: https://github.com/sgl-project/sglang/pull/48087
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_vl.py`; associated commits `751fa99d7e9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 134 files, +646/-672, 2382 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_vl.py` modified +1/-2 (3 lines); hunks: -35,8 +35,7.
- Code diff details:
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-2 (3 lines); hunks: -35,8 +35,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/lfm2_vl.py
@@ -35,8 +35,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_vl.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_vl.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +2/-1 (3 lines); hunks: -38,6 +38,8; -50,7 +52,6; `python/sglang/srt/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -41,6 +41,8; -56,7 +58,6; symbols: Lfm2MoeMLP, touching `Lfm2MoeMLP`; `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -31,6 +31,7; -40,7 +41,6.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +2/-1 (3 lines); hunks: -38,6 +38,8; -50,7 +52,6
  - `python/sglang/srt/models/lfm2_moe.py` modified +2/-1 (3 lines); hunks: -41,6 +41,8; -56,7 +58,6; symbols: Lfm2MoeMLP
  - `python/sglang/srt/models/lfm2_vl.py` modified +1/-1 (2 lines); hunks: -31,6 +31,7; -40,7 +41,6
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +2/-1; `python/sglang/srt/models/lfm2_moe.py` modified +2/-1; `python/sglang/srt/models/lfm2_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`, `python/sglang/srt/models/lfm2_moe.py`, `python/sglang/srt/models/lfm2_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50671 - [Refactor] gateway: Keep sgl-model-gateway as source only and move every user to sgl-router

- Link: https://github.com/sgl-project/sglang/pull/50671
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; associated commits `b947a615f62b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 170 files, +2180/-4980, 7906 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4 (8 lines); hunks: -112,10 +112,10 @@ sgl-eval run gsm8k \\; `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results, touching `_start_sidecar_server, _add_metrics_routes, metrics_handler`; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest, touching `BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields`; `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate, touching `get_all_child_pids, _resolve_routed_dp_rank, generate`.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4 (8 lines); hunks: -112,10 +112,10 @@ sgl-eval run gsm8k \\
  - `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271 (271 lines); hunks: -1,271 +0,0; symbols: _start_sidecar_server, _add_metrics_routes, metrics_handler, _check_communicator_results
  - `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38 (38 lines); hunks: -369,20 +369,6 @@ class BatchResponse(BaseModel):; -464,9 +450,6 @@ class CompletionRequest(PDRoutingFields):; symbols: BatchResponse, _migrate_deprecated_dp_rank, PDRoutingFields, CompletionRequest
  - `python/sglang/srt/entrypoints/engine.py` modified +2/-22 (24 lines); hunks: -419,19 +419,7 @@ def get_all_child_pids(self) -> List[int]:; -493,8 +481,6 @@ def generate(; symbols: get_all_child_pids, _resolve_routed_dp_rank, generate, async_generate
  - `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1 (3 lines); hunks: -10,6 +10,7; -260,7 +261,7 @@ def extract_custom_labels(self, raw_request):; symbols: extract_custom_labels, extract_routing_key, extract_routed_dp_rank_from_header
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +4/-4
  - runtime: `python/sglang/srt/entrypoints/grpc_server.py` removed +0/-271; `python/sglang/srt/entrypoints/openai/protocol.py` modified +0/-38; `python/sglang/srt/entrypoints/engine.py` modified +2/-22; `python/sglang/srt/entrypoints/openai/serving_base.py` modified +2/-1; `python/sglang/srt/entrypoints/server_utils.py` modified +1/-1; `python/sglang/srt/entrypoints/EngineBase.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/grpc_server.py`, `python/sglang/srt/entrypoints/openai/protocol.py`, `python/sglang/srt/entrypoints/engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46858 - [Feat] lfm3: Add text, vision, audio and Omni support

- Link: https://github.com/sgl-project/sglang/pull/46858
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/lfm3.py`, `python/sglang/srt/configs/lfm3.py`, `python/sglang/srt/configs/lfm3_audio.py`, `python/sglang/srt/configs/lfm3_omni.py`, `python/sglang/srt/configs/lfm3_vl.py` and 15 files; associated commits `47361c57be9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +3424/-8, 3590 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm3.py` added +968/-0 (968 lines); hunks: -0,0 +1,968; symbols: _lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch, _ones_flags, touching `_lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch`; `python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: ViT, _apply_rope_2d, Lfm3VlVisionMLP, __init__, touching `ViT, _apply_rope_2d, Lfm3VlVisionMLP`; `python/sglang/srt/models/lfm3_audio.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Lfm3AudioDownsampler, __init__, forward, Lfm3AudioLfmEncoder, touching `Lfm3AudioDownsampler, __init__, forward`; `python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload, process_mm_data, touching `Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload`.
- Code diff details:
  - `python/sglang/srt/models/lfm3.py` added +968/-0 (968 lines); hunks: -0,0 +1,968; symbols: _lfm3_apply_headwise_gate, _lfm3_conv_input_gate, _lfm3_conv_decode_torch, _ones_flags
  - `python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0 (563 lines); hunks: -0,0 +1,563; symbols: ViT, _apply_rope_2d, Lfm3VlVisionMLP, __init__
  - `python/sglang/srt/models/lfm3_audio.py` added +237/-0 (237 lines); hunks: -0,0 +1,237; symbols: Lfm3AudioDownsampler, __init__, forward, Lfm3AudioLfmEncoder
  - `python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: Lfm3OmniMultimodalProcessor, __init__, preprocess_fingerprint_payload, process_mm_data
  - `python/sglang/srt/models/lfm3_vl.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: Lfm3VisionFeaturesMixin, _visual_features, _as_tensor, get_image_feature
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm3.py` added +968/-0; `python/sglang/srt/models/lfm3_vl_vision.py` added +563/-0; `python/sglang/srt/models/lfm3_audio.py` added +237/-0; `python/sglang/srt/multimodal/processors/lfm3_omni.py` added +199/-0; `python/sglang/srt/models/lfm3_vl.py` added +183/-0; `python/sglang/srt/configs/lfm3.py` added +147/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm3.py`, `python/sglang/srt/models/lfm3_vl_vision.py`, `python/sglang/srt/models/lfm3_audio.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51074 - [Refactor] server_args: Remove deprecated flags, choice values and environment variables

- Link: https://github.com/sgl-project/sglang/pull/51074
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `7946e589c54d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 392 files, +1478/-2385, 10590 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6 (12 lines); hunks: -244,10 +244,10 @@ sgl-eval run aime25 \\; -260,10 +260,10 @@ sgl-eval run aime25 \\; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ The Deploy panel above covers the eight serving variants; **...; `python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request, touching `parse_function_call_request`; `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend, touching `create_qsa_backend, _create_nsa_compat, create_dsv4_backend`.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6 (12 lines); hunks: -244,10 +244,10 @@ sgl-eval run aime25 \\; -260,10 +260,10 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1 (2 lines); hunks: -214,7 +214,7 @@ The Deploy panel above covers the eight serving variants; **...
  - `python/sglang/srt/entrypoints/http_server.py` modified +7/-7 (14 lines); hunks: -1750,18 +1750,18 @@ async def parse_function_call_request(; symbols: parse_function_call_request
  - `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12 (12 lines); hunks: -1,5 +1,4; -207,17 +206,6 @@ def create_qsa_backend(runner):; symbols: create_qsa_backend, _create_nsa_compat, create_dsv4_backend
  - `python/sglang/srt/entrypoints/engine.py` modified +7/-1 (8 lines); hunks: -143,7 +143,12; -311,6 +316,7 @@ def __init__(self, **kwargs):; symbols: __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +6/-6; `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-1
  - runtime: `python/sglang/srt/entrypoints/http_server.py` modified +7/-7; `python/sglang/srt/layers/attention/attention_registry.py` modified +0/-12; `python/sglang/srt/entrypoints/engine.py` modified +7/-1; `python/sglang/srt/function_call/function_call_parser.py` modified +5/-3; `python/sglang/srt/models/sarvam_moe.py` modified +1/-4; `python/sglang/srt/multimodal/token_space_mm_process/serving_processor.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/http_server.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/entrypoints/engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-230M.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-350M.json` and 10 files; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13; `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0 (5 lines); hunks: -0,0 +1,5; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0 (5 lines); hunks: -0,0 +1,5.
- Code diff details:
  - `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13
  - `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0 (13 lines); hunks: -0,0 +1,13
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json` added +13/-0; `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json` added +13/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-JP-202606.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Thinking.json` added +5/-0; `python/sglang/cli/_commands/LiquidAI--LFM2.5-230M.json` added +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/LiquidAI--LFM3-1.7B.json`, `python/sglang/cli/_commands/LiquidAI--LFM3-VL-2B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-1.2B-Instruct.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51517 - [Fix] cli: resync Cookbook command registry with main

- Link: https://github.com/sgl-project/sglang/pull/51517
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json`; associated commits `33315670abdc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +93/-34, 203 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5; `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5.
- Code diff details:
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
  - `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json` modified +3/-3; `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-1.6B.json`, `python/sglang/cli/_commands/LiquidAI--LFM2.5-VL-450M.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- Link: https://github.com/sgl-project/sglang/pull/50804
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`; associated commits `b1ef3a60797a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 311 files, +3324/-5988, 15825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12 (17 lines); hunks: -799,7 +799,6 @@ def parse_streaming_increment(; -824,17 +823,7 @@ def parse_streaming_increment(; symbols: parse_streaming_increment, touching `parse_streaming_increment`; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5 (13 lines); hunks: -59,15 +59,18 @@ async def process_mm_data_async(; symbols: process_mm_data_async, touching `process_mm_data_async`; `python/sglang/srt/configs/lfm2.py` modified +0/-3 (3 lines); hunks: -18,7 +18,6; -27,8 +26,6; symbols: Lfm2Config, touching `Lfm2Config`; `python/sglang/srt/configs/lfm2_vl.py` modified +0/-3 (3 lines); hunks: -16,13 +16,10; symbols: Lfm2VlConfig, touching `Lfm2VlConfig`.
- Code diff details:
  - `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12 (17 lines); hunks: -799,7 +799,6 @@ def parse_streaming_increment(; -824,17 +823,7 @@ def parse_streaming_increment(; symbols: parse_streaming_increment
  - `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5 (13 lines); hunks: -59,15 +59,18 @@ async def process_mm_data_async(; symbols: process_mm_data_async
  - `python/sglang/srt/configs/lfm2.py` modified +0/-3 (3 lines); hunks: -18,7 +18,6; -27,8 +26,6; symbols: Lfm2Config
  - `python/sglang/srt/configs/lfm2_vl.py` modified +0/-3 (3 lines); hunks: -16,13 +16,10; symbols: Lfm2VlConfig
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/lfm2_detector.py` modified +5/-12; `python/sglang/srt/multimodal/processors/lfm2_vl.py` modified +8/-5; `python/sglang/srt/configs/lfm2.py` modified +0/-3; `python/sglang/srt/configs/lfm2_vl.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/lfm2_detector.py`, `python/sglang/srt/multimodal/processors/lfm2_vl.py`, `python/sglang/srt/configs/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52305 - [Fix] compressed-tensors: Expand fused layers in the ignore list without a packed_modules_mapping

- Link: https://github.com/sgl-project/sglang/pull/52305
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2_moe.py`; associated commits `6d4f5750618f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +430/-43, 591 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2_moe.py` modified +22/-2 (24 lines); hunks: -12,6 +12,7; -57,8 +58,13; symbols: Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__, load_weights, touching `Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__`.
- Code diff details:
  - `python/sglang/srt/models/lfm2_moe.py` modified +22/-2 (24 lines); hunks: -12,6 +12,7; -57,8 +58,13; symbols: Lfm2MoeMLP, Lfm2MoeForCausalLM, __init__, load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2_moe.py` modified +22/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47370 - [Doc] [XPU] Cookbook: Update to the cookbook for models supported by Intel Arc Pro B-Series GPUs

- Link: https://github.com/sgl-project/sglang/pull/47370
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `f0df902bf48b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +340/-50, 866 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1 (90 lines); hunks: -14,7 +14,9 @@ export const config = {; -157,6 +159,92 @@ sgl-eval run aime25 \\.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1 (90 lines); hunks: -14,7 +14,9 @@ export const config = {; -157,6 +159,92 @@ sgl-eval run aime25 \\
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +89/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/LiquidAI/LFM3.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx` modified +1/-0; `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- Link: https://github.com/sgl-project/sglang/pull/55842
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm3.py`; associated commits `a64280166190`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +854/-1102, 2985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm3.py` modified +1/-1 (2 lines); hunks: -43,6 +43,7; -67,7 +68,6.
- Code diff details:
  - `python/sglang/srt/models/lfm3.py` modified +1/-1 (2 lines); hunks: -43,6 +43,7; -67,7 +68,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/lfm3.py
@@ -43,6 +43,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -67,7 +68,6 @@
-from sglang.srt.models.utils import apply_qk_norm
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm3.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm3.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54336 - [Fix] lfm2_moe: Write back ShortConv state in the first prefill tile

- Status/date: merged / 2026-12-07T08:18:36Z
- Reviewed the full diff across both files, +183/−21 in 246 diff lines. [SGLang PR #54336](https://github.com/sgl-project/sglang/pull/54336)

On a continuation spanning several token tiles, the last CTA could overwrite the two cached gated inputs before the first CTA used them. The output for the first two tokens then depended on CTA scheduling, even when the final state was correct.

In `kernels/ops/mamba/lfm_short_conv.py`, token tile zero of `_lfm_short_conv_prefill_kernel` now computes the tail directly from the chunk's last two input rows. For a one-token continuation it copies the most recent historical BF16 value into the older slot. A CTA-local barrier separates history reads from stores. `Lfm2MoeShortConv.forward` reaches this kernel on eligible fused prefill with prefix metadata. [Pinned caller](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/models/lfm2_moe.py#L395-L413)

```python
tl.debug_barrier()
tl.store(state_ptr + state_base, final_prev, mask=final_mask)
```

In `test/registered/kernels/ops/mamba/test_lfm_short_conv.py`, `test_prefill_tail_before_head` schedules the 65-token example in tile order 2, 0, 1. Check the first outputs (−23, −1) as well as the final state (2, 2). The other new tests compare split continuations and replay a CUDA graph with changed inputs, including a signed-zero history value checked by its BF16 bits.

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #56623 - [Fix] linear-attn: Write verify scratch at PP-stable rows in Mamba2, LFM2 and Lightning

- Link: https://github.com/sgl-project/sglang/pull/56623
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/lfm2.py`; associated commits `d6d3bbaa4125`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +427/-18, 553 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/lfm2.py` modified +8/-5 (13 lines); hunks: -240,10 +240,13 @@ def shortconv_target_verify(; -252,7 +255,7 @@ def shortconv_target_verify(; symbols: shortconv_target_verify, touching `shortconv_target_verify`.
- Code diff details:
  - `python/sglang/srt/models/lfm2.py` modified +8/-5 (13 lines); hunks: -240,10 +240,13 @@ def shortconv_target_verify(; -252,7 +255,7 @@ def shortconv_target_verify(; symbols: shortconv_target_verify
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/lfm2.py` modified +8/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/lfm2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56374 - [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3

- Link: https://github.com/sgl-project/sglang/pull/56374
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; associated commits `3cb2ac5a0e30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +115/-10, 275 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4 (44 lines); hunks: -15,7 +15,11 @@ export const config = {; -82,7 +86,7 @@ sgl-eval run gsm8k \\.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4 (44 lines); hunks: -15,7 +15,11 @@ export const config = {; -82,7 +86,7 @@ sgl-eval run gsm8k \\
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm3.jsx` modified +40/-4
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- Link: https://github.com/sgl-project/sglang/pull/57391
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `c1e8dcc57aa1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 352 files, +8440/-8966, 17764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ export const config = {; `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10; `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,5 +1,5
  - `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1 (2 lines); hunks: -64,7 +64,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/LiquidAI/lfm2.5-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- Link: https://github.com/sgl-project/sglang/pull/54831
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; associated commits `4629df29925d`
- Generated inventory (not a manual audit): GitHub files API, 128 files, +1671/-381, 2898 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/56776
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; associated commits `7da648775cf2`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +69/-10, 209 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/58989
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`, `docs/src/snippets/configs/LiquidAI/lfm3.jsx`; associated commits `6db9b2958649`
- Generated inventory (not a manual audit): GitHub files API, 268 files, +17824/-17086, 38126 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/59225
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/cookbook/autoregressive/LiquidAI/LFM3.mdx`; associated commits `5c9fe937312f`
- Generated inventory (not a manual audit): GitHub files API, 129 files, +2562/-1586, 8848 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/lfm2.py`, `python/sglang/srt/configs/lfm2_moe.py`, `python/sglang/srt/configs/lfm2_vl.py`, `python/sglang/srt/models/lfm2.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/60045
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/LiquidAI/LFM2.5.mdx`, `docs/src/snippets/configs/LiquidAI/lfm2.5.jsx`; associated commits `9900208af462`
- Generated inventory (not a manual audit): GitHub files API, 17 files, +74/-127, 523 patch lines available.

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

- Link: https://github.com/sgl-project/sglang/pull/60271
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/lfm3.py`; associated commits `2bc4165345a5`
- Generated inventory (not a manual audit): GitHub files API, 321 files, +1749/-2781, 11192 patch lines available.

- `python/sglang/srt/arg_groups/model_overrides/lfm3.py` modified +1/-2 (3 lines); hunks: -34,8 +34,7 @@ def _lfm3_overrides(server_args: Any, hf_config: Any) -> dict:; symbols: _lfm3_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/lfm3.py
@@ -34,8 +34,7 @@ def _lfm3_overrides(server_args: Any, hf_config: Any) -> dict:
-        if not envs.SGLANG_FLASHINFER_USE_PAGED.is_set():
-            envs.SGLANG_FLASHINFER_USE_PAGED.set(True)
+        if envs.SGLANG_FLASHINFER_USE_PAGED.set_if_unset(True):
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
