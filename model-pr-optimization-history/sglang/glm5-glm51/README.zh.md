# SGLang GLM-5 Series 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` | [#45655](https://github.com/sgl-project/sglang/pull/45655) |
| `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` | [#31554](https://github.com/sgl-project/sglang/pull/31554), [#34379](https://github.com/sgl-project/sglang/pull/34379), [#35368](https://github.com/sgl-project/sglang/pull/35368), [#36440](https://github.com/sgl-project/sglang/pull/36440), [#39106](https://github.com/sgl-project/sglang/pull/39106), [#39230](https://github.com/sgl-project/sglang/pull/39230), [#39406](https://github.com/sgl-project/sglang/pull/39406), [#40148](https://github.com/sgl-project/sglang/pull/40148), [#40570](https://github.com/sgl-project/sglang/pull/40570), [#41597](https://github.com/sgl-project/sglang/pull/41597), [#42167](https://github.com/sgl-project/sglang/pull/42167), [#42278](https://github.com/sgl-project/sglang/pull/42278), ... (22 total) |
| `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` | [#36440](https://github.com/sgl-project/sglang/pull/36440), [#36519](https://github.com/sgl-project/sglang/pull/36519), [#36544](https://github.com/sgl-project/sglang/pull/36544), [#36608](https://github.com/sgl-project/sglang/pull/36608), [#36660](https://github.com/sgl-project/sglang/pull/36660), [#36719](https://github.com/sgl-project/sglang/pull/36719), [#36740](https://github.com/sgl-project/sglang/pull/36740), [#37109](https://github.com/sgl-project/sglang/pull/37109), [#37380](https://github.com/sgl-project/sglang/pull/37380), [#38522](https://github.com/sgl-project/sglang/pull/38522), [#39213](https://github.com/sgl-project/sglang/pull/39213), [#39273](https://github.com/sgl-project/sglang/pull/39273), ... (27 total) |
| `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` | [#36827](https://github.com/sgl-project/sglang/pull/36827), [#37392](https://github.com/sgl-project/sglang/pull/37392), [#40497](https://github.com/sgl-project/sglang/pull/40497), [#45513](https://github.com/sgl-project/sglang/pull/45513), [#46662](https://github.com/sgl-project/sglang/pull/46662), [#46825](https://github.com/sgl-project/sglang/pull/46825), [#50678](https://github.com/sgl-project/sglang/pull/50678), [#53486](https://github.com/sgl-project/sglang/pull/53486), [#54225](https://github.com/sgl-project/sglang/pull/54225), [#54483](https://github.com/sgl-project/sglang/pull/54483), [#60943](https://github.com/sgl-project/sglang/pull/60943) |
| `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx` | [#60943](https://github.com/sgl-project/sglang/pull/60943), [#61125](https://github.com/sgl-project/sglang/pull/61125) |
| `docs/cookbook/autoregressive/GLM/GLM-5.mdx` | 未匹配到收录的 PR |
| `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` | [#42726](https://github.com/sgl-project/sglang/pull/42726), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#43799](https://github.com/sgl-project/sglang/pull/43799), [#43983](https://github.com/sgl-project/sglang/pull/43983), [#44065](https://github.com/sgl-project/sglang/pull/44065), [#45513](https://github.com/sgl-project/sglang/pull/45513), [#55065](https://github.com/sgl-project/sglang/pull/55065), [#55336](https://github.com/sgl-project/sglang/pull/55336), [#56356](https://github.com/sgl-project/sglang/pull/56356), [#57304](https://github.com/sgl-project/sglang/pull/57304) |
| `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` | [#55065](https://github.com/sgl-project/sglang/pull/55065), [#55336](https://github.com/sgl-project/sglang/pull/55336), [#56356](https://github.com/sgl-project/sglang/pull/56356), [#57304](https://github.com/sgl-project/sglang/pull/57304) |
| `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` | [#45513](https://github.com/sgl-project/sglang/pull/45513), [#55065](https://github.com/sgl-project/sglang/pull/55065), [#55336](https://github.com/sgl-project/sglang/pull/55336), [#56356](https://github.com/sgl-project/sglang/pull/56356), [#57304](https://github.com/sgl-project/sglang/pull/57304) |
| `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx` | [#45655](https://github.com/sgl-project/sglang/pull/45655) |
| `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` | [#31554](https://github.com/sgl-project/sglang/pull/31554) |
| `docs/src/snippets/configs/zai-org/glm-5.2.jsx` | [#33935](https://github.com/sgl-project/sglang/pull/33935), [#34379](https://github.com/sgl-project/sglang/pull/34379), [#39106](https://github.com/sgl-project/sglang/pull/39106), [#39230](https://github.com/sgl-project/sglang/pull/39230), [#39406](https://github.com/sgl-project/sglang/pull/39406), [#40148](https://github.com/sgl-project/sglang/pull/40148), [#40570](https://github.com/sgl-project/sglang/pull/40570), [#41109](https://github.com/sgl-project/sglang/pull/41109), [#42109](https://github.com/sgl-project/sglang/pull/42109), [#42167](https://github.com/sgl-project/sglang/pull/42167), [#42613](https://github.com/sgl-project/sglang/pull/42613), [#45642](https://github.com/sgl-project/sglang/pull/45642), ... (13 total) |
| `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx` | [#36827](https://github.com/sgl-project/sglang/pull/36827) |
| `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` | [#36440](https://github.com/sgl-project/sglang/pull/36440), [#36513](https://github.com/sgl-project/sglang/pull/36513), [#36519](https://github.com/sgl-project/sglang/pull/36519), [#36544](https://github.com/sgl-project/sglang/pull/36544), [#36608](https://github.com/sgl-project/sglang/pull/36608), [#36660](https://github.com/sgl-project/sglang/pull/36660), [#37109](https://github.com/sgl-project/sglang/pull/37109), [#37380](https://github.com/sgl-project/sglang/pull/37380), [#37412](https://github.com/sgl-project/sglang/pull/37412), [#37576](https://github.com/sgl-project/sglang/pull/37576), [#39213](https://github.com/sgl-project/sglang/pull/39213), [#40036](https://github.com/sgl-project/sglang/pull/40036), ... (15 total) |
| `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` | [#36440](https://github.com/sgl-project/sglang/pull/36440), [#36513](https://github.com/sgl-project/sglang/pull/36513), [#36519](https://github.com/sgl-project/sglang/pull/36519), [#36544](https://github.com/sgl-project/sglang/pull/36544), [#36608](https://github.com/sgl-project/sglang/pull/36608), [#36660](https://github.com/sgl-project/sglang/pull/36660), [#36740](https://github.com/sgl-project/sglang/pull/36740), [#37109](https://github.com/sgl-project/sglang/pull/37109), [#37380](https://github.com/sgl-project/sglang/pull/37380), [#37412](https://github.com/sgl-project/sglang/pull/37412), [#37576](https://github.com/sgl-project/sglang/pull/37576), [#38522](https://github.com/sgl-project/sglang/pull/38522), ... (24 total) |
| `docs/src/snippets/configs/zai-org/glm-5.3.jsx` | [#36827](https://github.com/sgl-project/sglang/pull/36827), [#36950](https://github.com/sgl-project/sglang/pull/36950), [#37392](https://github.com/sgl-project/sglang/pull/37392), [#40497](https://github.com/sgl-project/sglang/pull/40497), [#46662](https://github.com/sgl-project/sglang/pull/46662) |
| `docs/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx` | [#60943](https://github.com/sgl-project/sglang/pull/60943) |
| `docs/src/snippets/configs/zai-org/glm-5.4.jsx` | [#60943](https://github.com/sgl-project/sglang/pull/60943), [#61125](https://github.com/sgl-project/sglang/pull/61125) |
| `docs/src/snippets/configs/zai-org/glm-5.jsx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/zai-org/glm-51.jsx` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--GLM-5.3-Flash-NVFP4.json` | [#55864](https://github.com/sgl-project/sglang/pull/55864) |
| `python/sglang/cli/_commands/RadixArk--GLM-5.3-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/RadixArk--GLM-5.4-NVFP4.json` | [#60943](https://github.com/sgl-project/sglang/pull/60943) |
| `python/sglang/cli/_commands/amd--GLM-5.2-MXFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/amd--GLM-5.3-Flash-Quark-MXFP4.json` | [#55864](https://github.com/sgl-project/sglang/pull/55864) |
| `python/sglang/cli/_commands/nvidia--GLM-5.2-NVFP4.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/nvidia--GLM-5.3-Flash-NVFP4.json` | [#55864](https://github.com/sgl-project/sglang/pull/55864) |
| `python/sglang/cli/_commands/zai-org--GLM-5.2-FP8.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/zai-org--GLM-5.2.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/zai-org--GLM-5.3-BF16.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/zai-org--GLM-5.3-Flash.json` | [#55864](https://github.com/sgl-project/sglang/pull/55864) |
| `python/sglang/cli/_commands/zai-org--GLM-5.3.json` | 未匹配到收录的 PR |
| `python/sglang/cli/_commands/zai-org--GLM-5.4-FP8.json` | [#60943](https://github.com/sgl-project/sglang/pull/60943) |
| `python/sglang/cli/_commands/zai-org--GLM-5.4.json` | [#60943](https://github.com/sgl-project/sglang/pull/60943) |
| `python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py` | [#45862](https://github.com/sgl-project/sglang/pull/45862) |
| `python/sglang/srt/arg_groups/glm5_next_hook.py` | [#42905](https://github.com/sgl-project/sglang/pull/42905) |
| `python/sglang/srt/arg_groups/model_overrides/glm5_next.py` | [#50018](https://github.com/sgl-project/sglang/pull/50018) |
| `python/sglang/srt/configs/glm5_next.py` | [#36507](https://github.com/sgl-project/sglang/pull/36507), [#42044](https://github.com/sgl-project/sglang/pull/42044), [#44093](https://github.com/sgl-project/sglang/pull/44093), [#44098](https://github.com/sgl-project/sglang/pull/44098) |
| `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py` | [#43305](https://github.com/sgl-project/sglang/pull/43305) |
| `python/sglang/srt/hf_transformers/common.py` | [#53518](https://github.com/sgl-project/sglang/pull/53518) |
| `python/sglang/srt/models/glm5_next.py` | [#36507](https://github.com/sgl-project/sglang/pull/36507), [#38546](https://github.com/sgl-project/sglang/pull/38546), [#38621](https://github.com/sgl-project/sglang/pull/38621), [#39200](https://github.com/sgl-project/sglang/pull/39200), [#39273](https://github.com/sgl-project/sglang/pull/39273), [#39688](https://github.com/sgl-project/sglang/pull/39688), [#39720](https://github.com/sgl-project/sglang/pull/39720), [#40466](https://github.com/sgl-project/sglang/pull/40466), [#41161](https://github.com/sgl-project/sglang/pull/41161), [#41198](https://github.com/sgl-project/sglang/pull/41198), [#41870](https://github.com/sgl-project/sglang/pull/41870), [#42044](https://github.com/sgl-project/sglang/pull/42044), ... (24 total) |
| `python/sglang/srt/models/glm5_next_nextn.py` | [#36507](https://github.com/sgl-project/sglang/pull/36507), [#39779](https://github.com/sgl-project/sglang/pull/39779), [#42044](https://github.com/sgl-project/sglang/pull/42044), [#43305](https://github.com/sgl-project/sglang/pull/43305), [#52765](https://github.com/sgl-project/sglang/pull/52765) |
| `python/sglang/srt/multimodal/exact_gpu_image_preprocess.py` | [#55648](https://github.com/sgl-project/sglang/pull/55648) |
| `python/sglang/srt/multimodal/token_space_mm_process/models/glm5_next.py` | [#60525](https://github.com/sgl-project/sglang/pull/60525) |
| `python/sglang/srt/parser/glm53_chat_template.py` | [#45154](https://github.com/sgl-project/sglang/pull/45154) |
| `python/sglang/test/glm53_flash_common.py` | [#44892](https://github.com/sgl-project/sglang/pull/44892) |
| `rust/sglang-processor/src/render/models/glm53.rs` | [#43625](https://github.com/sgl-project/sglang/pull/43625) |
| `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json` | [#43625](https://github.com/sgl-project/sglang/pull/43625) |
| `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json` | [#43625](https://github.com/sgl-project/sglang/pull/43625) |
| `rust/sglang-processor/tests/fixtures/parity/glm-5.3.json` | [#43625](https://github.com/sgl-project/sglang/pull/43625) |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/1p1d-dp8ep8-mtp.yaml` | 未匹配到收录的 PR |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/1p1d-dp8ep8.yaml` | 未匹配到收录的 PR |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/1p1d-mtp.yaml` | 未匹配到收录的 PR |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/1p1d.yaml` | 未匹配到收录的 PR |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/2p1d-ep16-mtp.yaml` | 未匹配到收录的 PR |
| `scripts/ci/slurm/recipes/mi355x-fp4/glm51/1k1k/2p1d-ep16.yaml` | 未匹配到收录的 PR |
| `test/manual/parser/test_glm53_checkpoint_template.py` | 未匹配到收录的 PR |
| `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` | [#22336](https://github.com/sgl-project/sglang/pull/22336) |
| `test/registered/amd/accuracy/mi30x/test_glm51_hisparse_eval_mi30x.py` | 未匹配到收录的 PR |
| `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py` | [#41602](https://github.com/sgl-project/sglang/pull/41602) |
| `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` | [#18911](https://github.com/sgl-project/sglang/pull/18911), [#21710](https://github.com/sgl-project/sglang/pull/21710) |
| `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py` | [#22336](https://github.com/sgl-project/sglang/pull/22336) |
| `test/registered/amd/accuracy/mi35x/test_glm51_hisparse_eval_mi35x.py` | 未匹配到收录的 PR |
| `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py` | [#26396](https://github.com/sgl-project/sglang/pull/26396) |
| `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py` | [#41602](https://github.com/sgl-project/sglang/pull/41602) |
| `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py` | [#36903](https://github.com/sgl-project/sglang/pull/36903) |
| `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` | [#18911](https://github.com/sgl-project/sglang/pull/18911), [#21710](https://github.com/sgl-project/sglang/pull/21710) |
| `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py` | [#21773](https://github.com/sgl-project/sglang/pull/21773) |
| `test/registered/amd/perf/mi30x/test_glm51_perf_amd.py` | [#22336](https://github.com/sgl-project/sglang/pull/22336) |
| `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py` | [#21710](https://github.com/sgl-project/sglang/pull/21710) |
| `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py` | [#22336](https://github.com/sgl-project/sglang/pull/22336) |
| `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` | [#49614](https://github.com/sgl-project/sglang/pull/49614), [#58969](https://github.com/sgl-project/sglang/pull/58969) |
| `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py` | [#21773](https://github.com/sgl-project/sglang/pull/21773) |
| `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py` | [#21710](https://github.com/sgl-project/sglang/pull/21710) |
| `test/registered/dcp/test_glm52_dcp4_hicache_amd.py` | [#54345](https://github.com/sgl-project/sglang/pull/54345) |
| `test/registered/dcp/test_glm53_dcp2.py` | [#43735](https://github.com/sgl-project/sglang/pull/43735) |
| `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` | [#43774](https://github.com/sgl-project/sglang/pull/43774), [#49089](https://github.com/sgl-project/sglang/pull/49089) |
| `test/registered/e2e/models/test_dsa_glm52_dp_mtp.py` | 未匹配到收录的 PR |
| `test/registered/e2e/models/test_dsa_glm52_hisparse.py` | [#44192](https://github.com/sgl-project/sglang/pull/44192), [#44256](https://github.com/sgl-project/sglang/pull/44256), [#44303](https://github.com/sgl-project/sglang/pull/44303), [#44597](https://github.com/sgl-project/sglang/pull/44597) |
| `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py` | [#38725](https://github.com/sgl-project/sglang/pull/38725) |
| ... | 33 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 147
- 原文档显式引用补充 PR 数: 56
- 当前文档总 PR 数: 203
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-02-10 | [#18521](https://github.com/sgl-project/sglang/pull/18521) | merged | Support GlmMoeDsaForCausalLM | `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/server_args.py` |
| 2026-02-16 | [#18804](https://github.com/sgl-project/sglang/pull/18804) | merged | Fix GLM-5 fused shared expert | `python/sglang/srt/models/glm4_moe.py` |
| 2026-02-25 | [#18911](https://github.com/sgl-project/sglang/pull/18911) | merged | [AMD] [GLM-5 Day 0] Add GLM-5 nightly test | `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` |
| 2026-03-09 | [#20062](https://github.com/sgl-project/sglang/pull/20062) | merged | [V32/GLM5] Control the threshold of applying dense attention with an environ | `python/sglang/srt/layers/attention/nsa_backend.py`, `python/sglang/srt/server_args.py`, `test/registered/quant/test_deepseek_v32_fp4_4gpu.py` |
| 2026-04-06 | [#22179](https://github.com/sgl-project/sglang/pull/22179) | merged | [Doc] Fix and improve DeepSeek V3.2/GLM-5 documentation | `docs/basic_usage/deepseek_v32.md` |
| 2026-04-08 | [#21710](https://github.com/sgl-project/sglang/pull/21710) | merged | [AMD] Add GLM-5-FP8 nightly performance benchmarks for MI30x and MI35x | `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` |
| 2026-04-08 | [#22285](https://github.com/sgl-project/sglang/pull/22285) | merged | Add CI tests for GLM-5 | `test/registered/8-gpu-models/test_dsa_models_basic.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py` |
| 2026-04-08 | [#22314](https://github.com/sgl-project/sglang/pull/22314) | merged | [AMD] Fix GLM-5 fp8 KV quant path dispatch on MI300 | `python/sglang/srt/mem_cache/memory_pool.py` |
| 2026-04-09 | [#22336](https://github.com/sgl-project/sglang/pull/22336) | merged | [AMD] Add GLM-5.1-FP8 nightly accuracy and performance benchmarks for MI30x and MI35x | `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py` |
| 2026-04-09 | [#22399](https://github.com/sgl-project/sglang/pull/22399) | merged | [CI] Add GLM-5.1 nightly tests and update Qwen3.5 model | `test/registered/8-gpu-models/test_glm_51_fp8.py`, `test/registered/8-gpu-models/test_qwen35.py`, `test/registered/gb300/test_glm5_fp8.py` |
| 2026-04-13 | [#22712](https://github.com/sgl-project/sglang/pull/22712) | merged | [NPU] update GLM5 running guide | `docs/platforms/ascend/ascend_npu_glm5_examples.md` |
| 2026-04-14 | [#22543](https://github.com/sgl-project/sglang/pull/22543) | merged | GLM-5/5.1 MXFP4 Checkpoint Inference Compatibility Fix | `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/server_args.py` |
| 2026-04-15 | [#21773](https://github.com/sgl-project/sglang/pull/21773) | merged | [AMD][CI] Add GLM-5-MXFP4 accuracy and perf nightly tests for MI35x | `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py` |
| 2026-04-16 | [#22595](https://github.com/sgl-project/sglang/pull/22595) | merged | fix: normalize tool message content for GLM5.1 chat template | `python/sglang/srt/entrypoints/openai/serving_chat.py`, `test/registered/openai_server/basic/test_serving_chat.py` |
| 2026-04-19 | [#22850](https://github.com/sgl-project/sglang/pull/22850) | merged | [AMD] Reduce NSA indexer kernels (weights_proj, k-cache store kernel fusion) | `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` |
| 2026-04-20 | [#23219](https://github.com/sgl-project/sglang/pull/23219) | merged | [AMD] Enable MTP for GLM-5-mxfp4 model | `python/sglang/srt/models/deepseek_nextn.py` |
| 2026-04-23 | [#23060](https://github.com/sgl-project/sglang/pull/23060) | merged | [fix] Fix dynamic chunking profiling crash on GLM-5 models | `python/sglang/srt/managers/scheduler_pp_mixin.py` |
| 2026-04-23 | [#23540](https://github.com/sgl-project/sglang/pull/23540) | merged | docs: split MI300X and MI325X options in GLM-5.1 generator | `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx` |
| 2026-05-08 | [#23708](https://github.com/sgl-project/sglang/pull/23708) | merged | [NPU][Doc] Update GLM-5 docs, enabling deepep by default | `docs/platforms/ascend/ascend_npu_glm5_examples.md` |
| 2026-05-16 | [#25453](https://github.com/sgl-project/sglang/pull/25453) | merged | [CI] Lower mem-fraction-static for GLM-5.1 FP8 8-GPU test to 0.85 | `test/registered/8-gpu-models/test_glm_51_fp8.py` |
| 2026-05-19 | [#25735](https://github.com/sgl-project/sglang/pull/25735) | merged | [NPU] [DOCS] Improved the usability of Ascend NPU documents | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` |
| 2026-05-20 | [#25814](https://github.com/sgl-project/sglang/pull/25814) | merged | Update GLM-5 H200 FP8 | `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx` |
| 2026-05-20 | [#25821](https://github.com/sgl-project/sglang/pull/25821) | merged | [Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename | `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py` |
| 2026-05-21 | [#25266](https://github.com/sgl-project/sglang/pull/25266) | merged | [AMD][CI] Clean up AMD nightly + pr-test workflows | `.github/workflows/nightly-test-amd-rocm720.yml`, `.github/workflows/nightly-test-amd.yml`, `.github/workflows/pr-test-amd-rocm720.yml` |
| 2026-05-27 | [#26396](https://github.com/sgl-project/sglang/pull/26396) | merged | [AMD] [CI] Add GLM-5.1 MXFP4 TP2 accuracy gate | `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py` |
| 2026-06-02 | [#25813](https://github.com/sgl-project/sglang/pull/25813) | merged | docs(cookbook): port popular model usage guides into cookbook pages | `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` |
| 2026-06-03 | [#27001](https://github.com/sgl-project/sglang/pull/27001) | merged | [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests | `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` |
| 2026-06-10 | [#27708](https://github.com/sgl-project/sglang/pull/27708) | merged | [Docs] Add GLM-5.1 NVFP4 to cookbook | `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` |
| 2026-06-11 | [#27964](https://github.com/sgl-project/sglang/pull/27964) | merged | [Spec] Retire Spec V1 | `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py` |
| 2026-06-16 | [#28437](https://github.com/sgl-project/sglang/pull/28437) | merged | docs(cookbook): add GLM-5.2 deployment cookbook | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-06-16 | [#28448](https://github.com/sgl-project/sglang/pull/28448) | merged | docs(cookbook): tune GLM-5.2 MTP to 5-1-6 and simplify launch flags | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-06-16 | [#28454](https://github.com/sgl-project/sglang/pull/28454) | merged | docs(cookbook): fix GLM-5.2 thinking toggle kwarg + document reasoning effort | `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-06-17 | [#28433](https://github.com/sgl-project/sglang/pull/28433) | merged | [Ascend]GLM 5.2 deployment | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx` |
| 2026-06-17 | [#28460](https://github.com/sgl-project/sglang/pull/28460) | merged | docs(cookbook): verify GLM-5.2 single-node B300 (FP8 + BF16) | `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-06-18 | [#28607](https://github.com/sgl-project/sglang/pull/28607) | merged | [misc] Drop redundant req_pool_indices_cpu guards; fold hisparse into GLM-5.1 e2e | `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py`, `test/registered/8-gpu-models/test_dsa_models_hisparse.py`, `test/registered/models_e2e/test_dsa_glm5_hisparse.py` |
| 2026-06-19 | [#28536](https://github.com/sgl-project/sglang/pull/28536) | merged | ci: run GB300 nightly suite in the standard Nvidia nightly workflow | `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-06-22 | [#27893](https://github.com/sgl-project/sglang/pull/27893) | merged | [NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` |
| 2026-06-24 | [#27053](https://github.com/sgl-project/sglang/pull/27053) | merged | [BCG][GLM5] perf: BCG support and prefill enhancements | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/models/deepseek_v2.py` |
| 2026-06-25 | [#28103](https://github.com/sgl-project/sglang/pull/28103) | merged | Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test | `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml` |
| 2026-06-25 | [#29194](https://github.com/sgl-project/sglang/pull/29194) | merged | [AMD] [GLM5] GLM-5.1 MXFP4 (MI355X) + enable EAGLE for gfx950 in cookbook | `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` |
| 2026-06-26 | [#29313](https://github.com/sgl-project/sglang/pull/29313) | merged | [AMD] [GLM5] Mark EAGLE verified on MI300X/MI325X (gfx942) in GLM-5.1 cookbook | `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` |
| 2026-06-26 | [#29380](https://github.com/sgl-project/sglang/pull/29380) | merged | [Docs] Add NVFP4 quantization to GLM-5.2 cookbook | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-06-26 | [#29466](https://github.com/sgl-project/sglang/pull/29466) | merged | Update GLM-5.2 B300 and GB300 NVFP4 cookbook settings | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` |
| 2026-06-27 | [#29486](https://github.com/sgl-project/sglang/pull/29486) | merged | [Cookbook] GLM-5.2: tune GB300 NVFP4 recipes + fill benchmarks | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` |
| 2026-06-29 | [#28731](https://github.com/sgl-project/sglang/pull/28731) | merged | [cookbook] drop redundant serve flags (GLM-5.2) + fix M3 page-size note | `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` |
| 2026-06-29 | [#29557](https://github.com/sgl-project/sglang/pull/29557) | merged | [cookbook] GLM-5.2 NVFP4 B300: TP8 recipe + 3 strategies | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` |
| 2026-06-29 | [#29674](https://github.com/sgl-project/sglang/pull/29674) | merged | docs: add B200 NVFP4 recipes + benchmarks to GLM-5.2 cookbook | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` |
| 2026-06-30 | [#28471](https://github.com/sgl-project/sglang/pull/28471) | merged | docs(cookbook): add AMD MI300X/MI325X/MI355X support for GLM-5.2 | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-07-02 | [#29544](https://github.com/sgl-project/sglang/pull/29544) | merged | docs: add PD disaggregation to GLM-5.2 cookbook playground | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/_playground.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-07-03 | [#30021](https://github.com/sgl-project/sglang/pull/30021) | merged | [CI] Add GLM52 NVFP4 MTP B200 tests | `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` |
| 2026-07-09 | [#29421](https://github.com/sgl-project/sglang/pull/29421) | merged | [Feat][GLM5.2] Add DSA Cache Layer Split under Prefill CP | `python/sglang/srt/layers/cp/utils.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` |
| 2026-07-10 | [#30826](https://github.com/sgl-project/sglang/pull/30826) | merged | Update GLM-5.2 NVFP4 cookbook | `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-07-14 | [#30992](https://github.com/sgl-project/sglang/pull/30992) | merged | support GLM-5.2 MTP index sharing with prefill CP | `python/sglang/srt/layers/attention/dsa/transform_index.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/layers/attention/dsa_backend.py` |
| 2026-07-15 | [#31289](https://github.com/sgl-project/sglang/pull/31289) | merged | [CI] Lower GLM-5.2 NVFP4 MTP speed threshold | `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` |
| 2026-07-17 | [#31512](https://github.com/sgl-project/sglang/pull/31512) | merged | Add nightly test for GLM5.2 LayerSplit | `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py` |
| 2026-07-17 | [#31577](https://github.com/sgl-project/sglang/pull/31577) | merged | [Doc] Update GLM5.2 Cookbook with LayerSplit usage | `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-08-07 | [#32120](https://github.com/sgl-project/sglang/pull/32120) | merged | [AMD][DI][CI] 8/N Add GLM-5.2 MXFP4 1P1D DI/CI recipes (base + MTP + DP8/EP8) | `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml` |
| 2026-08-07 | [#33935](https://github.com/sgl-project/sglang/pull/33935) | merged | Clean GLM-5.2 NVFP4 cookbook | `docs/src/snippets/configs/zai-org/glm-5.2.jsx` |
| 2026-08-12 | [#34379](https://github.com/sgl-project/sglang/pull/34379) | merged | [AMD] GLM 5.2 MXFP4 SGLANG COOKBOOK | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-08-12 | [#34476](https://github.com/sgl-project/sglang/pull/34476) | merged | [AMD][DI][CI] Add GLM-5.2 MXFP4 wide-EP16 2P1D nightly recipes | `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml` |
| 2026-08-14 | [#31554](https://github.com/sgl-project/sglang/pull/31554) | merged | [Docs] Fill GLM-5.2 H200 FP8 speed cells (low-latency, balanced); fix MTP notation | `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-08-20 | [#32570](https://github.com/sgl-project/sglang/pull/32570) | merged | [AMD] Add GLM-5.2 MI35x nightly accuracy and perf benchmark | `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py` |
| 2026-08-26 | [#36281](https://github.com/sgl-project/sglang/pull/36281) | merged | [Unified Cache]: add glm5.2 per commit ci | `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py` |
| 2026-08-26 | [#36440](https://github.com/sgl-project/sglang/pull/36440) | merged | Add GLM-5.3-Flash cookbook | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-26 | [#36513](https://github.com/sgl-project/sglang/pull/36513) | merged | GLM-5.3-Flash cookbook: FP8 KV + TRT-LLM benchmark cards and Blackwell default | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` |
| 2026-08-26 | [#36519](https://github.com/sgl-project/sglang/pull/36519) | merged | GLM-5.3-Flash cookbook: default Blackwell recipes to FP8 KV + TRT-LLM DSA | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-27 | [#36544](https://github.com/sgl-project/sglang/pull/36544) | merged | GLM-5.3-Flash cookbook: HiCache for LL, fusion-flag drop, EAGLE, default-cell numbers, DCP4 overlay | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-27 | [#36608](https://github.com/sgl-project/sglang/pull/36608) | merged | [AMD] Add GLM-5.3-Flash recipes for MI300X, MI325X, and MI355X | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-27 | [#36660](https://github.com/sgl-project/sglang/pull/36660) | merged | cookbook: fix GLM-5.3-Flash speculative flag, size Hopper memory, record GSM8K | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-27 | [#36719](https://github.com/sgl-project/sglang/pull/36719) | merged | [Docs] GLM-5.3-Flash: point at compute-mamba-ratio for the KDA/KV pool split | `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-27 | [#36740](https://github.com/sgl-project/sglang/pull/36740) | merged | cookbook: add a Speculative card to the GLM-5.3-Flash playground | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-08-28 | [#36827](https://github.com/sgl-project/sglang/pull/36827) | merged | [Docs] Add GLM-5.3 cookbook | `docs/src/snippets/configs/zai-org/glm-5.3.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-08-29 | [#36950](https://github.com/sgl-project/sglang/pull/36950) | merged | [Docs] Restore the AIME25 label so GLM-5.3 FP8 and BF16 scores render again | `docs/src/snippets/configs/zai-org/glm-5.3.jsx` |
| 2026-08-31 | [#36459](https://github.com/sgl-project/sglang/pull/36459) | merged | [NPU] Fix evalscope accuracy parsing and add glm5_1 aime26 request timeout | `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py` |
| 2026-09-01 | [#37109](https://github.com/sgl-project/sglang/pull/37109) | merged | [Docs] Add NVFP4 section to GLM-5.3-Flash cookbook | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-09-01 | [#37380](https://github.com/sgl-project/sglang/pull/37380) | merged | Revert "[AMD] Add GLM-5.3-Flash recipes for MI300X, MI325X, and MI355X (#36608)" | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-09-01 | [#37392](https://github.com/sgl-project/sglang/pull/37392) | merged | [Cookbook] Add the DFlash2 speculative option to GLM-5.3 | `docs/src/snippets/configs/zai-org/glm-5.3.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-09-01 | [#37412](https://github.com/sgl-project/sglang/pull/37412) | merged | [Docs] GLM-5.3-Flash cookbook: add NVFP4 FP8+TRT-LLM benchmark rows (follow-up to #37109) | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` |
| 2026-09-02 | [#35368](https://github.com/sgl-project/sglang/pull/35368) | merged | Update GLM-5.2 NVFP4 B200/B300 for AgentX HiCache | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-03 | [#37576](https://github.com/sgl-project/sglang/pull/37576) | merged | [Docs] GLM-5.3-Flash cookbook: drop stale EP caveat, add B300/H100/B200 FP8 speed data | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` |
| 2026-09-06 | [#36507](https://github.com/sgl-project/sglang/pull/36507) | merged | GLM-5.3-Flash support | `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/configs/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py` |
| 2026-09-09 | [#38621](https://github.com/sgl-project/sglang/pull/38621) | merged | [Model] Support GLM-5.3 Flash NVFP4 loading | `test/registered/unit/models/test_glm5_next_modelopt.py`, `python/sglang/srt/models/glm5_next.py` |
| 2026-09-09 | [#38725](https://github.com/sgl-project/sglang/pull/38725) | merged | Relax GSM8K thresholds for the GLM-5.2 DSA-MTP variants | `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` |
| 2026-09-10 | [#38522](https://github.com/sgl-project/sglang/pull/38522) | merged | Add Opt-In for GLM-5.3 Flash breakable prefill CUDA graphs | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `python/sglang/srt/layers/attention/dsa/kpool_prefill_cuda_graph.py` |
| 2026-09-10 | [#38775](https://github.com/sgl-project/sglang/pull/38775) | merged | [NPU] Set DEEPEP_HYBRID_DEPLOYMENT for new DeepEP tests; switch glm5_2 to w8a8; tune nightly timeouts | `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py`, `test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py` |
| 2026-09-11 | [#39106](https://github.com/sgl-project/sglang/pull/39106) | merged | [AMD] Use the triton DSA backend for GLM-5.2 MXFP4 on MI355X | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-12 | [#39213](https://github.com/sgl-project/sglang/pull/39213) | merged | [Docs] GLM-5.3-Flash cookbook: fixed MTP 5/1/6, EP1 + flashinfer_trtllm on Blackwell | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-09-12 | [#39230](https://github.com/sgl-project/sglang/pull/39230) | merged | [AMD] Document GLM-5.2 MXFP4 recipe update on MI355X | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-14 | [#39406](https://github.com/sgl-project/sglang/pull/39406) | merged | [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260916 | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-16 | [#39720](https://github.com/sgl-project/sglang/pull/39720) | merged | [Fix] Fix GLM5 mHC PP forward | `python/sglang/srt/models/glm5_next.py` |
| 2026-09-17 | [#40036](https://github.com/sgl-project/sglang/pull/40036) | merged | [Docs] GLM-5.3-Flash cookbook: temporarily remove the DCP option | `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-09-18 | [#40148](https://github.com/sgl-project/sglang/pull/40148) | merged | [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260916, use HIP Top-K | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-20 | [#39200](https://github.com/sgl-project/sglang/pull/39200) | merged | [Perf] Fuse the glm5_next mHC attn->MLP boundary | `python/sglang/srt/models/glm5_next.py` |
| 2026-09-20 | [#39688](https://github.com/sgl-project/sglang/pull/39688) | merged | Fuse GLM-5.3-Flash KDA projections and prefill metadata | `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_bfg_fusion.py` |
| 2026-09-21 | [#40570](https://github.com/sgl-project/sglang/pull/40570) | merged | [AMD] Enable HiCache for GLM-5.2 MI355X throughput recipe | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-22 | [#38546](https://github.com/sgl-project/sglang/pull/38546) | merged | [AMD] [GLM-5.3-Flash Day 0] Enable FP8 and Quark MXFP4 MoE on gfx950 | `python/sglang/srt/models/glm5_next.py`, `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` |
| 2026-09-22 | [#39779](https://github.com/sgl-project/sglang/pull/39779) | merged | [AMD] [GLM-5.3-Flash Day 0] Load the MXFP4 MTP draft layer | `test/registered/unit/models/test_glm5_next_modelopt.py`, `python/sglang/srt/models/glm5_next_nextn.py` |
| 2026-09-22 | [#40497](https://github.com/sgl-project/sglang/pull/40497) | merged | [Docs] GLM-5.3/5.3-Flash cookbooks: enable reasoning/tool-call parsers by default via auto | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-09-23 | [#40466](https://github.com/sgl-project/sglang/pull/40466) | merged | [deepep_v2] support GLM-5.3-Flash (Glm5NextForConditionalGeneration) | `python/sglang/srt/models/glm5_next.py` |
| 2026-09-23 | [#40862](https://github.com/sgl-project/sglang/pull/40862) | merged | [CI] Update GLM-5.3-Flash H200/B200 test args | `test/registered/e2e/models/test_glm53_flash_b200.py`, `test/registered/e2e/models/test_glm53_flash_h200.py` |
| 2026-09-24 | [#39816](https://github.com/sgl-project/sglang/pull/39816) | merged | Refactor the Cute-DSL AR fusion to support DeepseekV2 archs (GLM-5.3, etc.) | `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py`, `python/sglang/srt/layers/moe/cutedsl_ar_fusion.py`, `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py` |
| 2026-09-24 | [#41109](https://github.com/sgl-project/sglang/pull/41109) | merged | [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260923 daily | `docs/src/snippets/configs/zai-org/glm-5.2.jsx` |
| 2026-09-25 | [#41198](https://github.com/sgl-project/sglang/pull/41198) | merged | [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit | `python/sglang/srt/models/glm5_next.py` |
| 2026-09-25 | [#41207](https://github.com/sgl-project/sglang/pull/41207) | merged | [CI] Move GLM-5.2 layer-split test to extra-b-test-8-gpu-b300 | `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py` |
| 2026-09-28 | [#36903](https://github.com/sgl-project/sglang/pull/36903) | merged | [AMD] Add GLM-5.3-Flash MI35x nightly test | `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py` |
| 2026-09-28 | [#41161](https://github.com/sgl-project/sglang/pull/41161) | merged | [AMD] [GLM5] Fuse shared expert into AITER MoE on gfx950 | `python/sglang/srt/models/glm5_next.py`, `test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py` |
| 2026-09-28 | [#41597](https://github.com/sgl-project/sglang/pull/41597) | merged | [Docs][AMD] Update GLM-5.2 MI355X daily image | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-09-29 | [#41464](https://github.com/sgl-project/sglang/pull/41464) | merged | [AMD] Fix GLM-5.3 quark MoE MI35x test runner config | `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` |
| 2026-09-29 | [#41602](https://github.com/sgl-project/sglang/pull/41602) | merged | [AMD] Add GLM-5.3 MI30x and MI35x nightly accuracy tests | `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py` |
| 2026-09-30 | [#41135](https://github.com/sgl-project/sglang/pull/41135) | merged | [AMD][DI][CI] Leave the GLM-5.2 MTP decode room to load its Triton kernels | `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` |
| 2026-10-01 | [#39273](https://github.com/sgl-project/sglang/pull/39273) | merged | [AMD] [GLM-5.3-Flash] Enable FP8 and MXFP4 serving on gfx950 | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `test/registered/unit/models/test_glm5_next_modelopt.py`, `python/sglang/srt/models/glm5_next.py` |
| 2026-10-01 | [#41986](https://github.com/sgl-project/sglang/pull/41986) | merged | [Docs] Add NVIDIA NVFP4 checkpoint to GLM-5.3-Flash cookbook | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-10-02 | [#42109](https://github.com/sgl-project/sglang/pull/42109) | merged | [Docs] GLM-5.2 GB300 NVFP4: add env vars from InferenceX AgentX recipe | `docs/src/snippets/configs/zai-org/glm-5.2.jsx` |
| 2026-10-02 | [#42278](https://github.com/sgl-project/sglang/pull/42278) | merged | [Docs][AMD] Update GLM-5.2 MI355X daily image to 20260930 | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-10-03 | [#41870](https://github.com/sgl-project/sglang/pull/41870) | merged | [AMD] GLM-5.3-Flash: fuse shared expert and KDA projections on Quark MXFP4 | `test/registered/unit/models/test_glm5_next_bfg_fusion.py`, `python/sglang/srt/models/glm5_next.py` |
| 2026-10-06 | [#42167](https://github.com/sgl-project/sglang/pull/42167) | merged | [Docs] GLM-5.2: move GB300 AgentX recipe to the agentic HiCache section and drop no-op settings | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-10-06 | [#42613](https://github.com/sgl-project/sglang/pull/42613) | merged | docs(cookbook): enable Top-K v2 for GLM-5.2 MI355X MTP | `docs/src/snippets/configs/zai-org/glm-5.2.jsx` |
| 2026-10-06 | [#42693](https://github.com/sgl-project/sglang/pull/42693) | merged | [GLM-5.3-Flash] Autotune MoE kernels at prefill sizes | `python/sglang/srt/models/glm5_next.py` |
| 2026-10-07 | [#42905](https://github.com/sgl-project/sglang/pull/42905) | merged | [KDA] Default GLM-5-Next spec verify to the CuTe DSL KDA kernel | `python/sglang/srt/arg_groups/glm5_next_hook.py` |
| 2026-10-07 | [#43015](https://github.com/sgl-project/sglang/pull/43015) | merged | [Docs] GLM-5.3-Flash: measured MI355X MXFP4 agentic recipe | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-10-08 | [#42726](https://github.com/sgl-project/sglang/pull/42726) | merged | [Docs] Cookbook: interactive SemiAnalysis InferenceX AgentX launches for GLM-5.2, DeepSeek-V4 and DeepSeek-V4.1 | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-10-09 | [#42044](https://github.com/sgl-project/sglang/pull/42044) | merged | [CP] GLM-5.3-Flash Prefill CP implemented on layer boundaries | `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`, `python/sglang/srt/configs/glm5_next.py` |
| 2026-10-09 | [#43083](https://github.com/sgl-project/sglang/pull/43083) | merged | [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1 | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-10-09 | [#42845](https://github.com/sgl-project/sglang/pull/42845) | merged | [GLM-5.3-Flash] Enable breakable prefill CUDA graph by default | `test/registered/e2e/models/test_glm53_flash_b200.py`, `python/sglang/srt/arg_groups/cuda_graph_hook.py`, `python/sglang/srt/arg_groups/pipeline.py` |
| 2026-10-12 | [#43802](https://github.com/sgl-project/sglang/pull/43802) | merged | [Docs] Update GLM-5.3-Flash playground: B300 default, CP8, EP and PD | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-10-12 | [#43799](https://github.com/sgl-project/sglang/pull/43799) | merged | [Docs] Cookbook: refresh SemiAnalysis AgentX launches (GLM-5.2 B300, DeepSeek-V4.1 GB300) | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-10-13 | [#43983](https://github.com/sgl-project/sglang/pull/43983) | merged | [Docs] Cookbook: refresh SemiAnalysis AgentX launches (DeepSeek-V4.1 GB200/GB300, GLM-5.2 FP8 B300) | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-10-13 | [#43975](https://github.com/sgl-project/sglang/pull/43975) | merged | [CI] Use sgl-eval for GLM-5.3-Flash GSM8K tests | `test/registered/e2e/models/test_glm53_flash_b200.py` |
| 2026-10-13 | [#41790](https://github.com/sgl-project/sglang/pull/41790) | merged | [DSA] Q8KV8 FP8 Sparse Prefill on GLM-5.3-Flash with BF16 KV Cache | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-10-13 | [#43735](https://github.com/sgl-project/sglang/pull/43735) | merged | [DCP] Decode context parallelism for DSA (GLM-5.2 / GLM-5.3) with MTP | `test/registered/dcp/test_glm53_dcp2.py`, `python/sglang/srt/layers/attention/dsa/dsa_dcp.py`, `python/sglang/srt/layers/attention/dsa_backend.py` |
| 2026-10-14 | [#44098](https://github.com/sgl-project/sglang/pull/44098) | merged | [GLM-5.3-Flash] Drop the NextN layer from the KDA state pool | `python/sglang/srt/configs/glm5_next.py` |
| 2026-10-14 | [#44192](https://github.com/sgl-project/sglang/pull/44192) | merged | [CI] glm5.2: Temporarily disable PD HiSparse+MTP B300 test | `test/registered/e2e/models/test_dsa_glm52_hisparse.py` |
| 2026-10-14 | [#44065](https://github.com/sgl-project/sglang/pull/44065) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main (GLM-5.2 NVFP4 B300 agg TP4, Dynamo frontend counts) | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-10-14 | [#43625](https://github.com/sgl-project/sglang/pull/43625) | merged | [sgl-router] Render GLM-5.3 and GLM-5.3-Flash through sglang-processor | `rust/sglang-processor/src/render/models/glm53.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json`, `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json` |
| 2026-10-14 | [#44256](https://github.com/sgl-project/sglang/pull/44256) | merged | [Fix] glm5.2: Align PD HiSparse prefill KV layout | `test/registered/e2e/models/test_dsa_glm52_hisparse.py` |
| 2026-10-14 | [#44303](https://github.com/sgl-project/sglang/pull/44303) | merged | [Fix] glm5.2: Align HiSparse warmup backends and move test to nightly | `test/registered/e2e/models/test_dsa_glm52_hisparse.py` |
| 2026-10-15 | [#44093](https://github.com/sgl-project/sglang/pull/44093) | merged | [Fix] glm5_next: Correct num_experts_per_tok default to 8 | `python/sglang/srt/configs/glm5_next.py` |
| 2026-10-17 | [#44597](https://github.com/sgl-project/sglang/pull/44597) | merged | [CI] glm5.2: Keep EOS in HiSparse needle test output | `test/registered/e2e/models/test_dsa_glm52_hisparse.py` |
| 2026-10-18 | [#44892](https://github.com/sgl-project/sglang/pull/44892) | merged | [Fix] [H200] ci: Split GLM-5.3-Flash serving recipes into separate tests | `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py`, `test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py`, `python/sglang/test/glm53_flash_common.py` |
| 2026-10-20 | [#45154](https://github.com/sgl-project/sglang/pull/45154) | merged | [Feat] glm-5.3: Render GLM-5.3 and GLM-5.3-Flash chat prompts with a Python chat template | `test/registered/unit/parser/test_glm53_chat_template.py`, `python/sglang/srt/parser/glm53_chat_template.py` |
| 2026-10-21 | [#45326](https://github.com/sgl-project/sglang/pull/45326) | merged | [Doc] cookbook: add TPU7x recipe for GLM-5.3-Flash | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-10-21 | [#45513](https://github.com/sgl-project/sglang/pull/45513) | merged | [Doc] cookbook: Add GLM-5.3 AgentX section and refresh with eight open InferenceX PRs | `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-10-23 | [#43774](https://github.com/sgl-project/sglang/pull/43774) | merged | [Feat] glm5.3flash: Support padded CP BCG and prefix replay with PD/DFlash2 | `test/registered/e2e/models/test_glm53_flash_b200.py`, `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`, `python/sglang/srt/layers/cp/bcg/interleave_bcg.py` |
| 2026-10-26 | [#45642](https://github.com/sgl-project/sglang/pull/45642) | merged | [Doc] [NPU] cookbook: add A3 deployment scenarios to GLM-5.2 | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-10-29 | [#46825](https://github.com/sgl-project/sglang/pull/46825) | merged | [Doc] [AMD] cookbook: Add GLM-5.3 MI355X AgentX recipe | `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-10-30 | [#47331](https://github.com/sgl-project/sglang/pull/47331) | merged | [Doc] [AMD] cookbook: Add DCP4 to the GLM-5.2 MI355X MXFP4 high-throughput recipe | `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-10-31 | [#47615](https://github.com/sgl-project/sglang/pull/47615) | merged | [Doc] [AMD] cookbook: Add GLM-5.2 MI355X AgentX recipe | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-11-06 | [#46662](https://github.com/sgl-project/sglang/pull/46662) | merged | [Doc] [AMD] GLM-5.3: Enable MTP on MI355X and add the agentic recipe with the AMD monokernel | `docs/src/snippets/configs/zai-org/glm-5.3.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-11-07 | [#47893](https://github.com/sgl-project/sglang/pull/47893) | merged | [Perf] [NVIDIA] glm5_next: Run the fused KDA decode kernel at 8 and 16 heads per rank | `python/sglang/srt/models/glm5_next.py` |
| 2026-11-10 | [#48807](https://github.com/sgl-project/sglang/pull/48807) | merged | [Test] [Ascend] npu: GLM-5.3 1P1D accuracy cases + weekday gsm8k | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` |
| 2026-11-11 | [#49071](https://github.com/sgl-project/sglang/pull/49071) | merged | [Doc] GLM-5.3-Flash: Add B300 TP4 AgentX tuning results | `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-11-11 | [#49614](https://github.com/sgl-project/sglang/pull/49614) | merged | [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX GLM-5.2 MXFP4 MTP curve on MI35x | `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` |
| 2026-11-12 | [#50018](https://github.com/sgl-project/sglang/pull/50018) | merged | [Perf] model_overrides: Default GLM-5.3-Flash to an agentic Mamba pool split | `python/sglang/srt/arg_groups/model_overrides/glm5_next.py` |
| 2026-11-12 | [#50041](https://github.com/sgl-project/sglang/pull/50041) | merged | [Doc] cookbook: Pin GLM-5.3-Flash high-throughput recipes to mamba ratio 0.9 | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-11-14 | [#50456](https://github.com/sgl-project/sglang/pull/50456) | merged | [Doc] [AMD] cookbook: Refresh GLM-5.2 MI355X AgentX recipe | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-11-15 | [#49089](https://github.com/sgl-project/sglang/pull/49089) | merged | [Feat] glm5.3flash: Allow PD prefill CP with native MTP or without speculative decoding | `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`, `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py` |
| 2026-11-16 | [#45655](https://github.com/sgl-project/sglang/pull/45655) | merged | [Doc] [NPU] cookbook: add A3 deployment scenarios to GLM-5.1 | `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` |
| 2026-11-16 | [#50678](https://github.com/sgl-project/sglang/pull/50678) | merged | [Doc] [AMD] cookbook: Run the GLM-5.3 MI355X AgentX TP4 command with write-back HiCache | `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-11-17 | [#43305](https://github.com/sgl-project/sglang/pull/43305) | merged | [Feat] [NPU] glm5: Support GLM-5.3-Flash on Ascend A3/A5 | `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`, `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py` |
| 2026-11-18 | [#50965](https://github.com/sgl-project/sglang/pull/50965) | merged | [Test] [Ascend] npu: Rotate GLM-5.3 DCP/PCP accuracy suites by date parity and disable EPLB | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` |
| 2026-11-19 | [#51172](https://github.com/sgl-project/sglang/pull/51172) | merged | [Doc] [AMD] cookbook: Add the GLM-5.3-Flash MI300X and MI325X AgentX commands from InferenceX | `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-11-22 | [#47047](https://github.com/sgl-project/sglang/pull/47047) | merged | [Fix] glm5_next: Gather DFlash aux hidden states for every scattered MoE all-to-all backend | `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py` |
| 2026-11-22 | [#50906](https://github.com/sgl-project/sglang/pull/50906) | merged | [Feat] glm5_next: Support LayerNorm sequence parallelism | `test/registered/unit/models/test_glm5_next_layernorm_sp.py`, `python/sglang/srt/models/glm5_next.py` |
| 2026-11-23 | [#52484](https://github.com/sgl-project/sglang/pull/52484) | merged | [CI] [NPU] test: Collect pod logs on failure and add L3 Mooncake HiCache to the GLM-5.3 PCP GPQA case | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` |
| 2026-11-25 | [#52460](https://github.com/sgl-project/sglang/pull/52460) | merged | [Doc] [AMD] glm-5.2: PD disaggregation on MI355X with the Infera router | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-11-27 | [#53486](https://github.com/sgl-project/sglang/pull/53486) | merged | [Doc] [AMD] GLM-5.3: Add the MI355X FP8 DCP4 recipe for concurrency 16-24 | `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-11-28 | [#49812](https://github.com/sgl-project/sglang/pull/49812) | merged | [Fix] [AMD] deterministic: Batch-invariant mHC pre for GLM-5.3 on ROCm | `python/sglang/srt/models/glm5_next.py` |
| 2026-11-30 | [#42795](https://github.com/sgl-project/sglang/pull/42795) | merged | [Fix] lora: Correct GLM-5.3 Flash projection dimensions | `python/sglang/srt/models/glm5_next.py` |
| 2026-12-01 | [#54225](https://github.com/sgl-project/sglang/pull/54225) | merged | [Doc] [AMD] GLM-5.3: Align the MI355X FP8 C1-C10 recipes with InferenceX #5168 | `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` |
| 2026-12-01 | [#54345](https://github.com/sgl-project/sglang/pull/54345) | merged | [Fix] [AMD] test: Bound the GLM-5.2 DCP4 evicted HiCache GSM8K budget | `test/registered/dcp/test_glm52_dcp4_hicache_amd.py` |
| 2026-12-01 | [#54483](https://github.com/sgl-project/sglang/pull/54483) | merged | [Doc] [AMD] GLM-5.2/5.3: Align the MI355X MXFP4 recipes with InferenceX #5306 | `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-12-02 | [#54356](https://github.com/sgl-project/sglang/pull/54356) | merged | [Test] [NPU] glm5_3: Fail fast on a stuck PD warmup in the DCP case | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` |
| 2026-12-02 | [#54619](https://github.com/sgl-project/sglang/pull/54619) | merged | [Doc] [AMD] GLM-5.2: Restore the MI355X MXFP4 Gluon recipe | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-12-03 | [#55065](https://github.com/sgl-project/sglang/pull/55065) | merged | [Doc] cookbook: Add GLM-5.3-Flash AgentX launches and refresh SemiAnalysis AgentX lanes | `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-12-04 | [#55336](https://github.com/sgl-project/sglang/pull/55336) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300) | `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` |
| 2026-12-07 | [#53518](https://github.com/sgl-project/sglang/pull/53518) | merged | [Fix] tokenizer: Stop GLM-5.3 at a generated assistant turn marker | `python/sglang/srt/hf_transformers/common.py` |
| 2026-12-07 | [#45862](https://github.com/sgl-project/sglang/pull/45862) | merged | [Perf] [NVIDIA] gemm: Add W8A16 small-M GEMM for GLM-5.2 block-FP8 decode projections | `test/registered/kernels/ops/gemm/test_dsv3_fused_a_gemm.py`, `test/registered/kernels/benchmark/gemm/bench_dsv3_fused_a_gemm.py`, `python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py` |
| 2026-12-07 | [#53533](https://github.com/sgl-project/sglang/pull/53533) | merged | [Test] [NPU] deepseek_v4/glm5_3: enable breakable prefill graph in accuracy cases | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` |
| 2026-12-07 | [#55321](https://github.com/sgl-project/sglang/pull/55321) | merged | [Test] [NPU] glm5.3-flash: add the W8A8 1P1D 16P perf and accuracy cases | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` |
| 2026-12-07 | [#46426](https://github.com/sgl-project/sglang/pull/46426) | merged | [Perf] [NVIDIA] GLM-5.3-Flash: Add opt-in FP8 for the BF16 KDA projections | `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_bfg_fusion.py`, `test/registered/kernels/ops/gemm/test_glm53_kda_fp8_projection.py` |
| 2026-12-07 | [#55648](https://github.com/sgl-project/sglang/pull/55648) | merged | [Fix] mm: Make GLM-4.1V/4.5V/4.6V and GLM-5.3-Flash GPU image preprocessing bit-exact | `python/sglang/srt/multimodal/exact_gpu_image_preprocess.py`, `test/registered/unit/multimodal/test_exact_gpu_image_preprocess.py` |
| 2026-12-08 | [#56151](https://github.com/sgl-project/sglang/pull/56151) | merged | [CI] [NPU] npu-nightly: Fix GLM-5.3-Flash router policy and Kimi-K3 32P warmup timeout | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` |
| 2026-12-08 | [#56356](https://github.com/sgl-project/sglang/pull/56356) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200) | `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-12-09 | [#56770](https://github.com/sgl-project/sglang/pull/56770) | merged | [Doc] [AMD] cookbook: Move the GLM-5.2 MI355X AgentX recipe to the rocm724-mi35x-20261202 and put DCP4 on HiCache | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-12-10 | [#56929](https://github.com/sgl-project/sglang/pull/56929) | merged | [Test] [NPU] glm5.3: add HiCache L3 Mooncake storage to DCP and PCP accuracy cases | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` |
| 2026-12-11 | [#55224](https://github.com/sgl-project/sglang/pull/55224) | merged | [Fix] GLM-5.3-Flash: Relay image embeddings across MTP prefill stages | `python/sglang/srt/models/glm5_next.py` |
| 2026-12-11 | [#57304](https://github.com/sgl-project/sglang/pull/57304) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg) | `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` |
| 2026-12-13 | [#57359](https://github.com/sgl-project/sglang/pull/57359) | merged | [Doc] [AMD] glm-5.2: PD disaggregation on MI355X with the SGLang router | `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` |
| 2026-12-14 | [#57916](https://github.com/sgl-project/sglang/pull/57916) | merged | [Doc] cookbook: Add CUDA IPC transport to GLM-5.3-Flash with its measured TTFT and KV cost | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` |
| 2026-12-16 | [#56222](https://github.com/sgl-project/sglang/pull/56222) | merged | [Perf] [NPU] moe/glm5: Fuse clamped SwiGLU with npu_clipped_swiglu in MoE and fix NPU ViT compile crash | `python/sglang/srt/models/glm5_next.py` |
| 2026-12-16 | [#57271](https://github.com/sgl-project/sglang/pull/57271) | merged | [Test] [NPU] glm5.3: update the GLM-5.3 and GLM-5.3-Flash NPU test cases | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` |
| 2026-12-16 | [#58680](https://github.com/sgl-project/sglang/pull/58680) | merged | [Test] [NPU] glm5.3: align the 32P 128k perf case with ascend_ops and mooncake | `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py` |
| 2026-12-18 | [#58969](https://github.com/sgl-project/sglang/pull/58969) | merged | [CI] [AMD] agentx: Declare the DRAM pool of the GLM-5.2 TP4 HiCache points | `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` |
| 2026-12-23 | [#57060](https://github.com/sgl-project/sglang/pull/57060) | merged | [Feat] [NPU] GLM-5.3-Flash: Add model support and route DSA attention path on Ascend | `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/npu/mem_cache/test_npu_glm53_flash_layer_split.py` |
| 2026-12-23 | [#60751](https://github.com/sgl-project/sglang/pull/60751) | merged | [CI] [NPU] test: Enable HiSparse for GLM-5.3 PCP accuracy case | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` |
| 2026-12-23 | [#60829](https://github.com/sgl-project/sglang/pull/60829) | merged | [Test] [NPU] glm5.3-flash: drop TORCH_TRANSFER_TO_NPU | `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` |
| 2026-12-23 | [#60943](https://github.com/sgl-project/sglang/pull/60943) | merged | [Doc] cookbook: Add GLM-5.4 recipes for NVIDIA, AMD, TPU7x, and T-HEAD Zhenwu PPU | `docs/src/snippets/configs/zai-org/glm-5.4.jsx`, `docs/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx` |
| 2026-12-24 | [#60044](https://github.com/sgl-project/sglang/pull/60044) | merged | [Feat] [Intel] GLM-5.3-Flash: [4/N] Add mHC CPU kernels | `python/sglang/srt/models/glm5_next.py` |
| 2026-12-24 | [#60525](https://github.com/sgl-project/sglang/pull/60525) | merged | [Feat] multimodal: Add GLM-5.3 image strategy to token-space processor | `python/sglang/srt/multimodal/token_space_mm_process/models/glm5_next.py` |
| 2026-12-24 | [#61125](https://github.com/sgl-project/sglang/pull/61125) | merged | [Doc] [PPU] cookbook: Mark 16x Zhenwu 810E GLM-5.4 recipes Verified and align EAGLE 3/1/4 | `docs/src/snippets/configs/zai-org/glm-5.4.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx` |
| 2026-12-24 | [#55864](https://github.com/sgl-project/sglang/pull/55864) | merged | [Doc] [AMD] glm-5.3-flash: Document the MI355X AgentX recipe | `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `python/sglang/cli/_commands/zai-org--GLM-5.3-Flash.json` |
| 2026-12-25 | [#52765](https://github.com/sgl-project/sglang/pull/52765) | merged | [Perf] [AMD] GLM-5.3-Flash: Lighter NextN draft step on gfx950 | `python/sglang/srt/models/glm5_next_nextn.py` |

## 逐 PR diff 审计卡

### PR #18521 - Support GlmMoeDsaForCausalLM

- 链接: https://github.com/sgl-project/sglang/pull/18521
- 状态/时间: merged / 2026-02-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+22/-7，可读 patch 98 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support GlmMoeDsaForCausalLM」；模型线: GLM-5/5.1；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/server_args.py`；技术摘要: 覆盖「Support GlmMoeDsaForCausalLM」；主要实现面是 `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/server_args.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/configs/model_config.py` modified +6/-5 (11 lines); hunks: -61,6 +61,7 @@ def is_deepseek_nsa(config: PretrainedConfig) -> bool:; -271,10 +272,10 @@ def from_server_args(; symbols: is_deepseek_nsa, from_server_args, _config_draft_model, _derive_model_shapes，涉及 `is_deepseek_nsa, from_server_args, _config_draft_model`；`python/sglang/srt/models/glm4_moe.py` modified +6/-1 (7 lines); hunks: -79,6 +79,7; -1279,4 +1280,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional...; symbols: set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM，涉及 `set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM`；`python/sglang/srt/server_args.py` modified +10/-1 (11 lines); hunks: -1194,9 +1194,15 @@ def _handle_model_specific_adjustments(self):; -2323,6 +2329,7 @@ def _handle_speculative_decoding(self):; symbols: _handle_model_specific_adjustments, _handle_speculative_decoding, _handle_deterministic_inference, auto_choose_speculative_params，涉及 `_handle_model_specific_adjustments, _handle_speculative_decoding, _handle_deterministic_inference`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/model_config.py` modified +6/-5 (11 lines); hunks: -61,6 +61,7 @@ def is_deepseek_nsa(config: PretrainedConfig) -> bool:; -271,10 +272,10 @@ def from_server_args(; symbols: is_deepseek_nsa, from_server_args, _config_draft_model, _derive_model_shapes
  - `python/sglang/srt/models/glm4_moe.py` modified +6/-1 (7 lines); hunks: -79,6 +79,7; -1279,4 +1280,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional...; symbols: set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM
  - `python/sglang/srt/server_args.py` modified +10/-1 (11 lines); hunks: -1194,9 +1194,15 @@ def _handle_model_specific_adjustments(self):; -2323,6 +2329,7 @@ def _handle_speculative_decoding(self):; symbols: _handle_model_specific_adjustments, _handle_speculative_decoding, _handle_deterministic_inference, auto_choose_speculative_params
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/model_config.py
@@ -61,6 +61,7 @@ def is_deepseek_nsa(config: PretrainedConfig) -> bool:
+            "GlmMoeDsaForCausalLM",
@@ -271,10 +272,10 @@ def from_server_args(
-        if (
-            is_draft_model
-            and self.hf_config.architectures[0] == "DeepseekV3ForCausalLM"
-        ):
diff -- python/sglang/srt/models/glm4_moe.py
@@ -79,6 +79,7 @@
+from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM
@@ -1279,4 +1280,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
-EntryClass = [Glm4MoeForCausalLM]
+class GlmMoeDsaForCausalLM(DeepseekV2ForCausalLM):
+    pass
+EntryClass = [Glm4MoeForCausalLM, GlmMoeDsaForCausalLM]
diff -- python/sglang/srt/server_args.py
@@ -1194,9 +1194,15 @@ def _handle_model_specific_adjustments(self):
```

- 已读文件:
  - runtime: `python/sglang/srt/configs/model_config.py` modified +6/-5; `python/sglang/srt/models/glm4_moe.py` modified +6/-1; `python/sglang/srt/server_args.py` modified +10/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/server_args.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18804 - Fix GLM-5 fused shared expert

- 链接: https://github.com/sgl-project/sglang/pull/18804
- 状态/时间: merged / 2026-02-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-1，可读 patch 10 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix GLM-5 fused shared expert」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/glm4_moe.py`；技术摘要: 覆盖「Fix GLM-5 fused shared expert」；主要实现面是 `python/sglang/srt/models/glm4_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/glm4_moe.py` modified +2/-1 (3 lines); hunks: -1281,7 +1281,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional...; symbols: set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM, determine_num_fused_shared_experts，涉及 `set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM, determine_num_fused_shared_experts`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm4_moe.py` modified +2/-1 (3 lines); hunks: -1281,7 +1281,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional...; symbols: set_eagle3_layers_to_capture, GlmMoeDsaForCausalLM, determine_num_fused_shared_experts
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm4_moe.py
@@ -1281,7 +1281,8 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
-    pass
+    def determine_num_fused_shared_experts(self):
+        super().determine_num_fused_shared_experts("GlmMoeDsaForCausalLM")
```

- 已读文件:
  - runtime: `python/sglang/srt/models/glm4_moe.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm4_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18911 - [AMD] [GLM-5 Day 0] Add GLM-5 nightly test

- 链接: https://github.com/sgl-project/sglang/pull/18911
- 状态/时间: merged / 2026-02-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`；关联提交 `23adb50751d5`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+635/-1，可读 patch 725 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [GLM-5 Day 0] Add GLM-5 nightly test」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`；技术摘要: 覆盖「[AMD] [GLM-5 Day 0] Add GLM-5 nightly test」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples，涉及 `ModelConfig, get_display_name, get_one_example`；`test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples，涉及 `ModelConfig, get_display_name, get_one_example`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` added +249/-0 (249 lines); hunks: -0,0 +1,249; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples
  - `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py
@@ -0,0 +1,249 @@
+"""MI35x GLM-5 GSM8K Completion Evaluation Test (8-GPU)
+Tests GLM-5 with NSA attention backend using few-shot completion
+benchmark on MI35x.
+Registry: nightly-amd-8-gpu-mi35x-glm5 suite
+"""
+import ast
diff -- test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py
@@ -0,0 +1,244 @@
+"""AMD GLM-5 GSM8K Completion Evaluation Test (8-GPU)
+Tests GLM-5 with NSA attention backend using few-shot completion
+benchmark on MI325/MI300X.
+Registry: nightly-amd-accuracy-8-gpu-glm5 suite
+"""
+import ast
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` added +249/-0; `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` added +244/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`, `test/registered/amd/accuracy/mi30x/test_gsm8k_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20062 - [V32/GLM5] Control the threshold of applying dense attention with an environ

- 链接: https://github.com/sgl-project/sglang/pull/20062
- 状态/时间: merged / 2026-03-09
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+32/-59，可读 patch 200 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[V32/GLM5] Control the threshold of applying dense attention with an environ」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/attention/nsa_backend.py`, `python/sglang/srt/server_args.py`, `test/registered/quant/test_deepseek_v32_fp4_4gpu.py`；技术摘要: 覆盖「[V32/GLM5] Control the threshold of applying dense attention with an environ」；主要实现面是 `python/sglang/srt/layers/attention/nsa_backend.py`, `python/sglang/srt/server_args.py`, `test/registered/quant/test_deepseek_v32_fp4_4gpu.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/nsa_backend.py` modified +3/-46 (49 lines); hunks: -16,10 +16,6; -71,15 +67,10; symbols: NSAFlashMLAMetadata, __init__, init_forward_metadata_replay_cuda_graph_from_precomputed, set_nsa_prefill_impl，涉及 `NSAFlashMLAMetadata, __init__, init_forward_metadata_replay_cuda_graph_from_precomputed`；`python/sglang/srt/server_args.py` modified +26/-3 (29 lines); hunks: -1353,12 +1353,35 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments，涉及 `_handle_model_specific_adjustments`；`test/registered/quant/test_deepseek_v32_fp4_4gpu.py` modified +0/-4 (4 lines); hunks: -34,8 +34,6 @@ def setUpClass(cls):; -103,8 +101,6 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`；`test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` modified +0/-4 (4 lines); hunks: -39,8 +39,6 @@ def setUpClass(cls):; -131,8 +129,6 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/nsa_backend.py` modified +3/-46 (49 lines); hunks: -16,10 +16,6; -71,15 +67,10; symbols: NSAFlashMLAMetadata, __init__, init_forward_metadata_replay_cuda_graph_from_precomputed, set_nsa_prefill_impl
  - `python/sglang/srt/server_args.py` modified +26/-3 (29 lines); hunks: -1353,12 +1353,35 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
  - `test/registered/quant/test_deepseek_v32_fp4_4gpu.py` modified +0/-4 (4 lines); hunks: -34,8 +34,6 @@ def setUpClass(cls):; -103,8 +101,6 @@ def setUpClass(cls):; symbols: setUpClass
  - `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` modified +0/-4 (4 lines); hunks: -39,8 +39,6 @@ def setUpClass(cls):; -131,8 +129,6 @@ def setUpClass(cls):; symbols: setUpClass
  - `python/sglang/srt/environ.py` modified +1/-2 (3 lines); hunks: -377,8 +377,7 @@ class Envs:; symbols: Envs
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/nsa_backend.py
@@ -16,10 +16,6 @@
-from sglang.srt.layers.attention.nsa.nsa_mtp_verification import (
-    verify_multi_backend_fused_metadata_copy,
-    verify_single_backend_fused_metadata_copy,
-)
@@ -71,15 +67,10 @@
-# Control whether to use fused metadata copy kernel (default: enabled)
diff -- python/sglang/srt/server_args.py
@@ -1353,12 +1353,35 @@ def _handle_model_specific_adjustments(self):
-            if is_deepseek_nsa(hf_config):  # DeepSeek 3.2, GlmMoeDsaForCausalLM
+            if is_deepseek_nsa(hf_config):  # DeepSeek 3.2/GLM 5
-                    envs.SGLANG_NSA_FORCE_MLA.set(True)
+                    envs.SGLANG_NSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.set(0)
-                        "Force NSA prefill to use MLA (i.e. disable MHA_ONE_SHOT) for GlmMoeDsaForCausalLM on Blackwell."
+                        "Force NSA prefill to use sparse MLA (i.e. disable MHA_ONE_SHOT) for GlmMoeDsaForCausalLM on Blackwell."
diff -- test/registered/quant/test_deepseek_v32_fp4_4gpu.py
@@ -34,8 +34,6 @@ def setUpClass(cls):
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/nsa_backend.py` modified +3/-46; `python/sglang/srt/server_args.py` modified +26/-3; `python/sglang/srt/environ.py` modified +1/-2
  - tests: `test/registered/quant/test_deepseek_v32_fp4_4gpu.py` modified +0/-4; `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` modified +0/-4
  - docs: `docs/references/environment_variables.md` modified +2/-0
- 验证与风险: diff 自带测试面 `test/registered/quant/test_deepseek_v32_fp4_4gpu.py`, `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22179 - [Doc] Fix and improve DeepSeek V3.2/GLM-5 documentation

- 链接: https://github.com/sgl-project/sglang/pull/22179
- 状态/时间: merged / 2026-04-06
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+11/-12，可读 patch 91 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Doc] Fix and improve DeepSeek V3.2/GLM-5 documentation」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `docs/basic_usage/deepseek_v32.md`；技术摘要: 覆盖「[Doc] Fix and improve DeepSeek V3.2/GLM-5 documentation」；主要实现面是 `docs/basic_usage/deepseek_v32.md`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/basic_usage/deepseek_v32.md` modified +11/-12 (23 lines); hunks: -3,7 +3,7; -56,13 +56,13 @@ python -m sglang.launch_server --model deepseek-ai/DeepSeek-...。
- 代码 diff 细节:
  - `docs/basic_usage/deepseek_v32.md` modified +11/-12 (23 lines); hunks: -3,7 +3,7; -56,13 +56,13 @@ python -m sglang.launch_server --model deepseek-ai/DeepSeek-...
- 关键代码摘录:

```diff
diff -- docs/basic_usage/deepseek_v32.md
@@ -3,7 +3,7 @@
-Note: This document is originally written for the usage of [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) model. The usage of [DeepSeek-V3.2](https://hu
+Note: This document is originally written for the usage of [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) model. The usage of [DeepSeek-V3.2](https://hu
@@ -56,13 +56,13 @@ python -m sglang.launch_server --model deepseek-ai/DeepSeek-V3.2-Exp --tp 8
-To server GLM-5, just replace the `--model` argument with `zai-org/GLM-5-FP8`.
+To serve GLM-5, just replace the `--model` argument with `zai-org/GLM-5-FP8`.
-- **MHA prefill threshold relax** To apply MHA attention to requests longer than 2048 tokens, please set flag `SGLANG_NSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD` to a value larger th
```

- 已读文件:
  - docs: `docs/basic_usage/deepseek_v32.md` modified +11/-12
- 验证与风险: 该 PR 主要落在文档/示例 `docs/basic_usage/deepseek_v32.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #21710 - [AMD] Add GLM-5-FP8 nightly performance benchmarks for MI30x and MI35x

- 链接: https://github.com/sgl-project/sglang/pull/21710
- 状态/时间: merged / 2026-04-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py`, `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py`；关联提交 `db60a620dbf1`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+345/-5，可读 patch 448 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add GLM-5-FP8 nightly performance benchmarks for MI30x and MI35x」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`；技术摘要: 覆盖「[AMD] Add GLM-5-FP8 nightly performance benchmarks for MI30x and MI35x」；主要实现面是 `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py`, `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: generate_simple_markdown_report, TestGLM5PerfMI35x, setUpClass, test_glm5_perf，涉及 `generate_simple_markdown_report, TestGLM5PerfMI35x, setUpClass`；`test/registered/amd/perf/mi30x/test_glm5_perf_amd.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: generate_simple_markdown_report, TestNightlyGLM5Performance, setUpClass, test_bench_glm5，涉及 `generate_simple_markdown_report, TestNightlyGLM5Performance, setUpClass`；`test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` modified +6/-2 (8 lines); hunks: -59,13 +59,17 @@ def get_display_name(self) -> str:; -77,7 +81,7 @@ def get_display_name(self) -> str:; symbols: get_display_name，涉及 `get_display_name`；`test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` modified +6/-2 (8 lines); hunks: -64,13 +64,17 @@ def get_display_name(self) -> str:; -82,7 +86,7 @@ def get_display_name(self) -> str:; symbols: get_display_name，涉及 `get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: generate_simple_markdown_report, TestGLM5PerfMI35x, setUpClass, test_glm5_perf
  - `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py` added +140/-0 (140 lines); hunks: -0,0 +1,140; symbols: generate_simple_markdown_report, TestNightlyGLM5Performance, setUpClass, test_bench_glm5
  - `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` modified +6/-2 (8 lines); hunks: -59,13 +59,17 @@ def get_display_name(self) -> str:; -77,7 +81,7 @@ def get_display_name(self) -> str:; symbols: get_display_name
  - `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` modified +6/-2 (8 lines); hunks: -64,13 +64,17 @@ def get_display_name(self) -> str:; -82,7 +86,7 @@ def get_display_name(self) -> str:; symbols: get_display_name
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py
@@ -0,0 +1,143 @@
+"""MI35x Nightly performance benchmark for GLM-5.
+Tests GLM-5 with NSA attention backend using bench_one_batch on 8 GPUs.
+Registry: nightly-perf-8-gpu-mi35x-glm5 suite
+"""
+import os
+os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
diff -- test/registered/amd/perf/mi30x/test_glm5_perf_amd.py
@@ -0,0 +1,140 @@
+"""Nightly performance benchmark for GLM-5 on MI30x.
+Tests GLM-5 with NSA attention backend using bench_one_batch on 8 GPUs.
+Model paths can be configured via environment variables:
+- GLM5_MODEL_PATH: Path to GLM-5 model (default: zai-org/GLM-5-FP8)
+Example usage:
+    python -m pytest test_glm5_perf_amd.py -v
diff -- test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py
@@ -59,13 +59,17 @@ def get_display_name(self) -> str:
```

- 已读文件:
  - tests: `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py` added +143/-0; `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py` added +140/-0; `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py` modified +6/-2; `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py` modified +6/-2
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_glm5_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm5_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm5_perf_amd.py`, `test/registered/amd/perf/mi35x/test_glm5_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22285 - Add CI tests for GLM-5

- 链接: https://github.com/sgl-project/sglang/pull/22285
- 状态/时间: merged / 2026-04-08
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+153/-30，可读 patch 301 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add CI tests for GLM-5」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_dsa_models_basic.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`；技术摘要: 覆盖「Add CI tests for GLM-5」；主要实现面是 `test/registered/8-gpu-models/test_dsa_models_basic.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_dsa_models_basic.py` renamed +121/-1 (122 lines); hunks: -14,9 +14,10; -138,5 +139,124 @@ def test_bs_1_speed(self):; symbols: TestDeepseekV32DP, test_bs_1_speed, TestGLM5DP, setUpClass，涉及 `TestDeepseekV32DP, test_bs_1_speed, TestGLM5DP`；`test/registered/8-gpu-models/test_dsa_models_mtp.py` renamed +32/-29 (61 lines); hunks: -20,6 +20,7; -47,12 +48,13 @@ def setUpClass(cls):; symbols: TestDeepseekV32DPMTP, setUpClass, tearDownClass, test_bs_1_speed，涉及 `TestDeepseekV32DPMTP, setUpClass, tearDownClass`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_dsa_models_basic.py` renamed +121/-1 (122 lines); hunks: -14,9 +14,10; -138,5 +139,124 @@ def test_bs_1_speed(self):; symbols: TestDeepseekV32DP, test_bs_1_speed, TestGLM5DP, setUpClass
  - `test/registered/8-gpu-models/test_dsa_models_mtp.py` renamed +32/-29 (61 lines); hunks: -20,6 +20,7; -47,12 +48,13 @@ def setUpClass(cls):; symbols: TestDeepseekV32DPMTP, setUpClass, tearDownClass, test_bs_1_speed
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_dsa_models_basic.py
@@ -14,9 +14,10 @@
-register_cuda_ci(est_time=360, suite="stage-c-test-8-gpu-h200")
+register_cuda_ci(est_time=720, suite="stage-c-test-8-gpu-h200")
+GLM5_MODEL_PATH = "zai-org/GLM-5-FP8"
@@ -138,5 +139,124 @@ def test_bs_1_speed(self):
+class TestGLM5DP(CustomTestCase):
+    @classmethod
diff -- test/registered/8-gpu-models/test_dsa_models_mtp.py
@@ -20,6 +20,7 @@
+GLM5_MODEL_PATH = "zai-org/GLM-5-FP8"
@@ -47,12 +48,13 @@ def setUpClass(cls):
-        cls.process = popen_launch_server(
-            cls.model,
-            cls.base_url,
-            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_dsa_models_basic.py` renamed +121/-1; `test/registered/8-gpu-models/test_dsa_models_mtp.py` renamed +32/-29
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_dsa_models_basic.py`, `test/registered/8-gpu-models/test_dsa_models_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22314 - [AMD] Fix GLM-5 fp8 KV quant path dispatch on MI300

- 链接: https://github.com/sgl-project/sglang/pull/22314
- 状态/时间: merged / 2026-04-08
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+27/-31，可读 patch 73 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Fix GLM-5 fp8 KV quant path dispatch on MI300」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `python/sglang/srt/mem_cache/memory_pool.py`；技术摘要: 覆盖「[AMD] Fix GLM-5 fp8 KV quant path dispatch on MI300」；主要实现面是 `python/sglang/srt/mem_cache/memory_pool.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/mem_cache/memory_pool.py` modified +27/-31 (58 lines); hunks: -45,7 +45,7; -1575,37 +1575,33 @@ def set_mla_kv_buffer(; symbols: set_mla_kv_buffer，涉及 `set_mla_kv_buffer`。
- 代码 diff 细节:
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +27/-31 (58 lines); hunks: -45,7 +45,7; -1575,37 +1575,33 @@ def set_mla_kv_buffer(; symbols: set_mla_kv_buffer
- 关键代码摘录:

```diff
diff -- python/sglang/srt/mem_cache/memory_pool.py
@@ -45,7 +45,7 @@
-from sglang.srt.layers.quantization.fp8_kernel import is_fp8_fnuz
+from sglang.srt.layers.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
@@ -1575,37 +1575,33 @@ def set_mla_kv_buffer(
-        if self.nsa_kv_cache_store_fp8:
-            if _is_hip:
-                # HIP FP8 path uses raw MLA KV layout (nope + rope) without per-block scales.
```

- 已读文件:
  - runtime: `python/sglang/srt/mem_cache/memory_pool.py` modified +27/-31
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/mem_cache/memory_pool.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22336 - [AMD] Add GLM-5.1-FP8 nightly accuracy and performance benchmarks for MI30x and MI35x

- 链接: https://github.com/sgl-project/sglang/pull/22336
- 状态/时间: merged / 2026-04-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm51_perf_amd.py`, `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py`；关联提交 `ef6bfc1197ab`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+918/-25，可读 patch 1064 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add GLM-5.1-FP8 nightly accuracy and performance benchmarks for MI30x and MI35x」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py`；技术摘要: 覆盖「[AMD] Add GLM-5.1-FP8 nightly accuracy and performance benchmarks for MI30x and MI35x」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py` added +242/-0 (242 lines); hunks: -0,0 +1,242; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples，涉及 `ModelConfig, get_display_name, get_one_example`；`test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` added +238/-0 (238 lines); hunks: -0,0 +1,238; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples，涉及 `ModelConfig, get_display_name, get_one_example`；`test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestGLM51PerfMI35x, setUpClass, test_glm51_perf，涉及 `generate_simple_markdown_report, TestGLM51PerfMI35x, setUpClass`；`test/registered/amd/perf/mi30x/test_glm51_perf_amd.py` added +138/-0 (138 lines); hunks: -0,0 +1,138; symbols: generate_simple_markdown_report, TestNightlyGLM51Performance, setUpClass, test_bench_glm51，涉及 `generate_simple_markdown_report, TestNightlyGLM51Performance, setUpClass`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py` added +242/-0 (242 lines); hunks: -0,0 +1,242; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples
  - `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` added +238/-0 (238 lines); hunks: -0,0 +1,238; symbols: ModelConfig, get_display_name, get_one_example, get_few_shot_examples
  - `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: generate_simple_markdown_report, TestGLM51PerfMI35x, setUpClass, test_glm51_perf
  - `test/registered/amd/perf/mi30x/test_glm51_perf_amd.py` added +138/-0 (138 lines); hunks: -0,0 +1,138; symbols: generate_simple_markdown_report, TestNightlyGLM51Performance, setUpClass, test_bench_glm51
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py
@@ -0,0 +1,242 @@
+"""MI35x GLM-5.1 GSM8K Completion Evaluation Test (8-GPU)
+Tests GLM-5.1-FP8 with NSA attention backend using few-shot
+completion benchmark on MI35x.
+Registry: nightly-amd-8-gpu-mi35x-glm51 suite
+"""
+import ast
diff -- test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py
@@ -0,0 +1,238 @@
+"""AMD GLM-5.1 GSM8K Completion Evaluation Test (8-GPU)
+Tests GLM-5.1-FP8 with NSA attention backend using few-shot
+completion benchmark on MI325/MI300X.
+Registry: nightly-amd-accuracy-8-gpu-glm51 suite
+"""
+import ast
diff -- test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py
@@ -0,0 +1,146 @@
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py` added +242/-0; `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` added +238/-0; `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py` added +146/-0; `test/registered/amd/perf/mi30x/test_glm51_perf_amd.py` added +138/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_glm51_perf_amd.py`, `test/registered/amd/perf/mi35x/test_glm51_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22399 - [CI] Add GLM-5.1 nightly tests and update Qwen3.5 model

- 链接: https://github.com/sgl-project/sglang/pull/22399
- 状态/时间: merged / 2026-04-09
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+82/-6，可读 patch 131 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Add GLM-5.1 nightly tests and update Qwen3.5 model」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/8-gpu-models/test_glm_51_fp8.py`, `test/registered/8-gpu-models/test_qwen35.py`, `test/registered/gb300/test_glm5_fp8.py`；技术摘要: 覆盖「[CI] Add GLM-5.1 nightly tests and update Qwen3.5 model」；主要实现面是 `test/registered/8-gpu-models/test_glm_51_fp8.py`, `test/registered/8-gpu-models/test_qwen35.py`, `test/registered/gb300/test_glm5_fp8.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_glm_51_fp8.py` added +69/-0 (69 lines); hunks: -0,0 +1,69; symbols: TestGlm51Fp8, test_glm51_fp8，涉及 `TestGlm51Fp8, test_glm51_fp8`；`test/registered/8-gpu-models/test_qwen35.py` modified +10/-3 (13 lines); hunks: -9,7 +9,7; -30,6 +30,7 @@ def test_qwen35(self):; symbols: TestQwen35, test_qwen35，涉及 `TestQwen35, test_qwen35`；`test/registered/gb300/test_glm5_fp8.py` modified +3/-3 (6 lines); hunks: -8,7 +8,7; -27,7 +27,7; symbols: TestGlm5Fp8, test_glm5_fp8，涉及 `TestGlm5Fp8, test_glm5_fp8`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_glm_51_fp8.py` added +69/-0 (69 lines); hunks: -0,0 +1,69; symbols: TestGlm51Fp8, test_glm51_fp8
  - `test/registered/8-gpu-models/test_qwen35.py` modified +10/-3 (13 lines); hunks: -9,7 +9,7; -30,6 +30,7 @@ def test_qwen35(self):; symbols: TestQwen35, test_qwen35
  - `test/registered/gb300/test_glm5_fp8.py` modified +3/-3 (6 lines); hunks: -8,7 +8,7; -27,7 +27,7; symbols: TestGlm5Fp8, test_glm5_fp8
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_glm_51_fp8.py
@@ -0,0 +1,69 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.performance_test_runner import PerformanceTestParams
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/8-gpu-models/test_qwen35.py
@@ -9,7 +9,7 @@
-QWEN35_MODEL_PATH = "Qwen/Qwen3.5-397B-A17B"
+QWEN35_MODEL_PATH = "Qwen/Qwen3.5-397B-A17B-FP8"
@@ -30,6 +30,7 @@ def test_qwen35(self):
+        dp_args = ["--dp=8", "--enable-dp-attention"]
@@ -48,8 +49,14 @@ def test_qwen35(self):
-                extra_args=base_args + mtp_args,
diff -- test/registered/gb300/test_glm5_fp8.py
@@ -8,7 +8,7 @@
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_glm_51_fp8.py` added +69/-0; `test/registered/8-gpu-models/test_qwen35.py` modified +10/-3; `test/registered/gb300/test_glm5_fp8.py` modified +3/-3
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_glm_51_fp8.py`, `test/registered/8-gpu-models/test_qwen35.py`, `test/registered/gb300/test_glm5_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22712 - [NPU] update GLM5 running guide

- 链接: https://github.com/sgl-project/sglang/pull/22712
- 状态/时间: merged / 2026-04-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-2，可读 patch 19 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] update GLM5 running guide」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs/platforms/ascend/ascend_npu_glm5_examples.md`；技术摘要: 覆盖「[NPU] update GLM5 running guide」；主要实现面是 `docs/platforms/ascend/ascend_npu_glm5_examples.md`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +8/-2 (10 lines); hunks: -53,10 +53,16 @@ docker run -itd --shm-size=16g --privileged=true --name ${NA...。
- 代码 diff 细节:
  - `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +8/-2 (10 lines); hunks: -53,10 +53,16 @@ docker run -itd --shm-size=16g --privileged=true --name ${NA...
- 关键代码摘录:

```diff
diff -- docs/platforms/ascend/ascend_npu_glm5_examples.md
@@ -53,10 +53,16 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAME} \
-Note: Using this image, you need to update transformers to main branch
+### Best Practices
+Note: Using this image for **best practices**, you need to update transformers to version 5.3.0
-pip install git+https://github.com/huggingface/transformers.git
+# Install transformers version 5.3.0 from PyPI
+pip install transformers==5.3.0
```

- 已读文件:
  - docs: `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +8/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/platforms/ascend/ascend_npu_glm5_examples.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #22543 - GLM-5/5.1 MXFP4 Checkpoint Inference Compatibility Fix

- 链接: https://github.com/sgl-project/sglang/pull/22543
- 状态/时间: merged / 2026-04-14
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+8/-0，可读 patch 29 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「GLM-5/5.1 MXFP4 Checkpoint Inference Compatibility Fix」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/server_args.py`；技术摘要: 覆盖「GLM-5/5.1 MXFP4 Checkpoint Inference Compatibility Fix」；主要实现面是 `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/server_args.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +3/-0 (3 lines); hunks: -560,6 +560,9 @@ def post_load_weights(; symbols: post_load_weights，涉及 `post_load_weights`；`python/sglang/srt/model_loader/loader.py` modified +3/-0 (3 lines); hunks: -198,6 +198,9 @@ def _get_quantization_config(; symbols: _get_quantization_config，涉及 `_get_quantization_config`；`python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -1016,6 +1016,8 @@ def _handle_missing_default_values(self):; symbols: _handle_missing_default_values，涉及 `_handle_missing_default_values`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +3/-0 (3 lines); hunks: -560,6 +560,9 @@ def post_load_weights(; symbols: post_load_weights
  - `python/sglang/srt/model_loader/loader.py` modified +3/-0 (3 lines); hunks: -198,6 +198,9 @@ def _get_quantization_config(; symbols: _get_quantization_config
  - `python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -1016,6 +1016,8 @@ def _handle_missing_default_values(self):; symbols: _handle_missing_default_values
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py
@@ -560,6 +560,9 @@ def post_load_weights(
+                and self.config.architectures
+                and self.config.architectures[0]
+                == "DeepseekV3ForCausalLM"  # Avoid processing other models like GlmMoeDsaForCausalLM
diff -- python/sglang/srt/model_loader/loader.py
@@ -198,6 +198,9 @@ def _get_quantization_config(
+    if model_config.quantization == "quark":
+        packed_modules_mapping.update({"gate_up_proj": ["gate_proj", "up_proj"]})
diff -- python/sglang/srt/server_args.py
@@ -1016,6 +1016,8 @@ def _handle_missing_default_values(self):
+        # strip device index from user if any (e.g. "cuda:0" -> "cuda")
+        self.device = self.device.split(":")[0]
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +3/-0; `python/sglang/srt/model_loader/loader.py` modified +3/-0; `python/sglang/srt/server_args.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, `python/sglang/srt/server_args.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21773 - [AMD][CI] Add GLM-5-MXFP4 accuracy and perf nightly tests for MI35x

- 链接: https://github.com/sgl-project/sglang/pull/21773
- 状态/时间: merged / 2026-04-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py`；关联提交 `39c6bf730c41`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+528/-130，可读 patch 821 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD][CI] Add GLM-5-MXFP4 accuracy and perf nightly tests for MI35x」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py`；技术摘要: 覆盖「[AMD][CI] Add GLM-5-MXFP4 accuracy and perf nightly tests for MI35x」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: get_model_path, ModelConfig, __post_init__, get_display_name，涉及 `get_model_path, ModelConfig, __post_init__`；`test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py` added +187/-0 (187 lines); hunks: -0,0 +1,187; symbols: generate_simple_markdown_report, get_model_path, TestGLM5MXFP4PerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestGLM5MXFP4PerfMI35x`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: get_model_path, ModelConfig, __post_init__, get_display_name
  - `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py` added +187/-0 (187 lines); hunks: -0,0 +1,187; symbols: generate_simple_markdown_report, get_model_path, TestGLM5MXFP4PerfMI35x, setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py
@@ -0,0 +1,281 @@
+"""MI35x GLM-5-MXFP4 GSM8K Completion Evaluation Test (8-GPU)
+Tests the AMD Quark MXFP4-quantized GLM-5 model using few-shot
+completion benchmark on MI35x.
+Model: amd/GLM-5-MXFP4 (MOE-only MXFP4 quantization of zai-org/GLM-5)
+Reference: https://huggingface.co/amd/GLM-5-MXFP4
+Registry: nightly-amd-8-gpu-mi35x-glm5-mxfp4 suite
diff -- test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py
@@ -0,0 +1,187 @@
+"""MI35x Nightly performance benchmark for GLM-5-MXFP4 model.
+Benchmarks the AMD Quark MXFP4-quantized GLM-5 model on MI35x with 8 GPUs.
+Model: amd/GLM-5-MXFP4 (MOE-only MXFP4 quantization of zai-org/GLM-5)
+Reference: https://huggingface.co/amd/GLM-5-MXFP4
+Registry: nightly-perf-8-gpu-mi35x-glm5-mxfp4 suite
+"""
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py` added +281/-0; `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py` added +187/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm5_mxfp4_perf_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22595 - fix: normalize tool message content for GLM5.1 chat template

- 链接: https://github.com/sgl-project/sglang/pull/22595
- 状态/时间: merged / 2026-04-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+67/-1，可读 patch 95 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix: normalize tool message content for GLM5.1 chat template」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `python/sglang/srt/entrypoints/openai/serving_chat.py`, `test/registered/openai_server/basic/test_serving_chat.py`；技术摘要: 覆盖「fix: normalize tool message content for GLM5.1 chat template」；主要实现面是 `python/sglang/srt/entrypoints/openai/serving_chat.py`, `test/registered/openai_server/basic/test_serving_chat.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +26/-0 (26 lines); hunks: -60,6 +60,28; -457,6 +479,10 @@ def _apply_jinja_template(; symbols: normalize_tool_content, _extract_max_dynamic_patch, _apply_jinja_template，涉及 `normalize_tool_content, _extract_max_dynamic_patch, _apply_jinja_template`；`test/registered/openai_server/basic/test_serving_chat.py` modified +41/-1 (42 lines); hunks: -19,7 +19,10; -894,5 +897,42 @@ def test_required_without_parser_invalid_json_returns_none(...; symbols: test_required_without_parser_invalid_json_returns_none, TestNormalizeToolContent, test_openai_text_parts_flattened, test_multiple_text_parts_joined，涉及 `test_required_without_parser_invalid_json_returns_none, TestNormalizeToolContent, test_openai_text_parts_flattened`。
- 代码 diff 细节:
  - `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +26/-0 (26 lines); hunks: -60,6 +60,28; -457,6 +479,10 @@ def _apply_jinja_template(; symbols: normalize_tool_content, _extract_max_dynamic_patch, _apply_jinja_template
  - `test/registered/openai_server/basic/test_serving_chat.py` modified +41/-1 (42 lines); hunks: -19,7 +19,10; -894,5 +897,42 @@ def test_required_without_parser_invalid_json_returns_none(...; symbols: test_required_without_parser_invalid_json_returns_none, TestNormalizeToolContent, test_openai_text_parts_flattened, test_multiple_text_parts_joined
- 关键代码摘录:

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_chat.py
@@ -60,6 +60,28 @@
+def normalize_tool_content(role: str, content):
+    """Normalize tool message content from OpenAI array format to plain string.
+    OpenAI clients may send tool content as a list of content parts
+    (e.g. [{"type":"text","text":"..."}]) but most chat templates expect
+    a plain string for tool messages. Only flatten when ALL items are
+    pure OpenAI text parts; preserve lists containing non-text-type items
diff -- test/registered/openai_server/basic/test_serving_chat.py
@@ -19,7 +19,10 @@
-from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
+from sglang.srt.entrypoints.openai.serving_chat import (
+    OpenAIServingChat,
+    normalize_tool_content,
+)
@@ -894,5 +897,42 @@ def test_required_without_parser_invalid_json_returns_none(self):
```

- 已读文件:
  - runtime: `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +26/-0
  - tests: `test/registered/openai_server/basic/test_serving_chat.py` modified +41/-1
- 验证与风险: diff 自带测试面 `test/registered/openai_server/basic/test_serving_chat.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22850 - [AMD] Reduce NSA indexer kernels (weights_proj, k-cache store kernel fusion)

- 链接: https://github.com/sgl-project/sglang/pull/22850
- 状态/时间: merged / 2026-04-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+24/-5，可读 patch 72 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Reduce NSA indexer kernels (weights_proj, k-cache store kernel fusion)」；模型线: GLM-5/5.1；类别: 模型实现调整；主要 diff: `python/sglang/srt/layers/attention/nsa/nsa_indexer.py`；技术摘要: 覆盖「[AMD] Reduce NSA indexer kernels (weights_proj, k-cache store kernel fusion)」；主要实现面是 `python/sglang/srt/layers/attention/nsa/nsa_indexer.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +24/-5 (29 lines); hunks: -14,7 +14,7; -32,14 +32,16; symbols: __init__, _weights_proj_bf16_in_fp32_out, _store_index_k_cache，涉及 `__init__, _weights_proj_bf16_in_fp32_out, _store_index_k_cache`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +24/-5 (29 lines); hunks: -14,7 +14,7; -32,14 +32,16; symbols: __init__, _weights_proj_bf16_in_fp32_out, _store_index_k_cache
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/nsa/nsa_indexer.py
@@ -14,7 +14,7 @@
-from sglang.srt.layers.quantization.fp8_kernel import is_fp8_fnuz
+from sglang.srt.layers.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
@@ -32,14 +32,16 @@
-_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
+if _use_aiter:
+    from aiter.ops.cache import indexer_k_quant_and_cache
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +24/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/nsa/nsa_indexer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23219 - [AMD] Enable MTP for GLM-5-mxfp4 model

- 链接: https://github.com/sgl-project/sglang/pull/23219
- 状态/时间: merged / 2026-04-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+41/-15，可读 patch 87 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Enable MTP for GLM-5-mxfp4 model」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/deepseek_nextn.py`；技术摘要: 覆盖「[AMD] Enable MTP for GLM-5-mxfp4 model」；主要实现面是 `python/sglang/srt/models/deepseek_nextn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_nextn.py` modified +41/-15 (56 lines); hunks: -42,6 +42,7; -99,7 +100,18 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_nextn.py` modified +41/-15 (56 lines); hunks: -42,6 +42,7; -99,7 +100,18 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_nextn.py
@@ -42,6 +42,7 @@
+from sglang.srt.layers.linear import ReplicatedLinear
@@ -99,7 +100,18 @@ def __init__(
-        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
+        if quant_config is not None and quant_config.get_name() == "quark":
+            self.eh_proj = ReplicatedLinear(
+                2 * config.hidden_size,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_nextn.py` modified +41/-15
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23060 - [fix] Fix dynamic chunking profiling crash on GLM-5 models

- 链接: https://github.com/sgl-project/sglang/pull/23060
- 状态/时间: merged / 2026-04-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 17 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[fix] Fix dynamic chunking profiling crash on GLM-5 models」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `python/sglang/srt/managers/scheduler_pp_mixin.py`；技术摘要: 覆盖「[fix] Fix dynamic chunking profiling crash on GLM-5 models」；主要实现面是 `python/sglang/srt/managers/scheduler_pp_mixin.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +3/-0 (3 lines); hunks: -20,6 +20,7; -631,6 +632,8 @@ def profile_and_init_predictor(self: Scheduler):; symbols: profile_and_init_predictor，涉及 `profile_and_init_predictor`。
- 代码 diff 细节:
  - `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +3/-0 (3 lines); hunks: -20,6 +20,7; -631,6 +632,8 @@ def profile_and_init_predictor(self: Scheduler):; symbols: profile_and_init_predictor
- 关键代码摘录:

```diff
diff -- python/sglang/srt/managers/scheduler_pp_mixin.py
@@ -20,6 +20,7 @@
+    set_is_extend_in_batch,
@@ -631,6 +632,8 @@ def profile_and_init_predictor(self: Scheduler):
+                set_is_extend_in_batch(batch.forward_mode.is_extend())
```

- 已读文件:
  - runtime: `python/sglang/srt/managers/scheduler_pp_mixin.py` modified +3/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/managers/scheduler_pp_mixin.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23540 - docs: split MI300X and MI325X options in GLM-5.1 generator

- 链接: https://github.com/sgl-project/sglang/pull/23540
- 状态/时间: merged / 2026-04-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+15/-13，可读 patch 79 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: split MI300X and MI325X options in GLM-5.1 generator」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx`；技术摘要: 覆盖「docs: split MI300X and MI325X options in GLM-5.1 generator」；主要实现面是 `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs.json` modified +8/-8 (16 lines); hunks: -960,16 +960,16；`docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +6/-4 (10 lines); hunks: -14,7 +14,8 @@ export const GLM51Deployment = () => {; -23,7 +24,7 @@ export const GLM51Deployment = () => {；`docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -28,7 +28,7 @@ metatags:。
- 代码 diff 细节:
  - `docs_new/docs.json` modified +8/-8 (16 lines); hunks: -960,16 +960,16
  - `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +6/-4 (10 lines); hunks: -14,7 +14,8 @@ export const GLM51Deployment = () => {; -23,7 +24,7 @@ export const GLM51Deployment = () => {
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -28,7 +28,7 @@ metatags:
- 关键代码摘录:

```diff
diff -- docs_new/docs.json
@@ -960,16 +960,16 @@
-                      "cookbook/autoregressive/GLM/GLM-4.5",
-                      "cookbook/autoregressive/GLM/GLM-4.6",
-                      "cookbook/autoregressive/GLM/GLM-4.7",
-                      "cookbook/autoregressive/GLM/GLM-4.7-Flash",
-                      "cookbook/autoregressive/GLM/GLM-5",
-                      "cookbook/autoregressive/GLM/GLM-Glyph",
diff -- docs_new/src/snippets/autoregressive/glm-51-deployment.jsx
@@ -14,7 +14,8 @@ export const GLM51Deployment = () => {
-        { id: 'mi300x', label: 'MI300X/MI325X', default: false },
+        { id: 'mi300x', label: 'MI300X',        default: false },
+        { id: 'mi325x', label: 'MI325X',        default: false },
@@ -23,7 +24,7 @@ export const GLM51Deployment = () => {
-        const isAMD = hw === 'mi300x' || hw === 'mi355x';
+        const isAMD = ['mi300x', 'mi325x', 'mi355x'].includes(hw);
diff -- docs_new/cookbook/autoregressive/intro.mdx
@@ -28,7 +28,7 @@ metatags:
```

- 已读文件:
  - docs: `docs_new/docs.json` modified +8/-8; `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +6/-4; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/intro.mdx`, `docs_new/docs.json`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #23708 - [NPU][Doc] Update GLM-5 docs, enabling deepep by default

- 链接: https://github.com/sgl-project/sglang/pull/23708
- 状态/时间: merged / 2026-05-08
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 20 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU][Doc] Update GLM-5 docs, enabling deepep by default」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs/platforms/ascend/ascend_npu_glm5_examples.md`；技术摘要: 覆盖「[NPU][Doc] Update GLM-5 docs, enabling deepep by default」；主要实现面是 `docs/platforms/ascend/ascend_npu_glm5_examples.md`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +3/-3 (6 lines); hunks: -161,8 +161,6 @@ P_IP=('your ip1' 'your ip2'); -182,7 +180,9 @@ do。
- 代码 diff 细节:
  - `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +3/-3 (6 lines); hunks: -161,8 +161,6 @@ P_IP=('your ip1' 'your ip2'); -182,7 +180,9 @@ do
- 关键代码摘录:

```diff
diff -- docs/platforms/ascend/ascend_npu_glm5_examples.md
@@ -161,8 +161,6 @@ P_IP=('your ip1' 'your ip2')
-export SGLANG_ENABLE_SPEC_V2=1
-export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
@@ -182,7 +180,9 @@ do
-        --cuda-graph-max-bs 16 \
+        --cuda-graph-max-bs 32 \
+        --moe-a2a-backend deepep \
```

- 已读文件:
  - docs: `docs/platforms/ascend/ascend_npu_glm5_examples.md` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/platforms/ascend/ascend_npu_glm5_examples.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #25453 - [CI] Lower mem-fraction-static for GLM-5.1 FP8 8-GPU test to 0.85

- 链接: https://github.com/sgl-project/sglang/pull/25453
- 状态/时间: merged / 2026-05-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Lower mem-fraction-static for GLM-5.1 FP8 8-GPU test to 0.85」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/8-gpu-models/test_glm_51_fp8.py`；技术摘要: 覆盖「[CI] Lower mem-fraction-static for GLM-5.1 FP8 8-GPU test to 0.85」；主要实现面是 `test/registered/8-gpu-models/test_glm_51_fp8.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_glm_51_fp8.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_glm_51_fp8.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_glm_51_fp8.py
@@ -15,7 +15,7 @@
-    "--mem-fraction-static=0.9",
+    "--mem-fraction-static=0.85",
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_glm_51_fp8.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_glm_51_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25735 - [NPU] [DOCS] Improved the usability of Ascend NPU documents

- 链接: https://github.com/sgl-project/sglang/pull/25735
- 状态/时间: merged / 2026-05-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+468/-49，可读 patch 743 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] [DOCS] Improved the usability of Ascend NPU documents」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`；技术摘要: 覆盖「[NPU] [DOCS] Improved the usability of Ascend NPU documents」；主要实现面是 `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22 (244 lines); hunks: -53,19 +53,29 @@ You can install SGLang using any of the methods below. Pleas...; -142,14 +152,42 @@ pip install -e python[all_npu]；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0 (60 lines); hunks: -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__pa...；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11 (59 lines); hunks: -7,15 +7,18 @@ metatags:; -42,9 +45,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7 (55 lines); hunks: -11,22 +11,29 @@ The GLM (General Language Model) series is an open-source bi...; -53,9 +60,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...。
- 代码 diff 细节:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22 (244 lines); hunks: -53,19 +53,29 @@ You can install SGLang using any of the methods below. Pleas...; -142,14 +152,42 @@ pip install -e python[all_npu]
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0 (60 lines); hunks: -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__pa...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11 (59 lines); hunks: -7,15 +7,18 @@ metatags:; -42,9 +45,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7 (55 lines); hunks: -11,22 +11,29 @@ The GLM (General Language Model) series is an open-source bi...; -53,9 +60,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_quick_start.mdx` modified +42/-5 (47 lines); hunks: -13,14 +13,23 @@ metatags:; -39,6 +48,34 @@ docker run -it --rm --privileged --network=host --ipc=host --...
- 关键代码摘录:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx
@@ -53,19 +53,29 @@ You can install SGLang using any of the methods below. Please go through `System
+<Warning>
+Ensure sufficient disk space before pulling images. Each Docker image requires at least **30 GB** of free space.
+</Warning>
-<Note>
-CANN images and SGLang images are hosted at different registry addresses. Make sure to pull them from the correct location.
-</Note>
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx
@@ -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__path__)"
+## 6. `[Errno 101] Network is unreachable` when downloading HuggingFace datasets
+### Error message
+'''text highlight=1-2
+'[Errno 101] Network is unreachable' thrown while requesting HEAD https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cle
+Retrying in 1s [Retry 1/5].
+Traceback (most recent call last):
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx
@@ -7,15 +7,18 @@ metatags:
```

- 已读文件:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_quick_start.mdx` modified +42/-5; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_accuracy_evaluation.mdx` modified +31/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_accuracy_evaluation.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #25814 - Update GLM-5 H200 FP8

- 链接: https://github.com/sgl-project/sglang/pull/25814
- 状态/时间: merged / 2026-05-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+6/-0，可读 patch 20 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Update GLM-5 H200 FP8」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx`；技术摘要: 覆盖「Update GLM-5 H200 FP8」；主要实现面是 `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +5/-0 (5 lines); hunks: -206,6 +206,11 @@ export const GLM5Deployment = () => {；`docs_new/cookbook/autoregressive/GLM/GLM-5.mdx` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ sglang serve \。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +5/-0 (5 lines); hunks: -206,6 +206,11 @@ export const GLM5Deployment = () => {
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/glm-5-deployment.jsx
@@ -206,6 +206,11 @@ export const GLM5Deployment = () => {
+    // H200 FP8: flashinfer allreduce fusion.
+    if (hardware === 'h200' && effectiveQuant === 'fp8') {
+      cmd += ' \\\n  --enable-flashinfer-allreduce-fusion';
+    }
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.mdx
@@ -109,6 +109,7 @@ sglang serve \
+  --enable-flashinfer-allreduce-fusion \
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +5/-0; `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #25821 - [Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename

- 链接: https://github.com/sgl-project/sglang/pull/25821
- 状态/时间: merged / 2026-05-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 162 个文件，+11303/-10745，可读 patch 15980 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py`；技术摘要: 覆盖「[Refactor] Rename NSA → DSA: user-facing aliases, file/class/import rename」；主要实现面是 `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py`, `python/sglang/srt/layers/attention/nsa_backend.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587 (2595 lines)；`python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0 (2589 lines)；`python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518 (2539 lines)；`python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0 (2528 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587 (2595 lines)
  - `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0 (2589 lines)
  - `python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518 (2539 lines)
  - `python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0 (2528 lines)
  - `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +8/-1744 (1752 lines); hunks: -1,1746 +1,10; symbols: BaseIndexerMetadata, get_seqlens_int32, get_page_table_64, get_page_table_1
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/nsa/nsa_indexer.py
@@ -1,1746 +1,10 @@
-from __future__ import annotations
+# [Deprecated] Re-export shim for backward compatibility. Use dsa.dsa_indexer instead.
+import warnings
-import contextlib
-import logging
-from abc import ABC, abstractmethod
diff -- python/sglang/srt/layers/attention/dsa/dsa_indexer.py
@@ -0,0 +1,1746 @@
+from __future__ import annotations
+import contextlib
+import logging
+from abc import ABC, abstractmethod
+from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
+import torch
diff -- python/sglang/srt/layers/attention/nsa/index_buf_accessor.py
@@ -1,814 +1,10 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/nsa/tilelang_kernel.py` modified +8/-2587; `python/sglang/srt/layers/attention/dsa/tilelang_kernel.py` added +2589/-0; `python/sglang/srt/layers/attention/nsa_backend.py` modified +21/-2518; `python/sglang/srt/layers/attention/dsa_backend.py` added +2528/-0; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` modified +8/-1744; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` added +1746/-0
- 验证与风险: diff 自带测试面 `python/sglang/jit_kernel/tests/test_fused_metadata_copy.py`, `python/sglang/jit_kernel/tests/test_fused_store_index_cache.py`, `python/sglang/jit_kernel/tests/test_set_mla_kv_buffer.py`, `python/sglang/test/nightly_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25266 - [AMD][CI] Clean up AMD nightly + pr-test workflows

- 链接: https://github.com/sgl-project/sglang/pull/25266
- 状态/时间: merged / 2026-05-21
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 12 个文件，+1034/-927，可读 patch 3120 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD][CI] Clean up AMD nightly + pr-test workflows」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `.github/workflows/nightly-test-amd-rocm720.yml`, `.github/workflows/nightly-test-amd.yml`, `.github/workflows/pr-test-amd-rocm720.yml`；技术摘要: 覆盖「[AMD][CI] Clean up AMD nightly + pr-test workflows」；主要实现面是 `.github/workflows/nightly-test-amd-rocm720.yml`, `.github/workflows/nightly-test-amd.yml`, `.github/workflows/pr-test-amd-rocm720.yml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `.github/workflows/nightly-test-amd-rocm720.yml` modified +524/-490 (1014 lines); hunks: -27,43 +27,59 @@ on:; -108,6 +124,11 @@ concurrency:；`.github/workflows/nightly-test-amd.yml` modified +454/-409 (863 lines); hunks: -27,41 +27,56 @@ on:; -106,6 +121,11 @@ concurrency:；`.github/workflows/pr-test-amd-rocm720.yml` modified +38/-15 (53 lines); hunks: -46,7 +46,7 @@ on:; -68,6 +68,11 @@ on:；`.github/workflows/pr-test-amd.yml` modified +10/-5 (15 lines); hunks: -38,7 +38,7 @@ on:; -67,6 +67,11 @@ on:。
- 代码 diff 细节:
  - `.github/workflows/nightly-test-amd-rocm720.yml` modified +524/-490 (1014 lines); hunks: -27,43 +27,59 @@ on:; -108,6 +124,11 @@ concurrency:
  - `.github/workflows/nightly-test-amd.yml` modified +454/-409 (863 lines); hunks: -27,41 +27,56 @@ on:; -106,6 +121,11 @@ concurrency:
  - `.github/workflows/pr-test-amd-rocm720.yml` modified +38/-15 (53 lines); hunks: -46,7 +46,7 @@ on:; -68,6 +68,11 @@ on:
  - `.github/workflows/pr-test-amd.yml` modified +10/-5 (15 lines); hunks: -38,7 +38,7 @@ on:; -67,6 +67,11 @@ on:
  - `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` modified +1/-1 (2 lines); hunks: -161,7 +161,7 @@ class TestGLM51EvalAMD(unittest.TestCase):; symbols: TestGLM51EvalAMD, setUpClass, test_glm51_accuracy
- 关键代码摘录:

```diff
diff -- .github/workflows/nightly-test-amd-rocm720.yml
@@ -27,43 +27,59 @@ on:
+          # 1-GPU Unit Tests (MI30x + MI35x)
+          - nightly-test-1-gpu-mi35x-rocm720
+          # 2-GPU and 4-GPU Tests (MI30x)
+          # 8-GPU GPT-OSS (MI30x mixes Grok1-FP8; MI35x mixes Qwen3-Coder-Next)
+          - nightly-accuracy-8-gpu-mi35x-rocm720
+          # 8-GPU Grok1-INT4 (MI30x + MI35x)
diff -- .github/workflows/nightly-test-amd.yml
@@ -27,41 +27,56 @@ on:
+          # 1-GPU Unit Tests (MI30x + MI35x)
+          - nightly-test-1-gpu-mi35x
+          # 2-GPU and 4-GPU Tests (MI30x)
+          # 8-GPU GPT-OSS (MI30x mixes Grok1-FP8; MI35x mixes Qwen3-Coder-Next)
+          - nightly-accuracy-8-gpu-mi35x
+          # 8-GPU Grok1-INT4 (MI30x + MI35x)
diff -- .github/workflows/pr-test-amd-rocm720.yml
@@ -46,7 +46,7 @@ on:
```

- 已读文件:
  - ci: `.github/workflows/nightly-test-amd-rocm720.yml` modified +524/-490; `.github/workflows/nightly-test-amd.yml` modified +454/-409; `.github/workflows/pr-test-amd-rocm720.yml` modified +38/-15; `.github/workflows/pr-test-amd.yml` modified +10/-5
  - tests: `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py` modified +1/-1; `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py` modified +1/-1; `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py` modified +1/-1; `test/registered/amd/disaggregation/test_disaggregation_basic.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_glm51_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_glm51_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_glm5_mxfp4_eval_mi35x.py`, `test/registered/amd/disaggregation/test_disaggregation_basic.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #26396 - [AMD] [CI] Add GLM-5.1 MXFP4 TP2 accuracy gate

- 链接: https://github.com/sgl-project/sglang/pull/26396
- 状态/时间: merged / 2026-05-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py`；关联提交 `d44584e8d8b2`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+144/-0，可读 patch 145 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [CI] Add GLM-5.1 MXFP4 TP2 accuracy gate」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py`；技术摘要: 覆盖「[AMD] [CI] Add GLM-5.1 MXFP4 TP2 accuracy gate」；主要实现面是 `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _raise_nofile_limit, _get_model_path, TestGLM51MXFP4TP2GSM8KMI35x, setUpClass，涉及 `_raise_nofile_limit, _get_model_path, TestGLM51MXFP4TP2GSM8KMI35x`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py` added +144/-0 (144 lines); hunks: -0,0 +1,144; symbols: _raise_nofile_limit, _get_model_path, TestGLM51MXFP4TP2GSM8KMI35x, setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py
@@ -0,0 +1,144 @@
+"""MI355X GLM-5.1-MXFP4 TP=2 GSM8K accuracy gate.
+This is a PR Test (AMD) regression test for the GLM-5.1-MXFP4 TP=2
+accuracy drop seen on MI355X/gfx950 when aiter selected a bad BF16 GEMM path.
+Registry: stage-c-test-large-8-gpu-amd-mi35x suite
+"""
+import os
```

- 已读文件:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py` added +144/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_glm51_mxfp4_tp2_gsm8k_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #25813 - docs(cookbook): port popular model usage guides into cookbook pages

- 链接: https://github.com/sgl-project/sglang/pull/25813
- 状态/时间: merged / 2026-06-02
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 47 个文件，+1262/-2154，可读 patch 4187 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): port popular model usage guides into cookbook pages」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`；技术摘要: 覆盖「docs(cookbook): port popular model usage guides into cookbook pages」；主要实现面是 `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0；`docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0；`docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...；`docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64，涉及 `image_to_base64`。
- 代码 diff 细节:
  - `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0
  - `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0
  - `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...
  - `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64
  - `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181 (181 lines); hunks: -1,181 +0,0
- 关键代码摘录:

```diff
diff -- docs_new/docs/basic_usage/deepseek_v32.mdx
@@ -1,601 +0,0 @@
-title: "DeepSeek V3.2/GLM-5 Usage"
-metatags:
-    description: "Deploy DeepSeek V3.2/GLM-5 with SGLang: DeepSeek Sparse Attention (DSA), long-context optimization, MTP speculative decoding, function calling. Supports H200, B2
-DeepSeek-V3.2 model family equips DeepSeek-V3.1-Terminus with DeepSeek Sparse Attention (DSA) through continued training. With DSA, a fine-grained sparse attention mechanism power
-Note: This document is originally written for the usage of [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) model. The usage of [DeepSeek-V3.2](https://hu
-## Installation
diff -- docs_new/docs/basic_usage/deepseek_v3.mdx
@@ -1,375 +0,0 @@
-title: "DeepSeek V3/V3.1/R1 Usage"
-metatags:
-    description: "Deploy DeepSeek V3/R1 with SGLang: MLA optimization, FP8 quantization, multi-node TP, DP attention, MTP speculative decoding. Supports H200, B200, MI300X, A100."
-SGLang provides many optimizations specifically designed for the DeepSeek models, making it the inference engine recommended by the official [DeepSeek team](https://github.com/dee
-This document outlines current optimizations for DeepSeek.
-For an overview of the implemented features see the completed [Roadmap](https://github.com/sgl-project/sglang/issues/2591).
diff -- docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx
@@ -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose the most suitable in
```

- 已读文件:
  - docs: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601; `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375; `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3; `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26; `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181; `docs_new/docs/basic_usage/glmv.mdx` removed +0/-139
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-R1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #27001 - [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests

- 链接: https://github.com/sgl-project/sglang/pull/27001
- 状态/时间: merged / 2026-06-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+11/-471，可读 patch 936 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`；技术摘要: 覆盖「[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests」；主要实现面是 `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x`；`test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x`；`test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass，涉及 `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x`；`test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models，涉及 `get_model_path, ModelConfig, get_display_name`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -39,21 +34,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py
@@ -2,19 +2,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py
@@ -3,19 +3,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py
@@ -3,19 +3,10 @@
```

- 已读文件:
  - tests: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py` modified +1/-35
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_deepseek_r1_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #27708 - [Docs] Add GLM-5.1 NVFP4 to cookbook

- 链接: https://github.com/sgl-project/sglang/pull/27708
- 状态/时间: merged / 2026-06-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+92/-38，可读 patch 275 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add GLM-5.1 NVFP4 to cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；技术摘要: 覆盖「[Docs] Add GLM-5.1 NVFP4 to cookbook」；主要实现面是 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +69/-21 (90 lines); hunks: -1,7 +1,7; -11,6 +11,7 @@ tag: NEW；`docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +23/-17 (40 lines); hunks: -1,19 +1,19; -25,10 +25,13 @@ export const GLM51Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +69/-21 (90 lines); hunks: -1,7 +1,7; -11,6 +11,7 @@ tag: NEW
  - `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +23/-17 (40 lines); hunks: -1,19 +1,19; -25,10 +25,13 @@ export const GLM51Deployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx
@@ -1,7 +1,7 @@
-    description: "Deploy GLM-5.1 with SGLang on NVIDIA H100/H200/B200/GB300 and AMD MI300X/MI325X/MI355X."
+    description: "Deploy GLM-5.1 with SGLang on NVIDIA H100/H200/B300/GB300 and AMD MI300X/MI325X/MI355X."
@@ -11,6 +11,7 @@ tag: NEW
+- **NVFP4 (4-bit quantized)**: [nvidia/GLM-5.1-NVFP4](https://huggingface.co/nvidia/GLM-5.1-NVFP4)
@@ -24,7 +25,7 @@ This section provides deployment configurations optimized for different hardware
-**Interactive Command Generator**: Use the configuration selector below to automatically generate the appropriate deployment command for your hardware platform, quantization metho
diff -- docs_new/src/snippets/autoregressive/glm-51-deployment.jsx
@@ -1,19 +1,19 @@
-  // Supported quantization per hardware:
-  //   H100 / H200 / B200 → BF16 + FP8
-  //   GB300 → FP8 only
+  // Recommended quantization per hardware:
+  //   H100 / H200 → FP8
+  //   B300 / GB300 → NVFP4
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +69/-21; `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +23/-17
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #27964 - [Spec] Retire Spec V1

- 链接: https://github.com/sgl-project/sglang/pull/27964
- 状态/时间: merged / 2026-06-11
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 46 个文件，+111/-252，可读 patch 1422 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Spec] Retire Spec V1」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`；技术摘要: 覆盖「[Spec] Retire Spec V1」；主要实现面是 `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/ep/test_deepep_large.py` modified +43/-44 (87 lines); hunks: -3,7 +3,6; -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):; symbols: TestDeepseekMTP, setUpClass, tearDownClass，涉及 `TestDeepseekMTP, setUpClass, tearDownClass`；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64 (64 lines); hunks: -1108,7 +1108,6 @@ do; -1227,7 +1226,6 @@ do；`python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26 (36 lines); hunks: -1,9 +1,8; -63,6 +62,15 @@ def handle_speculative_decoding(server_args: "ServerArgs") ->...; symbols: handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp, _handle_eagle_family，涉及 `handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp`；`docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21 (25 lines); hunks: -33,7 +33,6 @@ SGLang provides several speculative decoding options, includin...; -101,13 +100,6 @@ SGLang provides several speculative decoding options, inclu...。
- 代码 diff 细节:
  - `test/registered/ep/test_deepep_large.py` modified +43/-44 (87 lines); hunks: -3,7 +3,6; -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):; symbols: TestDeepseekMTP, setUpClass, tearDownClass
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64 (64 lines); hunks: -1108,7 +1108,6 @@ do; -1227,7 +1226,6 @@ do
  - `python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26 (36 lines); hunks: -1,9 +1,8; -63,6 +62,15 @@ def handle_speculative_decoding(server_args: "ServerArgs") ->...; symbols: handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp, _handle_eagle_family
  - `docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21 (25 lines); hunks: -33,7 +33,6 @@ SGLang provides several speculative decoding options, includin...; -101,13 +100,6 @@ SGLang provides several speculative decoding options, inclu...
  - `test/registered/spec/eagle/test_eagle_constrained_decoding.py` modified +11/-10 (21 lines); hunks: -1,6 +1,5; -31,7 +30,8 @@ class TestEagleConstrainedDecoding(; symbols: TestEagleConstrainedDecoding, setUpClass, tearDownClass, TestEagleConstrainedDecodingV2
- 关键代码摘录:

```diff
diff -- test/registered/ep/test_deepep_large.py
@@ -3,7 +3,6 @@
-from sglang.srt.environ import envs
@@ -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):
-        with envs.SGLANG_ENABLE_SPEC_V2.override(False):
-            cls.process = popen_launch_server(
-                cls.model,
-                cls.base_url,
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx
@@ -1108,7 +1108,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1227,7 +1226,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1351,7 +1349,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1476,7 +1473,6 @@ do
diff -- python/sglang/srt/arg_groups/speculative_hook.py
@@ -1,9 +1,8 @@
```

- 已读文件:
  - tests: `test/registered/ep/test_deepep_large.py` modified +43/-44; `test/registered/spec/eagle/test_eagle_constrained_decoding.py` modified +11/-10; `python/sglang/test/server_fixtures/standalone_fixture.py` modified +7/-8; `python/sglang/test/server_fixtures/spec_eagle_fixture.py` modified +6/-6
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64; `docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_optimization.mdx` modified +3/-8
  - runtime: `python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26
- 验证与风险: diff 自带测试面 `python/sglang/test/server_fixtures/spec_eagle_fixture.py`, `python/sglang/test/server_fixtures/standalone_fixture.py`, `test/manual/dsv4/test_dsv4_flash_mtp_tp8.py`, `test/manual/dsv4/test_dsv4_pro_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28437 - docs(cookbook): add GLM-5.2 deployment cookbook

- 链接: https://github.com/sgl-project/sglang/pull/28437
- 状态/时间: merged / 2026-06-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 6 个文件，+970/-2，可读 patch 996 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): add GLM-5.2 deployment cookbook」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs(cookbook): add GLM-5.2 deployment cookbook」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` added +657/-0 (657 lines); hunks: -0,0 +1,657；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` added +116/-0 (116 lines); hunks: -0,0 +1,116；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` added +195/-0 (195 lines); hunks: -0,0 +1,195；`docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -28,7 +28,7 @@ metatags:。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` added +657/-0 (657 lines); hunks: -0,0 +1,657
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` added +116/-0 (116 lines); hunks: -0,0 +1,116
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` added +195/-0 (195 lines); hunks: -0,0 +1,195
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -28,7 +28,7 @@ metatags:
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -0,0 +1,657 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+export const config = {
+  modelName: "GLM-5.2",
+  supportedHardware: [
+    "h200", "b200", "gb300", "b300",
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -0,0 +1,116 @@
+// GLM-5.2 per-cell benchmark numbers, keyed by the same `match` tuple as glm-5.2.jsx cells.
+// See _deployment.jsx for the speed/accuracy schema.
+// Numbers pending: each entry is a bare `match` stub (renders "pending") until measured
+// end-to-end on the corresponding hardware, then filled with sglang_version + speed/accuracy.
+export const benchmarks = [
+  // ---- H200 + FP8 ----  (measured on the v0.5.13.post1 release image, flush-cache on every run)
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -0,0 +1,195 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` added +657/-0; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` added +116/-0; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` added +195/-0; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1; `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +0/-1; `docs_new/docs.json` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/cookbook/autoregressive/intro.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28448 - docs(cookbook): tune GLM-5.2 MTP to 5-1-6 and simplify launch flags

- 链接: https://github.com/sgl-project/sglang/pull/28448
- 状态/时间: merged / 2026-06-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+36/-54，可读 patch 354 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): tune GLM-5.2 MTP to 5-1-6 and simplify launch flags」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs(cookbook): tune GLM-5.2 MTP to 5-1-6 and simplify launch flags」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +20/-45 (65 lines); hunks: -36,7 +36,6 @@ export const config = {; -141,10 +140,10 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +11/-6 (17 lines); hunks: -5,13 +5,16; -36,13 +39,14 @@ export const benchmarks = [；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +2/-2 (4 lines); hunks: -92,8 +92,8 @@ import { Playground } from "/src/snippets/_playground.jsx";；`docs_new/src/snippets/_deployment.jsx` modified +3/-1 (4 lines); hunks: -512,7 +512,9 @@ export const Deployment = ({ config, benchmarks }) => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +20/-45 (65 lines); hunks: -36,7 +36,6 @@ export const config = {; -141,10 +140,10 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +11/-6 (17 lines); hunks: -5,13 +5,16; -36,13 +39,14 @@ export const benchmarks = [
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +2/-2 (4 lines); hunks: -92,8 +92,8 @@ import { Playground } from "/src/snippets/_playground.jsx";
  - `docs_new/src/snippets/_deployment.jsx` modified +3/-1 (4 lines); hunks: -512,7 +512,9 @@ export const Deployment = ({ config, benchmarks }) => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -36,7 +36,6 @@ export const config = {
-    HF_TOKEN:  { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
@@ -141,10 +140,10 @@ sgl-eval run aime25 \\
-        { id: "mtp-314", label: "EAGLE / MTP 3-1-4",
-          flags: ["--speculative-algorithm EAGLE", "--speculative-num-steps 3",
-                  "--speculative-eagle-topk 1", "--speculative-num-draft-tokens 4"] },
-        { id: "mtp-112", label: "EAGLE / MTP 1-1-2",
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -5,13 +5,16 @@
+    // EAGLE MTP 5-1-6 (was 3-1-4): accept ~5.96/6 → +31%/+15% throughput, -25%/-11% TPOT vs 3-1-4.
+    // KV stays bf16 (Hopper auto-default). fp8 KV measured worse on H200 (slower flashmla_kv prefill
+    // + lower decode throughput): conc=1 31 gpu / TTFT 838, conc=16 96 gpu / TTFT 6650.
-        ttft_ms: 740, tpot_ms: 4.06, tokens_per_sec_per_gpu: 26 },
+        ttft_ms: 662, tpot_ms: 3.03, tokens_per_sec_per_gpu: 34 },
-        ttft_ms: 5980, tpot_ms: 13.97, tokens_per_sec_per_gpu: 98 },
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -92,8 +92,8 @@ import { Playground } from "/src/snippets/_playground.jsx";
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +20/-45; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +11/-6; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +2/-2; `docs_new/src/snippets/_deployment.jsx` modified +3/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/_deployment.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28454 - docs(cookbook): fix GLM-5.2 thinking toggle kwarg + document reasoning effort

- 链接: https://github.com/sgl-project/sglang/pull/28454
- 状态/时间: merged / 2026-06-16
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+10/-2，可读 patch 26 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): fix GLM-5.2 thinking toggle kwarg + document reasoning effort」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs(cookbook): fix GLM-5.2 thinking toggle kwarg + document reasoning effort」；主要实现面是 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-2 (12 lines); hunks: -104,7 +104,15 @@ import { Playground } from "/src/snippets/_playground.jsx";; -115,7 +123,7 @@ client = OpenAI(base_url="http://localhost:30000/v1", api_ke...。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-2 (12 lines); hunks: -104,7 +104,15 @@ import { Playground } from "/src/snippets/_playground.jsx";; -115,7 +123,7 @@ client = OpenAI(base_url="http://localhost:30000/v1", api_ke...
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -104,7 +104,15 @@ import { Playground } from "/src/snippets/_playground.jsx";
-GLM-5.2 is a hybrid-reasoning model. Enable the `glm45` reasoning parser (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) to separate t
+GLM-5.2 is a hybrid-reasoning model. Enable the `glm45` reasoning parser (toggle **Reasoning Parser** in the **Parsers** card of the [Playground above](#playground)) to separate t
+**Reasoning effort.** Pass `chat_template_kwargs: {"reasoning_effort": ...}` to inject a `Reasoning Effort: <level>` system line (only while thinking is on). **The template wires
+| `reasoning_effort` | Injected system line | Effect |
+|---|---|---|
+| *(not passed / unset)* | `Reasoning Effort: Max` | **default — highest reasoning** |
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28433 - [Ascend]GLM 5.2 deployment

- 链接: https://github.com/sgl-project/sglang/pull/28433
- 状态/时间: merged / 2026-06-17
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+376/-0，可读 patch 377 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Ascend]GLM 5.2 deployment」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx`；技术摘要: 覆盖「[Ascend]GLM 5.2 deployment」；主要实现面是 `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx` added +376/-0 (376 lines); hunks: -0,0 +1,376。
- 代码 diff 细节:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx` added +376/-0 (376 lines); hunks: -0,0 +1,376
- 关键代码摘录:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx
@@ -0,0 +1,376 @@
+# GLM-5.2 examples
+## Introduction
+The GLM (General Language Model) series is an open-source bilingual large language model family jointly developed by the KEG Laboratory of Tsinghua University and Zhipu AI. This s
+## Environment Preparation
+### Model Weight
+- `GLM-5.2`(BF16 version): [Download model weight](https://huggingface.co/collections/zai-org/glm-52).
```

- 已读文件:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx` added +376/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5.2_examples.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28460 - docs(cookbook): verify GLM-5.2 single-node B300 (FP8 + BF16)

- 链接: https://github.com/sgl-project/sglang/pull/28460
- 状态/时间: merged / 2026-06-17
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+76/-23，可读 patch 170 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): verify GLM-5.2 single-node B300 (FP8 + BF16)」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs(cookbook): verify GLM-5.2 single-node B300 (FP8 + BF16)」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +61/-8 (69 lines); hunks: -100,14 +100,67 @@ export const benchmarks = [; symbols: kernels，涉及 `kernels`；`docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +12/-12 (24 lines); hunks: -354,13 +354,13 @@ sgl-eval run aime25 \\; -377,7 +377,7 @@ sgl-eval run aime25 \\; symbols: kernels，涉及 `kernels`；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +3/-3 (6 lines); hunks: -1,6 +1,6; -94,10 +94,10 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +61/-8 (69 lines); hunks: -100,14 +100,67 @@ export const benchmarks = [; symbols: kernels
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +12/-12 (24 lines); hunks: -354,13 +354,13 @@ sgl-eval run aime25 \\; -377,7 +377,7 @@ sgl-eval run aime25 \\; symbols: kernels
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +3/-3 (6 lines); hunks: -1,6 +1,6; -94,10 +94,10 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -100,14 +100,67 @@ export const benchmarks = [
-  // ---- B300 + FP8 ----  (inferred from B200; benchmarks pending → render "pending")
-  { match: { hw: "b300", variant: "default", quant: "fp8", strategy: "low-latency",     nodes: "single" } },
-  { match: { hw: "b300", variant: "default", quant: "fp8", strategy: "balanced",        nodes: "single" } },
-  { match: { hw: "b300", variant: "default", quant: "fp8", strategy: "high-throughput", nodes: "single" } },
-  // ---- B300 + BF16 ----  (unquantized zai-org/GLM-5.2; benchmarks pending → render "pending")
-  { match: { hw: "b300", variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" } },
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -354,13 +354,13 @@ sgl-eval run aime25 \\
-    // B300 + FP8 (Blackwell Ultra, 8-GPU single node) — TP8.
-    // Inferred from the verified B200 (sm100) FP8 recipe; B300 is the same Blackwell
-    // family (sm103). Benchmarks pending → verified:false.
+    // B300 + FP8 (Blackwell Ultra, 8-GPU single node) — TP8. Verified on 8xB300 (v0.5.13.post1).
+    // Recipe mirrors the verified B200 (sm100) FP8 path. B300 (sm103) currently trails B200 per-GPU
+    // because deep_gemm/DSA are tuned for sm100; expected to improve as sm103 gets first-class kernels.
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -1,6 +1,6 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +61/-8; `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +12/-12; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28607 - [misc] Drop redundant req_pool_indices_cpu guards; fold hisparse into GLM-5.1 e2e

- 链接: https://github.com/sgl-project/sglang/pull/28607
- 状态/时间: merged / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+124/-203，可读 patch 368 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[misc] Drop redundant req_pool_indices_cpu guards; fold hisparse into GLM-5.1 e2e」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py`, `test/registered/8-gpu-models/test_dsa_models_hisparse.py`, `test/registered/models_e2e/test_dsa_glm5_hisparse.py`；技术摘要: 覆盖「[misc] Drop redundant req_pool_indices_cpu guards; fold hisparse into GLM-5.1 e2e」；主要实现面是 `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py`, `test/registered/8-gpu-models/test_dsa_models_hisparse.py`, `test/registered/models_e2e/test_dsa_glm5_hisparse.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py` modified +68/-96 (164 lines); hunks: -9,112 +9,84; symbols: TestScheduleBatchReqPoolIndices, test_prepare_for_decode_restores_missing_req_pool_indices_cpu, _make_req, TestHisparseDecodeBatchReqPoolCpu，涉及 `TestScheduleBatchReqPoolIndices, test_prepare_for_decode_restores_missing_req_pool_indices_cpu, _make_req`；`test/registered/8-gpu-models/test_dsa_models_hisparse.py` removed +0/-84 (84 lines); hunks: -1,84 +0,0; symbols: TestGLM5DPHiSparse, setUpClass, tearDownClass, test_a_gsm8k，涉及 `TestGLM5DPHiSparse, setUpClass, tearDownClass`；`test/registered/models_e2e/test_dsa_glm5_hisparse.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: TestGLM5HiSparse，涉及 `TestGLM5HiSparse`；`python/sglang/srt/managers/schedule_batch.py` modified +2/-23 (25 lines); hunks: -2602,10 +2602,6 @@ def cumulate_penalty_output_tokens(self):; -2699,17 +2695,9 @@ def filter_batch(; symbols: cumulate_penalty_output_tokens, prepare_for_decode, filter_batch, merge_batch，涉及 `cumulate_penalty_output_tokens, prepare_for_decode, filter_batch`。
- 代码 diff 细节:
  - `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py` modified +68/-96 (164 lines); hunks: -9,112 +9,84; symbols: TestScheduleBatchReqPoolIndices, test_prepare_for_decode_restores_missing_req_pool_indices_cpu, _make_req, TestHisparseDecodeBatchReqPoolCpu
  - `test/registered/8-gpu-models/test_dsa_models_hisparse.py` removed +0/-84 (84 lines); hunks: -1,84 +0,0; symbols: TestGLM5DPHiSparse, setUpClass, tearDownClass, test_a_gsm8k
  - `test/registered/models_e2e/test_dsa_glm5_hisparse.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: TestGLM5HiSparse
  - `python/sglang/srt/managers/schedule_batch.py` modified +2/-23 (25 lines); hunks: -2602,10 +2602,6 @@ def cumulate_penalty_output_tokens(self):; -2699,17 +2695,9 @@ def filter_batch(; symbols: cumulate_penalty_output_tokens, prepare_for_decode, filter_batch, merge_batch
- 关键代码摘录:

```diff
diff -- test/registered/unit/managers/test_schedule_batch_req_pool_indices.py
@@ -9,112 +9,84 @@
-from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
+from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator  # noqa: E402
+from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
-class TestScheduleBatchReqPoolIndices(unittest.TestCase):
-    def test_prepare_for_decode_restores_missing_req_pool_indices_cpu(self):
-        req = types.SimpleNamespace(
diff -- test/registered/8-gpu-models/test_dsa_models_hisparse.py
@@ -1,84 +0,0 @@
-import unittest
-from types import SimpleNamespace
-from sglang.srt.utils import kill_process_tree
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.run_eval import run_eval
-from sglang.test.test_utils import (
diff -- test/registered/models_e2e/test_dsa_glm5_hisparse.py
@@ -0,0 +1,54 @@
```

- 已读文件:
  - tests: `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py` modified +68/-96; `test/registered/8-gpu-models/test_dsa_models_hisparse.py` removed +0/-84; `test/registered/models_e2e/test_dsa_glm5_hisparse.py` added +54/-0
  - runtime: `python/sglang/srt/managers/schedule_batch.py` modified +2/-23
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_dsa_models_hisparse.py`, `test/registered/models_e2e/test_dsa_glm5_hisparse.py`, `test/registered/unit/managers/test_schedule_batch_req_pool_indices.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28536 - ci: run GB300 nightly suite in the standard Nvidia nightly workflow

- 链接: https://github.com/sgl-project/sglang/pull/28536
- 状态/时间: merged / 2026-06-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 11 个文件，+72/-197，可读 patch 438 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「ci: run GB300 nightly suite in the standard Nvidia nightly workflow」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py`；技术摘要: 覆盖「ci: run GB300 nightly suite in the standard Nvidia nightly workflow」；主要实现面是 `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81 (81 lines); hunks: -1,81 +0,0; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4，涉及 `TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4`；`test/registered/gb300/test_deepseek_v32.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: TestDeepseekV32, test_deepseek_v32，涉及 `TestDeepseekV32, test_deepseek_v32`；`test/registered/gb300/test_qwen35_fp8.py` modified +14/-14 (28 lines); hunks: -17,43 +17,43; -62,7 +62,7 @@ def test_qwen35_fp8(self):; symbols: TestQwen35Fp8, test_qwen35_fp8，涉及 `TestQwen35Fp8, test_qwen35_fp8`；`.github/workflows/nightly-test-nvidia.yml` modified +27/-0 (27 lines); hunks: -24,6 +24,7 @@ on:; -512,6 +513,31 @@ jobs:。
- 代码 diff 细节:
  - `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81 (81 lines); hunks: -1,81 +0,0; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4
  - `test/registered/gb300/test_deepseek_v32.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: TestDeepseekV32, test_deepseek_v32
  - `test/registered/gb300/test_qwen35_fp8.py` modified +14/-14 (28 lines); hunks: -17,43 +17,43; -62,7 +62,7 @@ def test_qwen35_fp8(self):; symbols: TestQwen35Fp8, test_qwen35_fp8
  - `.github/workflows/nightly-test-nvidia.yml` modified +27/-0 (27 lines); hunks: -24,6 +24,7 @@ on:; -512,6 +513,31 @@ jobs:
  - `test/registered/gb300/test_glm5_nvfp4.py` modified +12/-12 (24 lines); hunks: -16,42 +16,42; symbols: TestGlm5Nvfp4, test_glm5_nvfp4
- 关键代码摘录:

```diff
diff -- test/registered/gb300/test_deepseek_v32_nvfp4.py
@@ -1,81 +0,0 @@
-import unittest
-from sglang.test.accuracy_test_runner import AccuracyTestParams
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.performance_test_runner import PerformanceTestParams
-from sglang.test.run_combined_tests import run_combined_tests
-from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_deepseek_v32.py
@@ -1,78 +0,0 @@
-import unittest
-from sglang.test.accuracy_test_runner import AccuracyTestParams
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.performance_test_runner import PerformanceTestParams
-from sglang.test.run_combined_tests import run_combined_tests
-from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_qwen35_fp8.py
@@ -17,43 +17,43 @@
```

- 已读文件:
  - tests: `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81; `test/registered/gb300/test_deepseek_v32.py` removed +0/-78; `test/registered/gb300/test_qwen35_fp8.py` modified +14/-14; `test/registered/gb300/test_glm5_nvfp4.py` modified +12/-12; `test/registered/gb300/test_qwen35_nvfp4.py` modified +5/-3; `test/registered/gb300/test_glm5_fp8.py` modified +4/-2
  - ci: `.github/workflows/nightly-test-nvidia.yml` modified +27/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/performance_test_runner.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_glm5_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28697 - [docs] Add B300 cookbook deployment options

- 链接: https://github.com/sgl-project/sglang/pull/28697
- 状态/时间: merged / 2026-06-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+503/-69，可读 patch 1291 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Add B300 cookbook deployment options」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`；技术摘要: 覆盖「[docs] Add B300 cookbook deployment options」；主要实现面是 `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167；`docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {；`docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {；`docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167
  - `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15 (38 lines); hunks: -8,19 +8,19 @@ export const Qwen35Deployment = () => {; -149,7 +149,7 @@ export const Qwen35Deployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx
@@ -0,0 +1,167 @@
+export const InternS1Deployment = () => {
+  const options = {
+    hardware: {
+      name: 'hardware',
+      title: 'Hardware Platform',
+      items: [
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx
@@ -9,6 +9,11 @@ const lookupData = {
+      {
+        "id": "b300",
+        "label": "B300",
+        "default": false
+      },
@@ -182,6 +187,66 @@ const lookupData = {
diff -- docs_new/src/snippets/autoregressive/glm-5-deployment.jsx
@@ -4,6 +4,7 @@ export const GLM5Deployment = () => {
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15; `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx` modified +16/-13
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx`, `docs_new/src/snippets/autoregressive/deepseek-math-v2-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #27893 - [NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU

- 链接: https://github.com/sgl-project/sglang/pull/27893
- 状态/时间: merged / 2026-06-22
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 34 个文件，+2984/-8438，可读 patch 4706 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`；技术摘要: 覆盖「[NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU」；主要实现面是 `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927 (6927 lines)；`docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0 (424 lines); hunks: -0,0 +1,424；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354 (354 lines); hunks: -1,354 +0,0；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311 (311 lines); hunks: -1,311 +0,0。
- 代码 diff 细节:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927 (6927 lines)
  - `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0 (424 lines); hunks: -0,0 +1,424
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354 (354 lines); hunks: -1,354 +0,0
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311 (311 lines); hunks: -1,311 +0,0
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx` removed +0/-300 (300 lines); hunks: -1,300 +0,0; symbols: gsm8k
- 关键代码摘录:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx
@@ -0,0 +1,424 @@
+---
+title: "Qwen3-235B-A22B"
+metatags:
+  description: "Deploy Qwen3-235B-A22B model with SGLang on Ascend NPUs, including single-node, multi-node, and PD disaggregation modes."
+---
+## Introduction
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx
@@ -1,354 +0,0 @@
-title: "Qwen3.5 examples"
-metatags:
-  description: "Documentation for Qwen3.5 examples"
-## Environment Preparation
-### Installation
-<Warning>
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx
@@ -1,311 +0,0 @@
```

- 已读文件:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927; `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx` removed +0/-300; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_examples.mdx` removed +0/-293
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/docs.json`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #27053 - [BCG][GLM5] perf: BCG support and prefill enhancements

- 链接: https://github.com/sgl-project/sglang/pull/27053
- 状态/时间: merged / 2026-06-24
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+694/-224，可读 patch 1292 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[BCG][GLM5] perf: BCG support and prefill enhancements」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/models/deepseek_v2.py`；技术摘要: 覆盖「[BCG][GLM5] perf: BCG support and prefill enhancements」；主要实现面是 `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/models/deepseek_v2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +287/-104 (391 lines); hunks: -1,18 +1,24; -28,6 +34,12; symbols: MlaBmmFusionPlan, init_mla_forward, _can_fuse_bmm_into_attention, _split_q_nope_pe，涉及 `MlaBmmFusionPlan, init_mla_forward, _can_fuse_bmm_into_attention`；`python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +216/-101 (317 lines); hunks: -12,16 +12,24; -39,6 +47,7; symbols: _is_in_piecewise_or_breakable_cuda_graph, _uses_dsa_attention_backend, k_cache_and_topk_result, _logits_head_gate_pcg_fake_impl，涉及 `_is_in_piecewise_or_breakable_cuda_graph, _uses_dsa_attention_backend, k_cache_and_topk_result`；`python/sglang/srt/models/deepseek_v2.py` modified +89/-16 (105 lines); hunks: -94,7 +94,7; -135,6 +135,13; symbols: DeepseekV2MLP, __init__, get_moe_weights, _can_dual_stream_graph，涉及 `DeepseekV2MLP, __init__, get_moe_weights`；`python/sglang/srt/layers/attention/dsa/utils.py` modified +20/-1 (21 lines); hunks: -9,9 +9,15; -80,6 +86,19 @@ def is_dsa_prefill_cp_round_robin_split():; symbols: is_dsa_prefill_cp_round_robin_split, is_graph_dsa_split_op_surface, can_dsa_prefill_cp_round_robin_split，涉及 `is_dsa_prefill_cp_round_robin_split, is_graph_dsa_split_op_surface, can_dsa_prefill_cp_round_robin_split`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +287/-104 (391 lines); hunks: -1,18 +1,24; -28,6 +34,12; symbols: MlaBmmFusionPlan, init_mla_forward, _can_fuse_bmm_into_attention, _split_q_nope_pe
  - `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +216/-101 (317 lines); hunks: -12,16 +12,24; -39,6 +47,7; symbols: _is_in_piecewise_or_breakable_cuda_graph, _uses_dsa_attention_backend, k_cache_and_topk_result, _logits_head_gate_pcg_fake_impl
  - `python/sglang/srt/models/deepseek_v2.py` modified +89/-16 (105 lines); hunks: -94,7 +94,7; -135,6 +135,13; symbols: DeepseekV2MLP, __init__, get_moe_weights, _can_dual_stream_graph
  - `python/sglang/srt/layers/attention/dsa/utils.py` modified +20/-1 (21 lines); hunks: -9,9 +9,15; -80,6 +86,19 @@ def is_dsa_prefill_cp_round_robin_split():; symbols: is_dsa_prefill_cp_round_robin_split, is_graph_dsa_split_op_surface, can_dsa_prefill_cp_round_robin_split
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +6/-2 (8 lines); hunks: -2432,14 +2432,18 @@ def set_dsa_prefill_impl(self, forward_batch: Optional[F...; symbols: set_dsa_prefill_impl
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py
@@ -1,18 +1,24 @@
+from dataclasses import dataclass
+from sglang.srt.compilation.compilation_config import register_split_op
-from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
+from sglang.srt.layers.attention.dsa.utils import (
+    dsa_use_prefill_cp,
+    is_graph_dsa_split_op_surface,
diff -- python/sglang/srt/layers/attention/dsa/dsa_indexer.py
@@ -12,16 +12,24 @@
+from sglang.srt.compilation.compilation_config import register_split_op
+    is_graph_dsa_split_op_surface,
+from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
+    eager_on_graph,
+)
+from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -94,7 +94,7 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +287/-104; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +216/-101; `python/sglang/srt/models/deepseek_v2.py` modified +89/-16; `python/sglang/srt/layers/attention/dsa/utils.py` modified +20/-1; `python/sglang/srt/layers/attention/dsa_backend.py` modified +6/-2; `python/sglang/srt/environ.py` modified +1/-0
  - tests: `test/registered/cuda_graph/piecewise/test_pcg_glm5_fp8_tp8.py` added +75/-0
- 验证与风险: diff 自带测试面 `test/registered/cuda_graph/piecewise/test_pcg_glm5_fp8_tp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28103 - Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test

- 链接: https://github.com/sgl-project/sglang/pull/28103
- 状态/时间: merged / 2026-06-25
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 9 个文件，+218/-19，可读 patch 334 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml`；技术摘要: 覆盖「Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test」；主要实现面是 `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4，涉及 `TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4`；`test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10 (36 lines); hunks: -6,9 +6,12; -19,30 +22,43; symbols: TestKimiK25Nvfp4, test_kimi_k25_nvfp4，涉及 `TestKimiK25Nvfp4, test_kimi_k25_nvfp4`；`.github/workflows/nightly-test-nvidia.yml` modified +18/-3 (21 lines); hunks: -539,7 +539,20 @@ jobs:; -549,8 +562,10 @@ jobs:；`test/run_suite.py` modified +8/-1 (9 lines); hunks: -121,8 +121,15。
- 代码 diff 细节:
  - `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4
  - `test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10 (36 lines); hunks: -6,9 +6,12; -19,30 +22,43; symbols: TestKimiK25Nvfp4, test_kimi_k25_nvfp4
  - `.github/workflows/nightly-test-nvidia.yml` modified +18/-3 (21 lines); hunks: -539,7 +539,20 @@ jobs:; -549,8 +562,10 @@ jobs:
  - `test/run_suite.py` modified +8/-1 (9 lines); hunks: -121,8 +121,15
  - `test/registered/gb300/test_glm5_fp8.py` modified +4/-1 (5 lines); hunks: -7,7 +7,10
- 关键代码摘录:

```diff
diff -- test/registered/gb300/test_deepseek_v4_pro_fp4.py
@@ -0,0 +1,152 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.performance_test_runner import PerformanceTestParams
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_kimi_k25_nvfp4.py
@@ -6,9 +6,12 @@
-register_cuda_ci(est_time=7200, suite="nightly-4-gpu-gb300", nightly=True)
+register_cuda_ci(
+    est_time=7200, suite="nightly-4-gpu-gb300-kimi-k25-nvfp4", nightly=True
+)
+DRAFT_MODEL_PATH = "lightseekorg/kimi-k2.5-eagle3-mla"
@@ -19,30 +22,43 @@
diff -- .github/workflows/nightly-test-nvidia.yml
@@ -539,7 +539,20 @@ jobs:
```

- 已读文件:
  - tests: `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0; `test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10; `test/run_suite.py` modified +8/-1; `test/registered/gb300/test_glm5_fp8.py` modified +4/-1; `test/registered/gb300/test_kimi_k25.py` modified +4/-1; `test/registered/gb300/test_qwen35_nvfp4.py` modified +4/-1
  - ci: `.github/workflows/nightly-test-nvidia.yml` modified +18/-3
- 验证与风险: diff 自带测试面 `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_glm5_fp8.py`, `test/registered/gb300/test_glm5_nvfp4.py`, `test/registered/gb300/test_kimi_k25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #29194 - [AMD] [GLM5] GLM-5.1 MXFP4 (MI355X) + enable EAGLE for gfx950 in cookbook

- 链接: https://github.com/sgl-project/sglang/pull/29194
- 状态/时间: merged / 2026-06-25
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+53/-17，可读 patch 188 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [GLM5] GLM-5.1 MXFP4 (MI355X) + enable EAGLE for gfx950 in cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；技术摘要: 覆盖「[AMD] [GLM5] GLM-5.1 MXFP4 (MI355X) + enable EAGLE for gfx950 in cookbook」；主要实现面是 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +34/-1 (35 lines); hunks: -43,6 +43,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/...; -51,43 +52,49 @@ import { GLM51Deployment } from '/src/snippets/autoregressiv...；`docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +19/-16 (35 lines); hunks: -4,7 +4,9 @@ export const GLM51Deployment = () => {; -25,11 +27,13 @@ export const GLM51Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +34/-1 (35 lines); hunks: -43,6 +43,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/...; -51,43 +52,49 @@ import { GLM51Deployment } from '/src/snippets/autoregressiv...
  - `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +19/-16 (35 lines); hunks: -4,7 +4,9 @@ export const GLM51Deployment = () => {; -25,11 +27,13 @@ export const GLM51Deployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx
@@ -43,6 +43,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/glm-51-deployment.
+      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>MXFP4</th>
@@ -51,43 +52,49 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/glm-51-deployment.
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>—</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>—</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>—</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>—</td>
diff -- docs_new/src/snippets/autoregressive/glm-51-deployment.jsx
@@ -4,7 +4,9 @@ export const GLM51Deployment = () => {
-  //   MI300X/MI325X/MI355X → BF16 (FP8 not verified on AMD)
+  //   MI300X / MI325X → BF16 (FP8 not verified on AMD)
+  //   MI355X (gfx950) → MXFP4 (amd/GLM-5.1-MXFP4); BF16 also supported.
+  //     MI350X is identical to MI355X (cooling only) and is omitted here.
@@ -25,11 +27,13 @@ export const GLM51Deployment = () => {
+        const isGfx950 = hw === 'mi355x'; // MI350X identical (cooling only)
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +34/-1; `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +19/-16
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29313 - [AMD] [GLM5] Mark EAGLE verified on MI300X/MI325X (gfx942) in GLM-5.1 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/29313
- 状态/时间: merged / 2026-06-26
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+22/-9，可读 patch 66 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] [GLM5] Mark EAGLE verified on MI300X/MI325X (gfx942) in GLM-5.1 cookbook」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`；技术摘要: 覆盖「[AMD] [GLM5] Mark EAGLE verified on MI300X/MI325X (gfx942) in GLM-5.1 cookbook」；主要实现面是 `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +10/-8 (18 lines); hunks: -170,14 +170,16 @@ export const GLM51Deployment = () => {；`docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +12/-1 (13 lines); hunks: -94,7 +94,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/...; -183,6 +183,7 @@ SGLANG_DSA_TRITON_PREFILL=1 sglang serve \。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +10/-8 (18 lines); hunks: -170,14 +170,16 @@ export const GLM51Deployment = () => {
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +12/-1 (13 lines); hunks: -94,7 +94,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/...; -183,6 +183,7 @@ SGLANG_DSA_TRITON_PREFILL=1 sglang serve \
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/glm-51-deployment.jsx
@@ -170,14 +170,16 @@ export const GLM51Deployment = () => {
-    // EAGLE MTP speculative decoding: emitted by default (recommended). Excluded
-    // only on MI300X/MI325X (gfx942), where it is not yet verified.
-    if (!['mi300x', 'mi325x'].includes(hardware)) {
-      cmd += ' \\\n  --speculative-algorithm EAGLE';
-      cmd += ' \\\n  --speculative-num-steps 3';
-      cmd += ' \\\n  --speculative-eagle-topk 1';
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx
@@ -94,7 +94,7 @@ import { GLM51Deployment } from '/src/snippets/autoregressive/glm-51-deployment.
-- **AMD GPUs**: BF16 and FP8 checkpoints run on MI300X/MI325X/MI355X at tp=8. On MI355X (gfx950), the MXFP4 checkpoint `amd/GLM-5.1-MXFP4` is also supported at tp=4 with `--kv-cac
+- **AMD GPUs**: BF16 and FP8 checkpoints run on MI300X/MI325X/MI355X at tp=8. On MI355X (gfx950), the MXFP4 checkpoint `amd/GLM-5.1-MXFP4` is also supported at tp=4 with `--kv-cac
@@ -183,6 +183,7 @@ SGLANG_DSA_TRITON_PREFILL=1 sglang serve \
+  --disable-custom-all-reduce \
@@ -201,6 +202,11 @@ sglang serve \
+  --speculative-algorithm EAGLE \
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx` modified +10/-8; `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +12/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs_new/src/snippets/autoregressive/glm-51-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29380 - [Docs] Add NVFP4 quantization to GLM-5.2 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/29380
- 状态/时间: merged / 2026-06-26
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+112/-12，可读 patch 224 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add NVFP4 quantization to GLM-5.2 cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「[Docs] Add NVFP4 quantization to GLM-5.2 cookbook」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +79/-0 (79 lines); hunks: -15,6 +15,7 @@ export const config = {; -29,6 +30,7 @@ export const config = {；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +5/-0 (5 lines); hunks: -171,4 +171,9 @@ export const benchmarks = [；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +11/-2 (13 lines); hunks: -52,6 +52,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...; -62,7 +66,7 @@ import { Playground } from "/src/snippets/_playground.jsx";；`docs_new/src/snippets/_deployment.jsx` modified +5/-3 (8 lines); hunks: -24,7 +24,8; -500,8 +501,9 @@ export const Deployment = ({ config, benchmarks }) => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +79/-0 (79 lines); hunks: -15,6 +15,7 @@ export const config = {; -29,6 +30,7 @@ export const config = {
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +5/-0 (5 lines); hunks: -171,4 +171,9 @@ export const benchmarks = [
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +11/-2 (13 lines); hunks: -52,6 +52,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...; -62,7 +66,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
  - `docs_new/src/snippets/_deployment.jsx` modified +5/-3 (8 lines); hunks: -24,7 +24,8; -500,8 +501,9 @@ export const Deployment = ({ config, benchmarks }) => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -15,6 +15,7 @@ export const config = {
+    { id: "nvfp4", label: "NVFP4" },
@@ -29,6 +30,7 @@ export const config = {
+    "default|nvfp4": "nvidia/GLM-5.2-NVFP4",
@@ -90,6 +92,9 @@ sgl-eval run aime25 \\
+    // NVFP4 needs the dev image with modelopt_fp4 support (per-quant override).
+    "b300|nvfp4":  "lmsysorg/sglang:dev-glm52-nvfp4",
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -171,4 +171,9 @@ export const benchmarks = [
+  // ---- NVFP4 (Blackwell Ultra) ----  benchmarks pending
+  { match: { hw: "b300",  variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "single" } },
+  { match: { hw: "b300",  variant: "default", quant: "nvfp4", strategy: "balanced",    nodes: "single" } },
+  { match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "single" } },
+  { match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "balanced",    nodes: "single" } },
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -52,6 +52,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
+<Note>
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +79/-0; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +5/-0; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +11/-2; `docs_new/src/snippets/_deployment.jsx` modified +5/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/_deployment.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29466 - Update GLM-5.2 B300 and GB300 NVFP4 cookbook settings

- 链接: https://github.com/sgl-project/sglang/pull/29466
- 状态/时间: merged / 2026-06-26
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+8/-8，可读 patch 44 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Update GLM-5.2 B300 and GB300 NVFP4 cookbook settings」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；技术摘要: 覆盖「Update GLM-5.2 B300 and GB300 NVFP4 cookbook settings」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-8 (16 lines); hunks: -652,8 +652,8 @@ sgl-eval run aime25 \\; -667,8 +667,8 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-8 (16 lines); hunks: -652,8 +652,8 @@ sgl-eval run aime25 \\; -667,8 +667,8 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -652,8 +652,8 @@ sgl-eval run aime25 \\
-        "--chunked-prefill-size 131072",
-        "--mem-fraction-static 0.70",
+        "--chunked-prefill-size 8192",
+        "--mem-fraction-static 0.8",
@@ -667,8 +667,8 @@ sgl-eval run aime25 \\
-        "--chunked-prefill-size 131072",
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29486 - [Cookbook] GLM-5.2: tune GB300 NVFP4 recipes + fill benchmarks

- 链接: https://github.com/sgl-project/sglang/pull/29486
- 状态/时间: merged / 2026-06-27
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+68/-12，可读 patch 132 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Cookbook] GLM-5.2: tune GB300 NVFP4 recipes + fill benchmarks」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；技术摘要: 覆盖「[Cookbook] GLM-5.2: tune GB300 NVFP4 recipes + fill benchmarks」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +32/-9 (41 lines); hunks: -635,16 +635,16 @@ sgl-eval run aime25 \\; -663,7 +663,6 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +36/-3 (39 lines); hunks: -171,9 +171,42 @@ export const benchmarks = [。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +32/-9 (41 lines); hunks: -635,16 +635,16 @@ sgl-eval run aime25 \\; -663,7 +663,6 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +36/-3 (39 lines); hunks: -171,9 +171,42 @@ export const benchmarks = [
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -635,16 +635,16 @@ sgl-eval run aime25 \\
-    // NVFP4 (Blackwell Ultra) — nvidia/GLM-5.2-NVFP4 (Model Optimizer).
-    // TP4 on B300 / GB300, low-latency + balanced. GB300 mirrors the B300
-    // recipe (same TP4 / flags; the 4-GPU GB300 node fits the ~381 GB build).
+    // NVFP4 (Blackwell Ultra) — nvidia/GLM-5.2-NVFP4 (Model Optimizer). TP4.
+    // B300: low-latency + balanced (the 4-GPU GB300 node fits the ~381 GB build).
+    // GB300: low-latency / balanced / high-throughput measured on a single 4xGB300
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -171,9 +171,42 @@ export const benchmarks = [
-  // ---- NVFP4 (Blackwell Ultra) ----  benchmarks pending
+  // ---- NVFP4 (Blackwell Ultra) ----
-  { match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "single" } },
-  { match: { hw: "gb300", variant: "default", quant: "nvfp4", strategy: "balanced",    nodes: "single" } },
+  // ---- GB300 + NVFP4 ----  (4-GPU single node, TP4; nvidia/GLM-5.2-NVFP4 via --quantization modelopt_fp4,
+  // measured on the lmsysorg/sglang:dev-glm52-nvfp4 preview image, flush-cache every run.
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +32/-9; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +36/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28731 - [cookbook] drop redundant serve flags (GLM-5.2) + fix M3 page-size note

- 链接: https://github.com/sgl-project/sglang/pull/28731
- 状态/时间: merged / 2026-06-29
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+64/-193，可读 patch 543 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[cookbook] drop redundant serve flags (GLM-5.2) + fix M3 page-size note」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；技术摘要: 覆盖「[cookbook] drop redundant serve flags (GLM-5.2) + fix M3 page-size note」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +50/-157 (207 lines); hunks: -3,164 +3,95; -171,42 +102,4 @@ export const benchmarks = [; symbols: kernels，涉及 `kernels`；`docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-30 (38 lines); hunks: -55,6 +55,7 @@ export const config = {; -185,7 +186,6 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +0/-4 (4 lines); hunks: -211,7 +211,6 @@ sgl-eval run mmmu_pro \\; -230,7 +229,6 @@ sgl-eval run mmmu_pro \\；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +4/-0 (4 lines); hunks: -52,6 +52,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +50/-157 (207 lines); hunks: -3,164 +3,95; -171,42 +102,4 @@ export const benchmarks = [; symbols: kernels
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-30 (38 lines); hunks: -55,6 +55,7 @@ export const config = {; -185,7 +186,6 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +0/-4 (4 lines); hunks: -211,7 +211,6 @@ sgl-eval run mmmu_pro \\; -230,7 +229,6 @@ sgl-eval run mmmu_pro \\
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +4/-0 (4 lines); hunks: -52,6 +52,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...
  - `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +2/-2 (4 lines); hunks: -117,10 +117,10 @@ The first import JIT-compiles the kernels, which can take...
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -3,164 +3,95 @@
-  // ---- H200 + FP8 ----  (measured on the v0.5.13.post1 release image, flush-cache on every run)
-  {
-    // EAGLE MTP 5-1-6 (was 3-1-4): accept ~5.96/6 → +31%/+15% throughput, -25%/-11% TPOT vs 3-1-4.
-    // KV stays bf16 (Hopper auto-default). fp8 KV measured worse on H200 (slower flashmla_kv prefill
-    // + lower decode throughput): conc=1 31 gpu / TTFT 838, conc=16 96 gpu / TTFT 6650.
-    match: { hw: "h200", variant: "default", quant: "fp8", strategy: "low-latency", nodes: "single" },
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -55,6 +55,7 @@ export const config = {
+  --random-range-ratio 1.0 \\
@@ -185,7 +186,6 @@ sgl-eval run aime25 \\
-        "--cuda-graph-max-bs-decode 32",
@@ -205,11 +205,10 @@ sgl-eval run aime25 \\
-        "--cuda-graph-max-bs-decode 128",
-        "--max-running-requests 80",
diff -- docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx
@@ -211,7 +211,6 @@ sgl-eval run mmmu_pro \\
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +50/-157; `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +8/-30; `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx` modified +0/-4; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +4/-0; `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/cookbook/autoregressive/MiniMax/MiniMax-M3.mdx`, `docs_new/src/snippets/configs/MiniMaxAI/minimax-m3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29557 - [cookbook] GLM-5.2 NVFP4 B300: TP8 recipe + 3 strategies

- 链接: https://github.com/sgl-project/sglang/pull/29557
- 状态/时间: merged / 2026-06-29
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+74/-8，可读 patch 117 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[cookbook] GLM-5.2 NVFP4 B300: TP8 recipe + 3 strategies」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；技术摘要: 覆盖「[cookbook] GLM-5.2 NVFP4 B300: TP8 recipe + 3 strategies」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +39/-8 (47 lines); hunks: -614,11 +614,12 @@ sgl-eval run aime25 \\; -685,14 +686,14 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-0 (35 lines); hunks: -134,4 +134,39 @@ export const benchmarks = [。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +39/-8 (47 lines); hunks: -614,11 +614,12 @@ sgl-eval run aime25 \\; -685,14 +686,14 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-0 (35 lines); hunks: -134,4 +134,39 @@ export const benchmarks = [
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -614,11 +614,12 @@ sgl-eval run aime25 \\
-    // NVFP4 — nvidia/GLM-5.2-NVFP4 (Model Optimizer).
-    // B200: 8-GPU single node, TP8 (low-latency / balanced / high-throughput); balanced &
+    // NVFP4 — nvidia/GLM-5.2-NVFP4 (Model Optimizer). TP8 on B200/B300, TP4 on GB300.
+    // B200/B300: 8-GPU single node, TP8 (low-latency / balanced / high-throughput); balanced &
-    // B300/GB300: 4-GPU single node, TP4 (the node fits the ~381 GB build); GB300 adds dp4 on
-    // balanced & high-throughput. Blackwell NVFP4 measured on the dev-glm52-nvfp4 preview image.
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -134,4 +134,39 @@ export const benchmarks = [
+  // ---- B300 + NVFP4 ----  (8-GPU single node, TP8; nvidia/GLM-5.2-NVFP4 via --quantization modelopt_fp4,
+  // measured on the lmsysorg/sglang:dev-glm52-nvfp4 preview image, flush-cache every run.
+  // tokens_per_sec_per_gpu = total server output tok/s / 8 GPUs (410→51, 1793→224, 1220→153, 1641→205, 3439→430).
+  // aime25 overrides the variant default (87.7 → 89.58, measured on this NVFP4 build); gsm8k inherits the default.)
+  {
+    match: { hw: "b300", variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +39/-8; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29674 - docs: add B200 NVFP4 recipes + benchmarks to GLM-5.2 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/29674
- 状态/时间: merged / 2026-06-29
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+97/-4，可读 patch 121 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: add B200 NVFP4 recipes + benchmarks to GLM-5.2 cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；技术摘要: 覆盖「docs: add B200 NVFP4 recipes + benchmarks to GLM-5.2 cookbook」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +65/-4 (69 lines); hunks: -94,6 +94,7 @@ sgl-eval run aime25 \\; -613,11 +614,71 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +32/-0 (32 lines); hunks: -102,4 +102,36 @@ export const benchmarks = [。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +65/-4 (69 lines); hunks: -94,6 +94,7 @@ sgl-eval run aime25 \\; -613,11 +614,71 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +32/-0 (32 lines); hunks: -102,4 +102,36 @@ export const benchmarks = [
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -94,6 +94,7 @@ sgl-eval run aime25 \\
+    "b200|nvfp4":  "lmsysorg/sglang:dev-glm52-nvfp4",
@@ -613,11 +614,71 @@ sgl-eval run aime25 \\
-    // NVFP4 (Blackwell Ultra) — nvidia/GLM-5.2-NVFP4 (Model Optimizer). TP4.
-    // B300: low-latency + balanced (the 4-GPU GB300 node fits the ~381 GB build).
-    // GB300: low-latency / balanced / high-throughput measured on a single 4xGB300
-    // node — balanced & high-throughput add DP-Attention (dp4); low-latency uses MTP 5-1-6.
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -102,4 +102,36 @@ export const benchmarks = [
+  // ---- B200 + NVFP4 ----  (8-GPU single node, TP8; nvidia/GLM-5.2-NVFP4 via --quantization modelopt_fp4,
+  // measured on the lmsysorg/sglang:dev-glm52-nvfp4 preview image, flush-cache every run.
+  // ttft_ms/tpot_ms are P50; tokens_per_sec_per_gpu = output tok/s/GPU.
+  // balanced & high-throughput add DP-Attention (dp8); low-latency uses MTP 5-1-6, balanced MTP 2-1-3.)
+  {
+    match: { hw: "b200", variant: "default", quant: "nvfp4", strategy: "low-latency", nodes: "single" },
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +65/-4; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +32/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #28471 - docs(cookbook): add AMD MI300X/MI325X/MI355X support for GLM-5.2

- 链接: https://github.com/sgl-project/sglang/pull/28471
- 状态/时间: merged / 2026-06-30
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+324/-5，可读 patch 383 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): add AMD MI300X/MI325X/MI355X support for GLM-5.2」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs(cookbook): add AMD MI300X/MI325X/MI355X support for GLM-5.2」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +284/-4 (288 lines); hunks: -6,6 +6,7 @@ export const config = {; -93,6 +94,9 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +31/-0 (31 lines); hunks: -169,4 +169,35 @@ export const benchmarks = [；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-1 (10 lines); hunks: -1,6 +1,6; -113,6 +113,14 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +284/-4 (288 lines); hunks: -6,6 +6,7 @@ export const config = {; -93,6 +94,9 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +31/-0 (31 lines); hunks: -169,4 +169,35 @@ export const benchmarks = [
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-1 (10 lines); hunks: -1,6 +1,6; -113,6 +113,14 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -6,6 +6,7 @@ export const config = {
+    "mi355x", "mi325x", "mi300x",
@@ -93,6 +94,9 @@ sgl-eval run aime25 \\
+    mi355x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm720-mi35x-20260618",
+    mi325x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm700-mi30x-20260616",
+    mi300x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm700-mi30x-20260616",
@@ -113,8 +117,8 @@ sgl-eval run aime25 \\
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -169,4 +169,35 @@ export const benchmarks = [
+  // ---- MI355X + FP8 ----  gfx950, TP8, DSA tilelang, NO MTP (disabled on AMD).
+  // Measured on lmsysorg/sglang-rocm:v0.5.13.post1-rocm720-mi35x-20260618, flush-cache every run.
+  // No spec-decoding, so not directly comparable to the NVIDIA low-latency cells (EAGLE MTP).
+  {
+    match: { hw: "mi355x", variant: "default", quant: "fp8", strategy: "low-latency", nodes: "single" },
+    sglang_version: "0.5.13.post1",
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -1,6 +1,6 @@
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +284/-4; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +31/-0; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29544 - docs: add PD disaggregation to GLM-5.2 cookbook playground

- 链接: https://github.com/sgl-project/sglang/pull/29544
- 状态/时间: merged / 2026-07-02
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+53/-8，可读 patch 91 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: add PD disaggregation to GLM-5.2 cookbook playground」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/_playground.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「docs: add PD disaggregation to GLM-5.2 cookbook playground」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/_playground.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +42/-1 (43 lines); hunks: -156,7 +156,48 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/_playground.jsx` modified +10/-7 (17 lines); hunks: -39,9 +39,14 @@ export const Playground = ({ config }) => {; -698,12 +703,10 @@ export const Playground = ({ config }) => {；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +42/-1 (43 lines); hunks: -156,7 +156,48 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/_playground.jsx` modified +10/-7 (17 lines); hunks: -39,9 +39,14 @@ export const Playground = ({ config }) => {; -698,12 +703,10 @@ export const Playground = ({ config }) => {
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -156,7 +156,48 @@ sgl-eval run aime25 \\
-    // ----- Card 5: "Hierarchical KV Cache" -----
+    // ----- Card 5: "PD Disaggregation" -----
+    // GLM-5.2 is a DSA model (same family as DeepSeek-V3.2/V4) and supports
+    // prefill/decode disaggregation. Owns the `--disaggregation-*` flags; the
+    // engine also pins role-specific serving ports (spaced apart) so prefill +
+    // decode don't collide on one host.
diff -- docs_new/src/snippets/_playground.jsx
@@ -39,9 +39,14 @@ export const Playground = ({ config }) => {
+  // Single-host PD runs prefill + decode as two engines on one box. Each derives
+  // 5 consecutive ZMQ/dist ports from its --port (port+233, see server_args.py
+  // ZMQ_TCP_PORT_DELTA), so the serve ports are spaced 100 apart to keep those
+  // derived ranges from overlapping — no --dist-init-addr needed single-host.
+  // `dist` is only used by the multi-node renderer (cross-node rendezvous).
-    decode:  { serve: 30001, dist: 30435 },
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -111,6 +111,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +42/-1; `docs_new/src/snippets/_playground.jsx` modified +10/-7; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/_playground.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #30021 - [CI] Add GLM52 NVFP4 MTP B200 tests

- 链接: https://github.com/sgl-project/sglang/pull/30021
- 状态/时间: merged / 2026-07-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；关联提交 `1f0f353d9218`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+83/-8，可读 patch 134 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Add GLM52 NVFP4 MTP B200 tests」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；技术摘要: 覆盖「[CI] Add GLM52 NVFP4 MTP B200 tests」；主要实现面是 `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py` added +36/-0 (36 lines); hunks: -0,0 +1,36; symbols: TestGLM52NVFP4DPMTP，涉及 `TestGLM52NVFP4DPMTP`；`test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: TestGLM52NVFP4TPMTP，涉及 `TestGLM52NVFP4TPMTP`。
- 代码 diff 细节:
  - `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py` added +36/-0 (36 lines); hunks: -0,0 +1,36; symbols: TestGLM52NVFP4DPMTP
  - `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: TestGLM52NVFP4TPMTP
- 关键代码摘录:

```diff
diff -- test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py
@@ -0,0 +1,36 @@
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.kits.spec_decoding_kit import SpecDecodingMixin
+from sglang.test.server_fixtures.dsa_mtp_fixture import (
+    DsaMtpEvalConfigDefaults,
diff -- test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py
@@ -0,0 +1,34 @@
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.kits.spec_decoding_kit import SpecDecodingMixin
+from sglang.test.server_fixtures.dsa_mtp_fixture import (
+    DsaMtpEvalConfigDefaults,
```

- 已读文件:
  - tests: `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py` added +36/-0; `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` added +34/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/server_fixtures/dsa_mtp_fixture.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #29421 - [Feat][GLM5.2] Add DSA Cache Layer Split under Prefill CP

- 链接: https://github.com/sgl-project/sglang/pull/29421
- 状态/时间: merged / 2026-07-09
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 21 个文件，+1507/-72，可读 patch 2185 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feat][GLM5.2] Add DSA Cache Layer Split under Prefill CP」；模型线: GLM-5/5.1；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/layers/cp/utils.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py`；技术摘要: 覆盖「[Feat][GLM5.2] Add DSA Cache Layer Split under Prefill CP」；主要实现面是 `python/sglang/srt/layers/cp/utils.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/cp/utils.py` modified +92/-1 (93 lines); hunks: -14,7 +14,7; -33,13 +33,99; symbols: is_glm_dsa_cache_layer_split_enabled, get_glm_dsa_cp_layer_shard_info, get_glm_dsa_layer_split_effective_num_layers, get_layer_shard_range，涉及 `is_glm_dsa_cache_layer_split_enabled, get_glm_dsa_cp_layer_shard_info, get_glm_dsa_layer_split_effective_num_layers`；`python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +26/-13 (39 lines); hunks: -673,6 +673,10 @@ def _fused_k_prepare_and_store(; -801,6 +805,15 @@ def _update_rope_guarded(dst: torch.Tensor, src: torch.Tens...; symbols: _fused_k_prepare_and_store, _update_rope_guarded, _get_index_k_read_buffer, _pad_heads_for_deep_gemm，涉及 `_fused_k_prepare_and_store, _update_rope_guarded, _get_index_k_read_buffer`；`python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +18/-3 (21 lines); hunks: -947,16 +947,31 @@ def _init_pools(self: ModelRunner):; symbols: _init_pools，涉及 `_init_pools`；`python/sglang/srt/layers/communicator_dsa_cp.py` modified +20/-0 (20 lines); hunks: -38,6 +38,7; -48,6 +49,25 @@ def dsa_enable_prefill_cp():; symbols: dsa_enable_prefill_cp, maybe_prefetch_next_full_attention_kv, dsa_cp_gather_hidden_states，涉及 `dsa_enable_prefill_cp, maybe_prefetch_next_full_attention_kv, dsa_cp_gather_hidden_states`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/cp/utils.py` modified +92/-1 (93 lines); hunks: -14,7 +14,7; -33,13 +33,99; symbols: is_glm_dsa_cache_layer_split_enabled, get_glm_dsa_cp_layer_shard_info, get_glm_dsa_layer_split_effective_num_layers, get_layer_shard_range
  - `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +26/-13 (39 lines); hunks: -673,6 +673,10 @@ def _fused_k_prepare_and_store(; -801,6 +805,15 @@ def _update_rope_guarded(dst: torch.Tensor, src: torch.Tens...; symbols: _fused_k_prepare_and_store, _update_rope_guarded, _get_index_k_read_buffer, _pad_heads_for_deep_gemm
  - `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +18/-3 (21 lines); hunks: -947,16 +947,31 @@ def _init_pools(self: ModelRunner):; symbols: _init_pools
  - `python/sglang/srt/layers/communicator_dsa_cp.py` modified +20/-0 (20 lines); hunks: -38,6 +38,7; -48,6 +49,25 @@ def dsa_enable_prefill_cp():; symbols: dsa_enable_prefill_cp, maybe_prefetch_next_full_attention_kv, dsa_cp_gather_hidden_states
  - `python/sglang/srt/model_executor/pool_configurator.py` modified +14/-5 (19 lines); hunks: -177,14 +177,21 @@ def _compute_cell_size(self, mr: ModelRunner, num_layers:...; -195,7 +202,7 @@ def _compute_cell_size(self, mr: ModelRunner, num_layers: in...; symbols: _compute_cell_size
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/cp/utils.py
@@ -14,7 +14,7 @@
-from typing import Any, Optional, Tuple
+from typing import TYPE_CHECKING, Any, Optional, Tuple
@@ -33,13 +33,99 @@
+if TYPE_CHECKING:
+    from sglang.srt.model_executor.model_runner import ModelRunner
+def is_glm_dsa_cache_layer_split_enabled(model_runner: "ModelRunner") -> bool:
diff -- python/sglang/srt/layers/attention/dsa/dsa_indexer.py
@@ -673,6 +673,10 @@ def _fused_k_prepare_and_store(
+        if hasattr(pool, "invalidate_index_buffer_for_layer"):
+            pool.invalidate_index_buffer_for_layer(layer_id)
+        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
+            return
@@ -801,6 +805,15 @@ def _update_rope_guarded(dst: torch.Tensor, src: torch.Tensor) -> None:
+    @staticmethod
diff -- python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py
@@ -947,16 +947,31 @@ def _init_pools(self: ModelRunner):
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/cp/utils.py` modified +92/-1; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +26/-13; `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +18/-3; `python/sglang/srt/layers/communicator_dsa_cp.py` modified +20/-0; `python/sglang/srt/model_executor/pool_configurator.py` modified +14/-5; `python/sglang/srt/models/deepseek_v2.py` modified +17/-1
  - tests: `test/registered/unit/model_executor/test_pool_configurator.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py`, `test/registered/unit/mem_cache/test_dsa_layer_shard_utils.py`, `test/registered/unit/mem_cache/test_dsa_layer_split_broadcast.py`, `test/registered/unit/mem_cache/test_hicache_staged_write_back_dispatch.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #30826 - Update GLM-5.2 NVFP4 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/30826
- 状态/时间: merged / 2026-07-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+13/-18，可读 patch 122 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Update GLM-5.2 NVFP4 cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「Update GLM-5.2 NVFP4 cookbook」；主要实现面是 `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +10/-5 (15 lines); hunks: -97,10 +97,6 @@ sgl-eval run aime25 \\; -668,7 +664,6 @@ sgl-eval run aime25 \\；`docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +2/-8 (10 lines); hunks: -103,12 +103,11 @@ export const benchmarks = [; -118,7 +117,6 @@ export const benchmarks = [；`docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-5 (6 lines); hunks: -56,10 +56,6 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...; -107,7 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +10/-5 (15 lines); hunks: -97,10 +97,6 @@ sgl-eval run aime25 \\; -668,7 +664,6 @@ sgl-eval run aime25 \\
  - `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +2/-8 (10 lines); hunks: -103,12 +103,11 @@ export const benchmarks = [; -118,7 +117,6 @@ export const benchmarks = [
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-5 (6 lines); hunks: -56,10 +56,6 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...; -107,7 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,10 +97,6 @@ sgl-eval run aime25 \\
-    // NVFP4 needs the dev image with modelopt_fp4 support (per-quant override).
-    "b200|nvfp4":  "lmsysorg/sglang:dev-glm52-nvfp4",
-    "b300|nvfp4":  "lmsysorg/sglang:dev-glm52-nvfp4",
-    "gb300|nvfp4": "lmsysorg/sglang:dev-glm52-nvfp4",
@@ -668,7 +664,6 @@ sgl-eval run aime25 \\
-    // Blackwell NVFP4 measured on the dev-glm52-nvfp4 preview image.
diff -- docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -103,12 +103,11 @@ export const benchmarks = [
-  // measured on the lmsysorg/sglang:dev-glm52-nvfp4 preview image, flush-cache every run.
+  // flush-cache every run.
-    sglang_version: "dev-glm52-nvfp4",
@@ -118,7 +117,6 @@ export const benchmarks = [
-    sglang_version: "dev-glm52-nvfp4",
@@ -128,19 +126,17 @@ export const benchmarks = [
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -56,10 +56,6 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
```

- 已读文件:
  - docs: `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx` modified +10/-5; `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +2/-8; `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs_new/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs_new/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #30992 - support GLM-5.2 MTP index sharing with prefill CP

- 链接: https://github.com/sgl-project/sglang/pull/30992
- 状态/时间: merged / 2026-07-14
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+529/-51，可读 patch 760 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「support GLM-5.2 MTP index sharing with prefill CP」；模型线: GLM-5/5.1；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/layers/attention/dsa/transform_index.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/layers/attention/dsa_backend.py`；技术摘要: 覆盖「support GLM-5.2 MTP index sharing with prefill CP」；主要实现面是 `python/sglang/srt/layers/attention/dsa/transform_index.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/layers/attention/dsa_backend.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/dsa/transform_index.py` modified +142/-20 (162 lines); hunks: -1,3 +1,4; -6,11 +7,39; symbols: transform_index_page_table_prefill, transform_index_page_table_decode, _allocate_prefill_result, transform_index_page_table_decode_kernel，涉及 `transform_index_page_table_prefill, transform_index_page_table_decode, _allocate_prefill_result`；`python/sglang/srt/models/deepseek_nextn.py` modified +61/-18 (79 lines); hunks: -33,6 +33,7; -60,6 +61,34; symbols: _gather_dsa_topk_indices_for_cp, forward，涉及 `_gather_dsa_topk_indices_for_cp, forward`；`python/sglang/srt/layers/attention/dsa_backend.py` modified +22/-9 (31 lines); hunks: -1898,19 +1898,20 @@ def forward_extend(; -1929,6 +1930,12 @@ def forward_extend(; symbols: forward_extend, _forward_trtllm，涉及 `forward_extend, _forward_trtllm`；`test/registered/kernels/test_dsa_transform_index.py` added +240/-0 (240 lines); hunks: -0,0 +1,240; symbols: TestDSATransformIndex, setUp, tearDown, _make_page_table，涉及 `TestDSATransformIndex, setUp, tearDown`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/dsa/transform_index.py` modified +142/-20 (162 lines); hunks: -1,3 +1,4; -6,11 +7,39; symbols: transform_index_page_table_prefill, transform_index_page_table_decode, _allocate_prefill_result, transform_index_page_table_decode_kernel
  - `python/sglang/srt/models/deepseek_nextn.py` modified +61/-18 (79 lines); hunks: -33,6 +33,7; -60,6 +61,34; symbols: _gather_dsa_topk_indices_for_cp, forward
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +22/-9 (31 lines); hunks: -1898,19 +1898,20 @@ def forward_extend(; -1929,6 +1930,12 @@ def forward_extend(; symbols: forward_extend, _forward_trtllm
  - `test/registered/kernels/test_dsa_transform_index.py` added +240/-0 (240 lines); hunks: -0,0 +1,240; symbols: TestDSATransformIndex, setUp, tearDown, _make_page_table
  - `test/registered/cp/test_glm52_cp_index_share.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: TestGLM52CPInterleave, setUpClass, tearDownClass
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/dsa/transform_index.py
@@ -1,3 +1,4 @@
+from itertools import accumulate
@@ -6,11 +7,39 @@
-    return transform_index_page_table_prefill_ref(**kwargs)
+    return transform_index_page_table_prefill_fast(**kwargs)
-    return transform_index_page_table_decode_ref(**kwargs)
+    return transform_index_page_table_decode_fast(**kwargs)
diff -- python/sglang/srt/models/deepseek_nextn.py
@@ -33,6 +33,7 @@
+    is_dsa_prefill_cp_round_robin_split,
@@ -60,6 +61,34 @@
+def _gather_dsa_topk_indices_for_cp(
+    topk_indices: torch.Tensor,
+    local_num_tokens: int,
+    cp_size: int,
diff -- python/sglang/srt/layers/attention/dsa_backend.py
@@ -1898,19 +1898,20 @@ def forward_extend(
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/dsa/transform_index.py` modified +142/-20; `python/sglang/srt/models/deepseek_nextn.py` modified +61/-18; `python/sglang/srt/layers/attention/dsa_backend.py` modified +22/-9; `python/sglang/srt/speculative/eagle_worker_v2.py` modified +0/-3; `python/sglang/srt/server_args.py` modified +1/-1
  - tests: `test/registered/kernels/test_dsa_transform_index.py` added +240/-0; `test/registered/cp/test_glm52_cp_index_share.py` added +63/-0
- 验证与风险: diff 自带测试面 `test/registered/cp/test_glm52_cp_index_share.py`, `test/registered/kernels/test_dsa_transform_index.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31289 - [CI] Lower GLM-5.2 NVFP4 MTP speed threshold

- 链接: https://github.com/sgl-project/sglang/pull/31289
- 状态/时间: merged / 2026-07-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；关联提交 `5af670284e78`；保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Lower GLM-5.2 NVFP4 MTP speed threshold」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；技术摘要: 覆盖「[CI] Lower GLM-5.2 NVFP4 MTP speed threshold」；主要实现面是 `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP，涉及 `TestGLM52NVFP4TPMTP`。
- 代码 diff 细节:
  - `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP
- 关键代码摘录:

```diff
diff -- test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py
@@ -21,7 +21,7 @@ class TestGLM52NVFP4TPMTP(
-    bs_1_speed_thres = 300
+    bs_1_speed_thres = 250
```

- 已读文件:
  - tests: `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/models_e2e/test_dsa_glm52_nvfp4_tp_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31512 - Add nightly test for GLM5.2 LayerSplit

- 链接: https://github.com/sgl-project/sglang/pull/31512
- 状态/时间: merged / 2026-07-17
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+30/-14，可读 patch 85 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add nightly test for GLM5.2 LayerSplit」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py`；技术摘要: 覆盖「Add nightly test for GLM5.2 LayerSplit」；主要实现面是 `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py` modified +30/-14 (44 lines); hunks: -9,8 +9,7; -22,10 +21,9; symbols: TestGLM52DSACacheLayerSplit，涉及 `TestGLM52DSACacheLayerSplit`。
- 代码 diff 细节:
  - `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py` modified +30/-14 (44 lines); hunks: -9,8 +9,7; -22,10 +21,9; symbols: TestGLM52DSACacheLayerSplit
- 关键代码摘录:

```diff
diff -- test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py
@@ -9,8 +9,7 @@
-Sized for the 4-GPU B200 runner (prefill TP=2 + decode TP=2) rather than an
-8-GPU deployment, since the 8-gpu-b200 runner is nightly-only.
+Runs nightly on an 8-GPU B200 runner (prefill TP=4 + decode TP=4).
@@ -22,10 +21,9 @@
-    est_time=1200,
-    stage="extra-b",
```

- 已读文件:
  - tests: `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py` modified +30/-14
- 验证与风险: diff 自带测试面 `test/registered/models_e2e/test_dsa_glm52_cache_layer_split.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #31577 - [Doc] Update GLM5.2 Cookbook with LayerSplit usage

- 链接: https://github.com/sgl-project/sglang/pull/31577
- 状态/时间: merged / 2026-07-17
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+18/-1，可读 patch 30 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Doc] Update GLM5.2 Cookbook with LayerSplit usage」；模型线: GLM-5/5.1；类别: 文档/测试/CI；主要 diff: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「[Doc] Update GLM5.2 Cookbook with LayerSplit usage」；主要实现面是 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +18/-1 (19 lines); hunks: -107,7 +107,6 @@ import { Playground } from "/src/snippets/_playground.jsx";; -247,3 +246,21 @@ Two of these matter specifically for GLM-5.2:。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +18/-1 (19 lines); hunks: -107,7 +107,6 @@ import { Playground } from "/src/snippets/_playground.jsx";; -247,3 +246,21 @@ Two of these matter specifically for GLM-5.2:
- 关键代码摘录:

```diff
diff -- docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -107,7 +107,6 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **Context Parallelism (CP) for long prefill.** DSA prefill CP splits the long-prefill attention across `--attn-cp-size` ranks. This gives a large prefill-latency win at long con
@@ -247,3 +246,21 @@ Two of these matter specifically for GLM-5.2:
+### 3.5 Context Parallelism
+Prefill context parallelism can help with reduction of TTFT under long context. To enable prefill context parallelism for GLM 5.2, please append the following arguments:
+'''bash
+--attn-cp-size 8 \
```

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +18/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #32120 - [AMD][DI][CI] 8/N Add GLM-5.2 MXFP4 1P1D DI/CI recipes (base + MTP + DP8/EP8)

- 链接: https://github.com/sgl-project/sglang/pull/32120
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml`；关联提交 `fc9479243ef8`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 5 个文件，+382/-0，可读 patch 390 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD][DI][CI] 8/N Add GLM-5.2 MXFP4 1P1D DI/CI recipes (base + MTP + DP8/EP8)」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml`；技术摘要: 覆盖「[AMD][DI][CI] 8/N Add GLM-5.2 MXFP4 1P1D DI/CI recipes (base + MTP + DP8/EP8)」；主要实现面是 `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` added +81/-0 (81 lines); hunks: -0,0 +1,81；`scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml` added +80/-0 (80 lines); hunks: -0,0 +1,80；`scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml` added +78/-0 (78 lines); hunks: -0,0 +1,78；`scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8.yaml` added +71/-0 (71 lines); hunks: -0,0 +1,71。
- 代码 diff 细节:
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` added +81/-0 (81 lines); hunks: -0,0 +1,81
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml` added +80/-0 (80 lines); hunks: -0,0 +1,80
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml` added +78/-0 (78 lines); hunks: -0,0 +1,78
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8.yaml` added +71/-0 (71 lines); hunks: -0,0 +1,71
- 关键代码摘录:

```diff
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml
@@ -0,0 +1,81 @@
+# MI355X GLM-5.2 (MXFP4) 2-node 1P1D disaggregation recipe — TP8 + MTP.
+#
+# GLM-5.2 ships a built-in NextN MTP head (num_nextn_predict_layers=1), same
+# mechanism as DeepSeek-V4 — no external draft checkpoint. DSA attention is
+# auto-selected (see 1p1d.yaml).
+#
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml
@@ -0,0 +1,80 @@
+# MI355X GLM-5.2 (MXFP4) 2-node 1P1D disaggregation recipe — DP8 + narrow EP8 + MTP.
+#
+# DSA attention is auto-selected (see 1p1d.yaml). DP-attention 8 + within-node
+# EP8 + built-in NextN MTP head (no external draft).
+#
+# Consumed by:
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml
@@ -0,0 +1,78 @@
```

- 已读文件:
  - other: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` added +81/-0; `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8-mtp.yaml` added +80/-0; `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d.yaml` added +78/-0; `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-dp8ep8.yaml` added +71/-0
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #33935 - Clean GLM-5.2 NVFP4 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/33935
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `0c3a76fa0a5b`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+0/-4，可读 patch 18 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Clean GLM-5.2 NVFP4 cookbook」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；技术摘要: 覆盖「Clean GLM-5.2 NVFP4 cookbook」；主要实现面是 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +0/-4 (4 lines); hunks: -763,8 +763,6 @@ sgl-eval run aime25 \\; -830,8 +828,6 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +0/-4 (4 lines); hunks: -763,8 +763,6 @@ sgl-eval run aime25 \\; -830,8 +828,6 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -763,8 +763,6 @@ sgl-eval run aime25 \\
-        "--kv-cache-dtype fp8_e4m3",
-        "--bf16-gemm-backend cutedsl",
@@ -830,8 +828,6 @@ sgl-eval run aime25 \\
-        "--kv-cache-dtype fp8_e4m3",
-        "--bf16-gemm-backend cutedsl",
```

- 已读文件:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +0/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34379 - [AMD] GLM 5.2 MXFP4 SGLANG COOKBOOK

- 链接: https://github.com/sgl-project/sglang/pull/34379
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `b5d1453ed26b`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+1266/-1153，可读 patch 2446 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] GLM 5.2 MXFP4 SGLANG COOKBOOK」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「[AMD] GLM 5.2 MXFP4 SGLANG COOKBOOK」；主要实现面是 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1258/-1151 (2409 lines); hunks: -1,1151 +1,1258; symbols: kernels，涉及 `kernels`；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +8/-2 (10 lines); hunks: -70,7 +70,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -96,12 +96,17 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1258/-1151 (2409 lines); hunks: -1,1151 +1,1258; symbols: kernels
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +8/-2 (10 lines); hunks: -70,7 +70,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -96,12 +96,17 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -1,1151 +1,1258 @@
-// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
-// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
-export const config = {
-  modelName: "GLM-5.2",
-  supportedHardware: [
-    "h200", "b200", "gb300", "b300",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -70,7 +70,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-**GLM-5.2** is Z.ai's flagship Mixture-of-Experts model built on **DeepSeek Sparse Attention (DSA)**: a lightning indexer selects a sparse set of key tokens per query (top-2048),
+**GLM-5.2** is Z.ai's flagship Mixture-of-Experts model built on **DeepSeek Sparse Attention (DSA)**: a lightning indexer selects a sparse set of key tokens per query (top-2048),
@@ -96,12 +96,17 @@ import { Playground } from "/src/snippets/_playground.jsx";
+    <tr>
+      <td style={{padding: "9px 12px"}}><strong><a href="https://huggingface.co/amd/GLM-5.2-MXFP4">GLM-5.2-MXFP4</a></strong></td>
+      <td style={{padding: "9px 12px"}}>MoE · DSA · 256 experts (top-8) · MTP · MXFP4</td>
```

- 已读文件:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1258/-1151; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +8/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34476 - [AMD][DI][CI] Add GLM-5.2 MXFP4 wide-EP16 2P1D nightly recipes

- 链接: https://github.com/sgl-project/sglang/pull/34476
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml`；关联提交 `9deb6952afa4`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+204/-0，可读 patch 210 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD][DI][CI] Add GLM-5.2 MXFP4 wide-EP16 2P1D nightly recipes」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml`；技术摘要: 覆盖「[AMD][DI][CI] Add GLM-5.2 MXFP4 wide-EP16 2P1D nightly recipes」；主要实现面是 `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml`, `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml` added +90/-0 (90 lines); hunks: -0,0 +1,90；`scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml` added +82/-0 (82 lines); hunks: -0,0 +1,82。
- 代码 diff 细节:
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml` added +90/-0 (90 lines); hunks: -0,0 +1,90
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml` added +82/-0 (82 lines); hunks: -0,0 +1,82
- 关键代码摘录:

```diff
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml
@@ -0,0 +1,90 @@
+# MI355X GLM-5.2 (MXFP4) 4-node 2P1D disaggregation recipe -- narrow-prefill EP8 + MTP
+# + wide-decode EP16 (mirrors the DSV4-Pro / Kimi Oren config: wide EP only helps decode).
+#
+# Two prefill engines (EP8, one node each) + one decode engine (EP16) spanning 2
+# nodes, 4 nodes total. Prefill EP8 keeps MoE all-to-all INTRA-node (XGMI); decode
+# gets wide EP16 across nodes over mori. KV (prefill TP8 -> decode TP16) over mori.
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml
@@ -0,0 +1,82 @@
+# MI355X GLM-5.2 (MXFP4) 4-node 2P1D disaggregation recipe -- narrow-prefill EP8
+# + wide-decode EP16 (mirrors the DSV4-Pro / Kimi Oren config: wide EP only helps decode).
+#
+# Two prefill engines (EP8, one node each) + one decode engine (EP16) spanning 2
+# nodes, 4 nodes total. Prefill EP8 keeps MoE all-to-all INTRA-node (XGMI); decode
+# gets wide EP16 across nodes over mori. KV (prefill TP8 -> decode TP16) over mori.
```

- 已读文件:
  - other: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16-mtp.yaml` added +90/-0; `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/2p1d-ep16.yaml` added +82/-0
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #31554 - [Docs] Fill GLM-5.2 H200 FP8 speed cells (low-latency, balanced); fix MTP notation

- 链接: https://github.com/sgl-project/sglang/pull/31554
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；关联提交 `22dde1dd5b56`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+36/-5，可读 patch 55 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Fill GLM-5.2 H200 FP8 speed cells (low-latency, balanced); fix MTP notation」；模型线: GLM-5/5.1；类别: 缺陷修复；主要 diff: `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；技术摘要: 覆盖「[Docs] Fill GLM-5.2 H200 FP8 speed cells (low-latency, balanced); fix MTP notation」；主要实现面是 `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-4 (39 lines); hunks: -3,10 +3,41；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-4 (39 lines); hunks: -3,10 +3,41
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
@@ -3,10 +3,41 @@
-  // ---- H200 + FP8 ----  (serve recipe in glm-5.2.jsx; benchmark pending re-measurement)
-  { match: { hw: "h200", variant: "default", quant: "fp8", strategy: "low-latency", nodes: "single" } },
-  { match: { hw: "h200", variant: "default", quant: "fp8", strategy: "balanced", nodes: "single" } },
-  { match: { hw: "h200", variant: "default", quant: "fp8", strategy: "high-throughput", nodes: "single" } },
+  // ---- H200 + FP8 ----  (8-GPU single node; serve recipe in glm-5.2.jsx; real weights,
+  // --random-range-ratio 1.0, flush-cache every run)
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -57,7 +57,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx
-  Speed numbers are measured with `--random-range-ratio 1.0`, `--flush-cache`, on `main @ 09ca4fc`. Spec cells pin the EAGLE acceptance length via the serve env `SGLANG_SIMULATE_A
+  Speed numbers are measured with `--random-range-ratio 1.0`, `--flush-cache`, on `main @ 09ca4fc` (H200 FP8 cells: `v0.5.14 @ 49e384ce`). Spec cells pin the EAGLE acceptance leng
```

- 已读文件:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx` modified +35/-4; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #32570 - [AMD] Add GLM-5.2 MI35x nightly accuracy and perf benchmark

- 链接: https://github.com/sgl-project/sglang/pull/32570
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py`；关联提交 `02b93e7e01cd`
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+231/-10，可读 patch 300 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[AMD] Add GLM-5.2 MI35x nightly accuracy and perf benchmark」；模型线: GLM-5/5.1；类别: 性能/后端优化；主要 diff: `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py`；技术摘要: 覆盖「[AMD] Add GLM-5.2 MI35x nightly accuracy and perf benchmark」；主要实现面是 `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: TestGLM52FP8PerfMI35x, setUpClass, test_glm52_fp8_perf，涉及 `TestGLM52FP8PerfMI35x, setUpClass, test_glm52_fp8_perf`；`test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: TestGLM52FP8EvalMI35x, test_glm_52_fp8，涉及 `TestGLM52FP8EvalMI35x, test_glm_52_fp8`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: TestGLM52FP8PerfMI35x, setUpClass, test_glm52_fp8_perf
  - `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py` added +103/-0 (103 lines); hunks: -0,0 +1,103; symbols: TestGLM52FP8EvalMI35x, test_glm_52_fp8
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py
@@ -0,0 +1,106 @@
+"""MI35x nightly performance benchmark for GLM-5.2-FP8 (8-GPU).
+Benchmarks zai-org/GLM-5.2-FP8 at TP8 with the cookbook's MI355X / FP8 /
+low-latency / single-node server configuration. At 8K-input / 1K-output,
+batch 1 and 16 are the concurrency points the cookbook publishes, so drift from
+the recipe shows up directly; 8 and 64 extend the sweep to keep the batch range
+the retired GLM-5.1 MI35x benchmark used to cover.
diff -- test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py
@@ -0,0 +1,103 @@
+"""MI35x GLM-5.2-FP8 GSM8K Accuracy Evaluation Test (8-GPU)
+Tests zai-org/GLM-5.2-FP8 with the DSA tilelang backend on MI35x (gfx950).
+Server arguments track the GLM-5.2 cookbook's MI355X / FP8 / low-latency /
+single-node cell: TP8, DSA tilelang prefill+decode, 131072 chunked prefill,
+0.80 static memory fraction, and a 20-minute watchdog for weight loading.
+That cell ships as `verified: true` with published benchmarks, but nothing in
```

- 已读文件:
  - tests: `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py` added +106/-0; `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py` added +103/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_glm52_fp8_eval_mi35x.py`, `test/registered/amd/perf/mi35x/test_glm52_fp8_perf_mi35x.py`, `test/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36281 - [Unified Cache]: add glm5.2 per commit ci

- 链接: https://github.com/sgl-project/sglang/pull/36281
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py`；关联提交 `bec624827235`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+207/-263，可读 patch 501 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: TestGLM5UnifiedRadixCacheL3Accuracy, setUpClass, tearDownClass，涉及 `TestGLM5UnifiedRadixCacheL3Accuracy, setUpClass, tearDownClass`。
- 代码 diff 细节:
  - `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py` added +85/-0 (85 lines); hunks: -0,0 +1,85; symbols: TestGLM5UnifiedRadixCacheL3Accuracy, setUpClass, tearDownClass
- 关键代码摘录:

```diff
diff -- test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py
@@ -0,0 +1,85 @@
+"""UnifiedRadixTree + HiCache accuracy tests for GLM-5.2.
+Runs GLM-5.2-FP8 with HiCache L3 (file backend) under UnifiedRadixTree,
+verifying accuracy stays stable across a cache flush.
+"""
+import os
+import shutil
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py` added +85/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_dsv4.py`, `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_glm52.py`, `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_mamba.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36440 - Add GLM-5.3-Flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/36440
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `dfc40e0efe10`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+850/-4，可读 patch 890 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` added +502/-0 (502 lines); hunks: -0,0 +1,502；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` added +80/-0 (80 lines); hunks: -0,0 +1,80；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` added +250/-0 (250 lines); hunks: -0,0 +1,250；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` added +502/-0 (502 lines); hunks: -0,0 +1,502
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` added +80/-0 (80 lines); hunks: -0,0 +1,80
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` added +250/-0 (250 lines); hunks: -0,0 +1,250
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -0,0 +1,502 @@
+export const config = {
+  modelName: "GLM-5.3-Flash",
+  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200"],
+  matchDims: [
+    {
+      id: "strategy",
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -0,0 +1,80 @@
+export const benchmarks = [
+  {
+    match: { hw: "gb300", strategy: "low-latency" },
+    sglang_version: "f13cb6f6a7",
+    latencyPercentile: "Mean",
+    speed: [
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -0,0 +1,250 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` added +502/-0; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` added +80/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` added +250/-0; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/docs.json`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36513 - GLM-5.3-Flash cookbook: FP8 KV + TRT-LLM benchmark cards and Blackwell default

- 链接: https://github.com/sgl-project/sglang/pull/36513
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `f8cc1f9525c3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+84/-4，可读 patch 123 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +66/-0 (66 lines); hunks: -21,6 +21,27 @@ export const benchmarks = [; -67,6 +88,51 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +10/-2 (12 lines); hunks: -239,7 +239,11 @@ sgl-eval run gsm8k \\; -264,7 +268,11 @@ sgl-eval run gsm8k \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +66/-0 (66 lines); hunks: -21,6 +21,27 @@ export const benchmarks = [; -67,6 +88,51 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +10/-2 (12 lines); hunks: -239,7 +239,11 @@ sgl-eval run gsm8k \\; -264,7 +268,11 @@ sgl-eval run gsm8k \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -21,6 +21,27 @@ export const benchmarks = [
+  {
+    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm" },
+    sglang_version: "f13cb6f6a7",
+    latencyPercentile: "Mean",
+    speed: [
+      {
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -239,7 +239,11 @@ sgl-eval run gsm8k \\
-      verificationStatus: (s) => config.isRecommendedSelection(s) ? "verified" : "unverified",
+      verificationStatus: (s) =>
+        config.isRecommendedSelection(s) ||
+        (s.kvDsaPair === "fp8-trtllm" && s.mmTransport === "auto" && s.hicache === "off")
+          ? "verified"
+          : "unverified",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +66/-0; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +10/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/_deployment.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36519 - GLM-5.3-Flash cookbook: default Blackwell recipes to FP8 KV + TRT-LLM DSA

- 链接: https://github.com/sgl-project/sglang/pull/36519
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `e27a7fac772b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+74/-53，可读 patch 335 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +60/-41 (101 lines); hunks: -15,8 +15,9 @@ export const config = {; -26,18 +27,8 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +10/-9 (19 lines); hunks: -12,14 +12,14 @@ export const benchmarks = [; -34,13 +34,13 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-3 (6 lines); hunks: -25,7 +25,7 @@ Choose your hardware, then choose the operating point that mat...; -65,7 +65,7 @@ GLM-5.3-Flash is a natively multimodal Mixture-of-Experts mode...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +60/-41 (101 lines); hunks: -15,8 +15,9 @@ export const config = {; -26,18 +27,8 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +10/-9 (19 lines); hunks: -12,14 +12,14 @@ export const benchmarks = [; -34,13 +34,13 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-3 (6 lines); hunks: -25,7 +25,7 @@ Choose your hardware, then choose the operating point that mat...; -65,7 +65,7 @@ GLM-5.3-Flash is a natively multimodal Mixture-of-Experts mode...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -15,8 +15,9 @@ export const config = {
+    const pairing = ["h100", "h200"].includes(s.hw) ? "bf16-tilelang" : "fp8-trtllm";
-      s.kvDsaPair === "bf16-tilelang" &&
+      s.kvDsaPair === pairing &&
@@ -26,18 +27,8 @@ export const config = {
-      default: "bf16-tilelang",
+      default: "fp8-trtllm",
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -12,14 +12,14 @@ export const benchmarks = [
-        ttft_ms: 589.2,
+        ttft_ms: 599.91,
-        tokens_per_sec_per_gpu: 2277.46,
+        tokens_per_sec_per_gpu: 2266.08,
-      "Measured on 4x GB300 (TP4/EP4) with the final weights (zai-org/GLM-5.3-Flash, c5b82b63e37b) at the rc2 cut (f13cb6f6a7), adaptive MTP 5/1/6 with SGLANG_SIMULATE_ACC_LEN=3 (
+      "Measured on 4x GB300 (TP4/EP4) with the final weights (zai-org/GLM-5.3-Flash, c5b82b63e37b) at the rc2 cut (f13cb6f6a7), adaptive MTP 5/1/6 with SGLANG_SIMULATE_ACC_LEN=3 (
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -25,7 +25,7 @@ Choose your hardware, then choose the operating point that matches your workload
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +60/-41; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +10/-9; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/_deployment.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36544 - GLM-5.3-Flash cookbook: HiCache for LL, fusion-flag drop, EAGLE, default-cell numbers, DCP4 overlay

- 链接: https://github.com/sgl-project/sglang/pull/36544
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `d1f14431fdf0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+102/-53，可读 patch 382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +74/-32 (106 lines); hunks: -1,7 +1,7; -12,18 +12,18 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-19 (41 lines); hunks: -30,7 +30,8 @@ export const config = {; -90,8 +91,6 @@ export const config = {；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2 (8 lines); hunks: -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configu...; -102,10 +102,14 @@ Keep the checkpoint's KDA lower-bound setting unchanged. I...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +74/-32 (106 lines); hunks: -1,7 +1,7; -12,18 +12,18 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-19 (41 lines); hunks: -30,7 +30,8 @@ export const config = {; -90,8 +91,6 @@ export const config = {
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2 (8 lines); hunks: -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configu...; -102,10 +102,14 @@ Keep the checkpoint's KDA lower-bound setting unchanged. I...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -1,7 +1,7 @@
-    sglang_version: "f13cb6f6a7",
+    sglang_version: "d6ab04bdf1",
@@ -12,18 +12,18 @@ export const benchmarks = [
-        ttft_ms: 599.91,
-        tpot_ms: 6.48,
-        tokens_per_sec_per_gpu: 2266.08,
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -30,7 +30,8 @@ export const config = {
-      s.hicache === "off"
+      s.hicache === "off" &&
+      s.dcp === "off"
@@ -90,8 +91,6 @@ export const config = {
-          disabled: (s) => s.strategy === "low-latency",
-          disableReason: "HiCache with MTP speculative decoding crashes at startup in the current build (DSA draft pool lacks full_kv_pool); use it with High Throughput only.",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configuration. Override s
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +74/-32; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-19; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36608 - [AMD] Add GLM-5.3-Flash recipes for MI300X, MI325X, and MI355X

- 链接: https://github.com/sgl-project/sglang/pull/36608
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `0f7b5b8b2a67`, `6c72b49a5796`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+112/-12，可读 patch 223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +90/-7 (97 lines); hunks: -1,21 +1,32; -32,8 +43,8 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +15/-0 (15 lines); hunks: -144,4 +144,19 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +7/-5 (12 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +90/-7 (97 lines); hunks: -1,21 +1,32; -32,8 +43,8 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +15/-0 (15 lines); hunks: -144,4 +144,19 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +7/-5 (12 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -1,21 +1,32 @@
-  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200"],
+  supportedHardware: [
+    "gb300", "h100", "h200", "b200", "b300", "gb200",
+    "mi300x", "mi325x", "mi355x",
+  ],
-        { id: "low-latency", label: "Low Latency", subtitle: "Adaptive MTP 5/1/6" },
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -144,4 +144,19 @@ export const benchmarks = [
+  {
+    match: { hw: "mi300x", strategy: "high-throughput" },
+    sglang_version: "9e692c9216",
+    accuracy: { gsm8k_pct: 97.35 },
+    notes:
+      "Accuracy-only validation on 8x MI300X (gfx942, TP8) with zai-org/GLM-5.3-Flash revision 3f1971b7b5f7a528c9c4ef6212c8785298a8c24a, SGLang PR #36607 head 9e692c9216c3b5e5c443
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +90/-7; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +15/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +7/-5
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36660 - cookbook: fix GLM-5.3-Flash speculative flag, size Hopper memory, record GSM8K

- 链接: https://github.com/sgl-project/sglang/pull/36660
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `636a6f7dbad2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+92/-26，可读 patch 243 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +56/-8 (64 lines); hunks: -134,14 +134,62 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +34/-16 (50 lines); hunks: -277,7 +277,7 @@ sgl-eval run gsm8k \\; -317,20 +317,23 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-2 (4 lines); hunks: -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configu...; -168,7 +168,7 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +56/-8 (64 lines); hunks: -134,14 +134,62 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +34/-16 (50 lines); hunks: -277,7 +277,7 @@ sgl-eval run gsm8k \\; -317,20 +317,23 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-2 (4 lines); hunks: -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configu...; -168,7 +168,7 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -134,14 +134,62 @@ export const benchmarks = [
-  { match: { hw: "h100", strategy: "low-latency" } },
-  { match: { hw: "h100", strategy: "high-throughput" } },
-  { match: { hw: "h200", strategy: "low-latency" } },
-  { match: { hw: "h200", strategy: "high-throughput" } },
-  { match: { hw: "b200", strategy: "low-latency" } },
-  { match: { hw: "b200", strategy: "high-throughput" } },
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -277,7 +277,7 @@ sgl-eval run gsm8k \\
-        "--speculative-algorithm NEXTN",
+        "--speculative-algorithm EAGLE",
@@ -317,20 +317,23 @@ sgl-eval run gsm8k \\
-      verified: false,
-      verificationStatus: (s) => config.isRecommendedSelection(s) ? "in-progress" : "unverified",
+      verified: true,
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -88,7 +88,7 @@ The deployment recipes use the checkpoint's generation configuration. Override s
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +56/-8; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +34/-16; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36719 - [Docs] GLM-5.3-Flash: point at compute-mamba-ratio for the KDA/KV pool split

- 链接: https://github.com/sgl-project/sglang/pull/36719
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；关联提交 `46a544e0a067`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-0，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +4/-0 (4 lines); hunks: -35,6 +35,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +4/-0 (4 lines); hunks: -35,6 +35,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm...
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -35,6 +35,10 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.3-flash-benchmar
+<Note>
+Generated commands leave `--mamba-full-memory-ratio` at its `0.9` default, which is a generic starting point rather than a workload-tuned split: too low starves the KDA state pool
+</Note>
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +4/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36740 - cookbook: add a Speculative card to the GLM-5.3-Flash playground

- 链接: https://github.com/sgl-project/sglang/pull/36740
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `6ccfeb59bcbc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+103/-2，可读 patch 168 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +66/-0 (66 lines); hunks: -267,6 +267,72 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-1 (12 lines); hunks: -41,7 +41,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0...; -96,6 +96,16 @@ Start with **Low Latency** for chat and agent workloads. Adap...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +66/-0 (66 lines); hunks: -267,6 +267,72 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-1 (12 lines); hunks: -41,7 +41,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0...; -96,6 +96,16 @@ Start with **Low Latency** for chat and agent workloads. Adap...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -267,6 +267,72 @@ sgl-eval run gsm8k \\
+    // ----- Card: "Speculative" -----
+    // The Deploy panel only picks speculation through the Strategy dim (Low
+    // Latency = the checkpoint's adaptive MTP head, High Throughput = off).
+    // This card is the finer control, and it adds the one algorithm no cell
+    // ships: DFlash2, whose draft is a separate checkpoint.
+    //
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -41,7 +41,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0.9` default, which
-Use the Playground for lower-level tuning such as attention parallelism, MoE communication, and reasoning or tool parsers. It inherits every selection from the deployment panel an
+Use the Playground for lower-level tuning such as attention parallelism, MoE communication, speculative decoding, and reasoning or tool parsers. It inherits every selection from t
@@ -96,6 +96,16 @@ Start with **Low Latency** for chat and agent workloads. Adaptive MTP changes th
+### Change the speculative algorithm
+The **Speculative** card in the Playground changes the algorithm without leaving the selected strategy:
+- **EAGLE / Adaptive MTP 5-1-6** is exactly what Low Latency serves, so a Low Latency base starts on this chip. Pick it from a High Throughput base to keep that recipe's other set
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +66/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/_playground.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36827 - [Docs] Add GLM-5.3 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/36827
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；关联提交 `395c2258c374`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+1509/-0，可读 patch 1519 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` added +1028/-0 (1028 lines); hunks: -0,0 +1,1028；`docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx` added +221/-0 (221 lines); hunks: -0,0 +1,221；`docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` added +259/-0 (259 lines); hunks: -0,0 +1,259。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3.jsx` added +1028/-0 (1028 lines); hunks: -0,0 +1,1028
  - `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx` added +221/-0 (221 lines); hunks: -0,0 +1,221
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` added +259/-0 (259 lines); hunks: -0,0 +1,259
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3.jsx
@@ -0,0 +1,1028 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+export const config = {
+  modelName: "GLM-5.3",
+  supportedHardware: [
+    "h200", "b200", "gb300", "b300",
diff -- docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx
@@ -0,0 +1,221 @@
+// GLM-5.3 benchmark placeholders, keyed by the same `match` tuple as glm-5.3.jsx cells.
+// Bare match stubs render as pending until speed and accuracy measurements are available.
+export const benchmarks = [
+  // NVIDIA FP8, single node.
+  {
+    match: { hw: "h200",  variant: "default", quant: "fp8", strategy: "low-latency",     nodes: "single" },
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -0,0 +1,259 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` added +1028/-0; `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx` added +221/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` added +259/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/docs.json`, `docs/src/snippets/configs/zai-org/glm-5.3-benchmarks.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36950 - [Docs] Restore the AIME25 label so GLM-5.3 FP8 and BF16 scores render again

- 链接: https://github.com/sgl-project/sglang/pull/36950
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；关联提交 `8a4c517a6007`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-0，可读 patch 23 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +9/-0 (9 lines); hunks: -68,6 +68,14 @@ sgl-eval run gsm8k \\; -79,6 +87,7 @@ sgl-eval run aime26 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +9/-0 (9 lines); hunks: -68,6 +68,14 @@ sgl-eval run gsm8k \\; -79,6 +87,7 @@ sgl-eval run aime26 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3.jsx
@@ -68,6 +68,14 @@ sgl-eval run gsm8k \\
+  --model {{MODEL_NAME}} --api-key <api-key> \\
+  --n-repeats 16 --max-tokens 64000 \\
+  --temperature 1.0 --top-p 0.95 --thinking \\
+  --out-dir /sgl-workspace/logs \\
+  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1`,
+      aime25_pct:
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +9/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36459 - [NPU] Fix evalscope accuracy parsing and add glm5_1 aime26 request timeout

- 链接: https://github.com/sgl-project/sglang/pull/36459
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py`；关联提交 `63b2adbeac38`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+12/-67，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py` modified +1/-1 (2 lines); hunks: -159,7 +159,7。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py` modified +1/-1 (2 lines); hunks: -159,7 +159,7
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py
@@ -159,7 +159,7 @@
-    "router_args": ["--policy", "round_robin"],
+    "router_args": ["--policy", "round_robin", "--request-timeout-secs", 7200],
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py` modified +1/-1
- 验证与风险: diff 自带测试面 `python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py`, `test/registered/npu/accuracy/glm5_1/test_npu_glm5_1_w4a8_1p1d_32p_in64k_out1k_50ms_aime26.py`, `test/registered/npu/accuracy/qwen3_next_80b_a3b_instruct/test_npu_qwen3_next_80b_w8a8_2p_in6k_out1k5_bs16_aime25.py`, `test/registered/npu/performance/kimi_k2_6/test_npu_kimi_k2_6_w4a8_16p_in64k_out1k_100ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37109 - [Docs] Add NVFP4 section to GLM-5.3-Flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/37109
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `442c7c1e2997`, `60548501bb13`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+324/-20，可读 patch 520 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +244/-15 (259 lines); hunks: -21,6 +21,19 @@ export const config = {; -123,6 +136,7 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +80/-4 (84 lines); hunks: -22,7 +22,7 @@ export const benchmarks = [; -43,7 +43,7 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-1 (1 lines); hunks: -184,7 +184,6 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +244/-15 (259 lines); hunks: -21,6 +21,19 @@ export const config = {; -123,6 +136,7 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +80/-4 (84 lines); hunks: -22,7 +22,7 @@ export const benchmarks = [; -43,7 +43,7 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-1 (1 lines); hunks: -184,7 +184,6 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -21,6 +21,19 @@ export const config = {
+    {
+      id: "quant",
+      title: "Quantization",
+      options: [
+        { id: "fp8", label: "FP8" },
+        {
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -22,7 +22,7 @@ export const benchmarks = [
-    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm" },
+    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm", quant: "fp8" },
@@ -43,7 +43,7 @@ export const benchmarks = [
-    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm", dcp: "4" },
+    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm", dcp: "4", quant: "fp8" },
@@ -64,7 +64,7 @@ export const benchmarks = [
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -184,7 +184,6 @@ sglang serve \
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +244/-15; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +80/-4; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37380 - Revert "[AMD] Add GLM-5.3-Flash recipes for MI300X, MI325X, and MI355X (#36608)"

- 链接: https://github.com/sgl-project/sglang/pull/37380
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `6c72b49a5796`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+14/-122，可读 patch 263 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-99 (107 lines); hunks: -1,23 +1,14; -30,16 +21,14 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-15 (15 lines); hunks: -310,19 +310,4 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-8 (14 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-99 (107 lines); hunks: -1,23 +1,14; -30,16 +21,14 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-15 (15 lines); hunks: -310,19 +310,4 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-8 (14 lines); hunks: -1,6 +1,6; -10,7 +10,7 @@ tag: NEW
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -1,23 +1,14 @@
-  supportedHardware: [
-    "gb300", "h100", "h200", "b200", "b300", "gb200",
-    "mi300x", "mi325x", "mi355x",
-  ],
+  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200"],
-        {
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -310,19 +310,4 @@ export const benchmarks = [
-  {
-    match: { hw: "mi300x", strategy: "high-throughput" },
-    sglang_version: "9e692c9216",
-    accuracy: { gsm8k_pct: 97.35 },
-    notes:
-      "Accuracy-only validation on 8x MI300X (gfx942, TP8) with zai-org/GLM-5.3-Flash revision 3f1971b7b5f7a528c9c4ef6212c8785298a8c24a, SGLang PR #36607 head 9e692c9216c3b5e5c443
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-99; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-15; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37392 - [Cookbook] Add the DFlash2 speculative option to GLM-5.3

- 链接: https://github.com/sgl-project/sglang/pull/37392
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；关联提交 `dc1ae02684d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+22/-1，可读 patch 44 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +21/-1 (22 lines); hunks: -169,7 +169,8 @@ sgl-eval run aime25 \\; -184,6 +185,25 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +1/-0 (1 lines); hunks: -103,6 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +21/-1 (22 lines); hunks: -169,7 +169,8 @@ sgl-eval run aime25 \\; -184,6 +185,25 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +1/-0 (1 lines); hunks: -103,6 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3.jsx
@@ -169,7 +169,8 @@ sgl-eval run aime25 \\
-    // DSA indexer topk across draft steps (topk==1 only).
+    // DSA indexer topk across draft steps (topk==1 only). DFlash2 is the one
+    // algorithm no Deploy cell ships: its draft is a separate checkpoint.
@@ -184,6 +185,25 @@ sgl-eval run aime25 \\
+        { id: "dflash", label: "DFlash2 (block diffusion)",
+          // Block-wise draft from a separate checkpoint, not the in-checkpoint
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -103,6 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
+- **DFlash2 (block-diffusion draft).** The **Speculative** card in the [Playground above](#playground) also offers **DFlash2**, which replaces the in-checkpoint MTP layer with the
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +21/-1; `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37412 - [Docs] GLM-5.3-Flash cookbook: add NVFP4 FP8+TRT-LLM benchmark rows (follow-up to #37109)

- 链接: https://github.com/sgl-project/sglang/pull/37412
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `442c7c1e2997`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+95/-11，可读 patch 176 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +91/-3 (94 lines); hunks: -181,6 +181,18 @@ export const benchmarks = [; -196,7 +208,7 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +4/-8 (12 lines); hunks: -451,8 +451,10 @@ sgl-eval run gsm8k \\; -462,7 +464,6 @@ sgl-eval run gsm8k \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +91/-3 (94 lines); hunks: -181,6 +181,18 @@ export const benchmarks = [; -196,7 +208,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +4/-8 (12 lines); hunks: -451,8 +451,10 @@ sgl-eval run gsm8k \\; -462,7 +464,6 @@ sgl-eval run gsm8k \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -181,6 +181,18 @@ export const benchmarks = [
+      {
+        workload: {
+          dataset: "random",
+          isl: 1024,
+          osl: 256,
+          max_concurrency: 1,
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -451,8 +451,10 @@ sgl-eval run gsm8k \\
-    // cell's parallelism (gb200 TP4/EP4, b200/b300 TP8/EP8). Not measured on
-    // this hardware, so every cell here reports unverified.
+    // cell's TP size (gb200 TP4, b200/b300 TP8). Not measured on this
+    // hardware, so every cell here reports unverified. All NVFP4 cells are
+    // TP-only: --ep-size crashes for this checkpoint on the stock image (the
+    // shared-expert NVFP4 weight arrives 1-D under EP).
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +91/-3; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +4/-8
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #35368 - Update GLM-5.2 NVFP4 B200/B300 for AgentX HiCache

- 链接: https://github.com/sgl-project/sglang/pull/35368
- 状态/时间: merged / 2026-09-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `9c70d22721d3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+30/-0，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +30/-0 (30 lines); hunks: -269,3 +269,33 @@ When deploying with PD Disaggregation, the prefill node can...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +30/-0 (30 lines); hunks: -269,3 +269,33 @@ When deploying with PD Disaggregation, the prefill node can...
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -269,3 +269,33 @@ When deploying with PD Disaggregation, the prefill node can choose to enable [La
+### 3.6 Agentic Long-Context with HiCache DRAM Offload (NVFP4, MTP)
+**B300 (TP8):**
+'''bash Command
+python3 -m sglang.launch_server \
+  --model-path nvidia/GLM-5.2-NVFP4 \
+  --trust-remote-code \
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +30/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37576 - [Docs] GLM-5.3-Flash cookbook: drop stale EP caveat, add B300/H100/B200 FP8 speed data

- 链接: https://github.com/sgl-project/sglang/pull/37576
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `3421d4375b31`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+154/-53，可读 patch 397 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +151/-46 (197 lines); hunks: -4,6 +4,18 @@ export const benchmarks = [; -19,13 +31,25 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +3/-7 (10 lines); hunks: -386,10 +386,8 @@ sgl-eval run gsm8k \\; -452,9 +450,7 @@ sgl-eval run gsm8k \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +151/-46 (197 lines); hunks: -4,6 +4,18 @@ export const benchmarks = [; -19,13 +31,25 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +3/-7 (10 lines); hunks: -386,10 +386,8 @@ sgl-eval run gsm8k \\; -452,9 +450,7 @@ sgl-eval run gsm8k \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -4,6 +4,18 @@ export const benchmarks = [
+      {
+        workload: {
+          dataset: "random",
+          isl: 1024,
+          osl: 256,
+          max_concurrency: 1,
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -386,10 +386,8 @@ sgl-eval run gsm8k \\
-    // 4x GB300 on the stock image with both KV/DSA pairings: the speed rows
-    // were measured with BF16 KV + TileLang DSA, while FP8 KV + TRT-LLM DSA
-    // passed smoke, a 200-example GSM8K check, a 600-request soak, and the
-    // TB2.1 run without separate speed measurements.
+    // 4x GB300 and 4x B300 with both KV/DSA pairings; the benchmark rows
+    // carry measured speed for both pairings on the current release image.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +151/-46; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +3/-7
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #36507 - GLM-5.3-Flash support

- 链接: https://github.com/sgl-project/sglang/pull/36507
- 状态/时间: merged / 2026-09-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/glm5_next.py`, `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`；关联提交 `97c6978369ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 103 个文件，+7740/-558，可读 patch 10897 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` added +1630/-0 (1630 lines); hunks: -0,0 +1,1630; symbols: swiglu_clamped, Glm5NextVisionMLP, __init__, forward，涉及 `swiglu_clamped, Glm5NextVisionMLP, __init__`；`python/sglang/srt/configs/glm5_next.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: Glm5NextTextConfig, __init__, is_kda_layer, linear_layer_ids，涉及 `Glm5NextTextConfig, __init__, is_kda_layer`；`python/sglang/srt/models/glm5_next_nextn.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config, __init__，涉及 `Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` added +1630/-0 (1630 lines); hunks: -0,0 +1,1630; symbols: swiglu_clamped, Glm5NextVisionMLP, __init__, forward
  - `python/sglang/srt/configs/glm5_next.py` added +341/-0 (341 lines); hunks: -0,0 +1,341; symbols: Glm5NextTextConfig, __init__, is_kda_layer, linear_layer_ids
  - `python/sglang/srt/models/glm5_next_nextn.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -0,0 +1,1630 @@
+import logging
+from contextlib import nullcontext
+from functools import partial
+from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
+import torch
+from torch import nn
diff -- python/sglang/srt/configs/glm5_next.py
@@ -0,0 +1,341 @@
+from typing import List, Optional, Union
+from transformers.configuration_utils import PretrainedConfig
+from transformers.models.glm_ocr.configuration_glm_ocr import GlmOcrVisionConfig
+from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
+from sglang.srt.runtime_context import get_parallel
+_GLM5_NEXT_TOP_LEVEL_CONFIG_KEYS = (
diff -- python/sglang/srt/models/glm5_next_nextn.py
@@ -0,0 +1,80 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` added +1630/-0; `python/sglang/srt/configs/glm5_next.py` added +341/-0; `python/sglang/srt/models/glm5_next_nextn.py` added +80/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_dsa_indexer.py`, `test/registered/kernels/ops/attention/test_fused_verify_triton_gdn.py`, `test/registered/kernels/test_lean_attention.py`, `test/registered/models_e2e/test_glm53_flash_b200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38621 - [Model] Support GLM-5.3 Flash NVFP4 loading

- 链接: https://github.com/sgl-project/sglang/pull/38621
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_modelopt.py`；关联提交 `96d91ef9266d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+123/-0，可读 patch 145 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_glm5_next_modelopt.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: TestGlm5NextModelOpt, _config, _hf_config, test_checkpoint_exclusions_match_sglang_module_names，涉及 `TestGlm5NextModelOpt, _config, _hf_config`；`python/sglang/srt/models/glm5_next.py` modified +19/-0 (19 lines); hunks: -94,6 +94,7; -1077,6 +1078,13 @@ def forward(; symbols: forward, Glm5NextForConditionalGeneration, shared_experts_fusion_disable_reason，涉及 `forward, Glm5NextForConditionalGeneration, shared_experts_fusion_disable_reason`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_glm5_next_modelopt.py` added +104/-0 (104 lines); hunks: -0,0 +1,104; symbols: TestGlm5NextModelOpt, _config, _hf_config, test_checkpoint_exclusions_match_sglang_module_names
  - `python/sglang/srt/models/glm5_next.py` modified +19/-0 (19 lines); hunks: -94,6 +94,7; -1077,6 +1078,13 @@ def forward(; symbols: forward, Glm5NextForConditionalGeneration, shared_experts_fusion_disable_reason
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_glm5_next_modelopt.py
@@ -0,0 +1,104 @@
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
+from sglang.srt.models import glm5_next
+from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
diff -- python/sglang/srt/models/glm5_next.py
@@ -94,6 +94,7 @@
+from sglang.srt.models.utils import WeightsMapper
@@ -1077,6 +1078,13 @@ def forward(
+    hf_to_sglang_mapper = WeightsMapper(
+        orig_to_new_substr={
+            "model.language_model.": "model.",
+            "model.visual": "visual",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_glm5_next_modelopt.py` added +104/-0
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +19/-0
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_glm5_next_modelopt.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38725 - Relax GSM8K thresholds for the GLM-5.2 DSA-MTP variants

- 链接: https://github.com/sgl-project/sglang/pull/38725
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py`；关联提交 `95a88bfd69d3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+5/-2，可读 patch 28 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py` modified +1/-0 (1 lines); hunks: -24,6 +24,7 @@ class TestGLM52NVFP4DPMTP(; symbols: TestGLM52NVFP4DPMTP，涉及 `TestGLM52NVFP4DPMTP`；`test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-0 (1 lines); hunks: -22,6 +22,7 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP，涉及 `TestGLM52NVFP4TPMTP`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py` modified +1/-0 (1 lines); hunks: -24,6 +24,7 @@ class TestGLM52NVFP4DPMTP(; symbols: TestGLM52NVFP4DPMTP
  - `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-0 (1 lines); hunks: -22,6 +22,7 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py
@@ -24,6 +24,7 @@ class TestGLM52NVFP4DPMTP(
+    gsm8k_accuracy_thres = 0.92
diff -- test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py
@@ -22,6 +22,7 @@ class TestGLM52NVFP4TPMTP(
+    gsm8k_accuracy_thres = 0.92
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py` modified +1/-0; `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +1/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/server_fixtures/dsa_mtp_fixture.py`, `test/registered/e2e/models/test_dsa_glm52_nvfp4_dp_mtp.py`, `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #38522 - Add Opt-In for GLM-5.3 Flash breakable prefill CUDA graphs

- 链接: https://github.com/sgl-project/sglang/pull/38522
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `0084030179bf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+219/-10，可读 patch 429 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +29/-2 (31 lines); hunks: -33,6 +33,7 @@ export const config = {; -68,6 +69,20 @@ export const config = {；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1 (4 lines); hunks: -27,7 +27,9 @@ Choose your hardware, then choose the operating point that mat...；`python/sglang/srt/layers/attention/dsa/kpool_prefill_cuda_graph.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _kpool_indexer_prefill_with_output, _kpool_indexer_prefill_capture_stub，涉及 `_kpool_indexer_prefill_with_output, _kpool_indexer_prefill_capture_stub`；`python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py` modified +45/-0 (45 lines); hunks: -39,6 +39,9; -1356,6 +1359,42 @@ def forward_cuda(; symbols: forward_cuda, _forward_cuda_impl，涉及 `forward_cuda, _forward_cuda_impl`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +29/-2 (31 lines); hunks: -33,6 +33,7 @@ export const config = {; -68,6 +69,20 @@ export const config = {
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1 (4 lines); hunks: -27,7 +27,9 @@ Choose your hardware, then choose the operating point that mat...
  - `python/sglang/srt/layers/attention/dsa/kpool_prefill_cuda_graph.py` added +60/-0 (60 lines); hunks: -0,0 +1,60; symbols: _kpool_indexer_prefill_with_output, _kpool_indexer_prefill_capture_stub
  - `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py` modified +45/-0 (45 lines); hunks: -39,6 +39,9; -1356,6 +1359,42 @@ def forward_cuda(; symbols: forward_cuda, _forward_cuda_impl
  - `python/sglang/srt/layers/radix_linear_attention.py` modified +15/-5 (20 lines); hunks: -171,8 +171,8 @@ def _linear_attention_with_output_impl(; -229,6 +229,16 @@ def unified_linear_attention_with_output(; symbols: _linear_attention_with_output_impl, unified_linear_attention_with_output, _linear_attention_capture_stub
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -33,6 +33,7 @@ export const config = {
+      s.bcg === "off" &&
@@ -68,6 +69,20 @@ export const config = {
+    {
+      id: "bcg",
+      title: "Breakable Cuda Graph",
+      default: "off",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -27,7 +27,9 @@ Choose your hardware, then choose the operating point that matches your workload
-The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, and HiCache tiers. Changing an option t
+The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, Breakable Cuda Graph, and HiCache tiers
+**Breakable Cuda Graph** defaults to **Off**. Select **On** to add `--cuda-graph-backend-prefill breakable` to the generated command. This requires a build that includes [PR #3852
diff -- python/sglang/srt/layers/attention/dsa/kpool_prefill_cuda_graph.py
@@ -0,0 +1,60 @@
+"""Breakable prefill bridge for the request-dependent pooled-key indexer."""
+import torch
+from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +29/-2; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1
  - runtime: `python/sglang/srt/layers/attention/dsa/kpool_prefill_cuda_graph.py` added +60/-0; `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py` modified +45/-0; `python/sglang/srt/layers/radix_linear_attention.py` modified +15/-5; `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` modified +12/-1; `python/sglang/srt/configs/model_config.py` modified +2/-1; `python/sglang/srt/arg_groups/cuda_graph_hook.py` modified +47/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/cuda_graph_hook.py`, `python/sglang/srt/arg_groups/pipeline.py`, `python/sglang/srt/configs/model_config.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38775 - [NPU] Set DEEPEP_HYBRID_DEPLOYMENT for new DeepEP tests; switch glm5_2 to w8a8; tune nightly timeouts

- 链接: https://github.com/sgl-project/sglang/pull/38775
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py`, `test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py`；关联提交 `92dffebe16f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+37/-31，可读 patch 179 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py` renamed +13/-13 (26 lines); hunks: -6,7 +6,7; -17,7 +17,7; symbols: TestNPUGLM_5_2_W4A8_16P_GPQA, TestNPUGLM_5_2_W8A8_16P_GPQA, test_npu_glm_5_2_w4a8_16p_gpqa, test_npu_glm_5_2_w8a8_16p_gpqa，涉及 `TestNPUGLM_5_2_W4A8_16P_GPQA, TestNPUGLM_5_2_W8A8_16P_GPQA, test_npu_glm_5_2_w4a8_16p_gpqa`；`test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py` modified +1/-0 (1 lines); hunks: -19,6 +19,7。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py` renamed +13/-13 (26 lines); hunks: -6,7 +6,7; -17,7 +17,7; symbols: TestNPUGLM_5_2_W4A8_16P_GPQA, TestNPUGLM_5_2_W8A8_16P_GPQA, test_npu_glm_5_2_w4a8_16p_gpqa, test_npu_glm_5_2_w8a8_16p_gpqa
  - `test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py` modified +1/-0 (1 lines); hunks: -19,6 +19,7
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py
@@ -6,7 +6,7 @@
-    GLM_5_2_W4A8_MODEL_PATH,
+    GLM_5_2_W8A8_MODEL_PATH,
@@ -17,7 +17,7 @@
-GLM_5_2_W4A8_16P_TWO_NODE_ENVS = {
+GLM_5_2_W8A8_16P_TWO_NODE_ENVS = {
@@ -34,7 +34,7 @@
diff -- test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py
@@ -19,6 +19,7 @@
+    "DEEPEP_HYBRID_DEPLOYMENT": "1",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py` renamed +13/-13; `test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py` modified +1/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/ascend/e2e/test_npu_performance_utils.py`, `test/registered/npu/accuracy/glm5_2/test_npu_glm_5_2_w8a8_16p_gpqa.py`, `test/registered/npu/accuracy/glm5_top64_pruned/test_npu_glm5_top64_pruned_bf16_8p_gsm8k.py`, `test/registered/npu/accuracy/kimi_k2_6/test_npu_kimi_k2_6_w4a8_16p_in64k_out1k_100ms_aime25.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39106 - [AMD] Use the triton DSA backend for GLM-5.2 MXFP4 on MI355X

- 链接: https://github.com/sgl-project/sglang/pull/39106
- 状态/时间: merged / 2026-09-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `d7c284b894e9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+12/-9，可读 patch 63 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +11/-8 (19 lines); hunks: -1011,6 +1011,9 @@ sgl-eval run aime25 \\; -1021,8 +1024,8 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -118,7 +118,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +11/-8 (19 lines); hunks: -1011,6 +1011,9 @@ sgl-eval run aime25 \\; -1021,8 +1024,8 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -118,7 +118,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -1011,6 +1011,9 @@ sgl-eval run aime25 \\
+    // DSA backend: triton (SGLang's ROCm default). At TP4 this shape hits the
+    // gfx950 FP8 sparse-MLA tuning; the TP8 FP8/BF16 cells above stay on
+    // tilelang, where their published numbers were measured.
@@ -1021,8 +1024,8 @@ sgl-eval run aime25 \\
-        "--dsa-prefill-backend tilelang",
-        "--dsa-decode-backend tilelang",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -118,7 +118,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MI355X MXFP4 (gfx950-only).** AMD publishes a Quark-quantized **`amd/GLM-5.2-MXFP4`** build for MI355X. It needs `--trust-remote-code` (Quark's custom quant config) and runs a
+- **MI355X MXFP4 (gfx950-only).** AMD publishes a Quark-quantized **`amd/GLM-5.2-MXFP4`** build for MI355X. It needs `--trust-remote-code` (Quark's custom quant config) and runs a
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +11/-8; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39213 - [Docs] GLM-5.3-Flash cookbook: fixed MTP 5/1/6, EP1 + flashinfer_trtllm on Blackwell

- 链接: https://github.com/sgl-project/sglang/pull/39213
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `b5a2aebc7ecc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+111/-73，可读 patch 584 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +71/-13 (84 lines); hunks: -1,4 +1,5; -35,37 +36,86 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +32/-51 (83 lines); hunks: -8,7 +8,7 @@ export const config = {; -130,9 +130,9 @@ export const config = {；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +8/-9 (17 lines); hunks: -22,7 +22,7 @@ The deployment panel can render a complete `docker run` comman...; -94,15 +94,15 @@ The deployment recipes use the checkpoint's generation confi...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +71/-13 (84 lines); hunks: -1,4 +1,5; -35,37 +36,86 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +32/-51 (83 lines); hunks: -8,7 +8,7 @@ export const config = {; -130,9 +130,9 @@ export const config = {
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +8/-9 (17 lines); hunks: -22,7 +22,7 @@ The deployment panel can render a complete `docker run` comman...; -94,15 +94,15 @@ The deployment recipes use the checkpoint's generation confi...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -1,4 +1,5 @@
+  // TODO: speed measured on the earlier TP4/EP4 deep_gemm command with adaptive MTP; re-measure on the current recipe.
@@ -35,37 +36,86 @@ export const benchmarks = [
-    sglang_version: "d6ab04bdf1",
+    sglang_version: "b3dc0388ed",
-          isl: 1024,
-          osl: 256,
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -8,7 +8,7 @@ export const config = {
-        { id: "low-latency", label: "Low Latency", subtitle: "Adaptive MTP 5/1/6" },
+        { id: "low-latency", label: "Low Latency", subtitle: "MTP 5/1/6" },
@@ -130,9 +130,9 @@ export const config = {
-          disableReason: "DCP is validated only on 4x GB300 TP4/EP4 for now.",
+          disableReason: "DCP is validated only on 4x GB300 for now.",
-          hints: ["Measured on 4x GB300 with both KV/DSA pairings, adaptive MTP 5/1/6, full decode graph."],
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -22,7 +22,7 @@ The deployment panel can render a complete `docker run` command for the selected
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +71/-13; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +32/-51; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +8/-9
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39230 - [AMD] Document GLM-5.2 MXFP4 recipe update on MI355X

- 链接: https://github.com/sgl-project/sglang/pull/39230
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `288627e4006a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+23/-12，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +22/-11 (33 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -178,8 +178,12 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +22/-11 (33 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -178,8 +178,12 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,7 +97,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.16-rocm720-mi35x-20260728",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260910",
@@ -178,8 +178,12 @@ sgl-eval run aime25 \\
-          disable: { hw: ["mi355x", "mi325x", "mi300x"] },
-          disableReason: "MTP/EAGLE speculative decoding is not yet validated on AMD ROCm (MI300X/MI325X/MI355X): the gfx950 spec-decode draft kernel is not yet validated and at -
+          disable: [
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding** is disabled for AMD in the Deploy panel. The block-FP8 accuracy bug that previously degraded it is now fixed (see note above), but MTP on gf
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260910`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +22/-11; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39406 - [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260916

- 链接: https://github.com/sgl-project/sglang/pull/39406
- 状态/时间: merged / 2026-09-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `242d8a70c05b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+7/-7，可读 patch 60 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6 (12 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1019,7 +1019,7 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6 (12 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1019,7 +1019,7 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,7 +97,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260910",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260913",
@@ -1019,7 +1019,7 @@ sgl-eval run aime25 \\
-      env: [],
+      env: ["SGLANG_OPT_USE_TOPK_V2=true"],
@@ -1042,7 +1042,7 @@ sgl-eval run aime25 \\
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260910`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260913`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39720 - [Fix] Fix GLM5 mHC PP forward

- 链接: https://github.com/sgl-project/sglang/pull/39720
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `9c8d4641ff64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-1，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +4/-1 (5 lines); hunks: -981,7 +981,8 @@ def forward(; -1059,6 +1060,8 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +4/-1 (5 lines); hunks: -981,7 +981,8 @@ def forward(; -1059,6 +1060,8 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -981,7 +981,8 @@ def forward(
-            residual = pp_proxy_tensors["residual"]
+            # mHC carries its residual streams in hidden_states across PP stages.
+            residual = None if self.config.mhc else pp_proxy_tensors["residual"]
@@ -1059,6 +1060,8 @@ def forward(
+            if self.config.mhc:
+                return PPProxyTensors({"hidden_states": hidden_states})
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40036 - [Docs] GLM-5.3-Flash cookbook: temporarily remove the DCP option

- 链接: https://github.com/sgl-project/sglang/pull/40036
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `b98a2d1096f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+6/-74，可读 patch 136 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-44 (44 lines); hunks: -115,50 +115,6 @@ export const benchmarks = [；`docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-26 (32 lines); hunks: -33,8 +33,7 @@ export const config = {; -120,22 +119,6 @@ export const config = {；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-4 (4 lines); hunks: -120,10 +120,6 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-44 (44 lines); hunks: -115,50 +115,6 @@ export const benchmarks = [
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-26 (32 lines); hunks: -33,8 +33,7 @@ export const config = {; -120,22 +119,6 @@ export const config = {
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-4 (4 lines); hunks: -120,10 +120,6 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -115,50 +115,6 @@ export const benchmarks = [
-  // TODO: speed measured on the earlier TP4/EP4 deep_gemm command with adaptive MTP; re-measure on the current recipe.
-  {
-    match: { hw: "gb300", strategy: "low-latency", kvDsaPair: "fp8-trtllm", dcp: "4", quant: "fp8" },
-    sglang_version: "d6ab04bdf1",
-    latencyPercentile: "Mean",
-    speed: [
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -33,8 +33,7 @@ export const config = {
-      s.bcg === "off" &&
-      s.dcp === "off"
+      s.bcg === "off"
@@ -120,22 +119,6 @@ export const config = {
-    {
-      id: "dcp",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -120,10 +120,6 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In particular, do not o
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +0/-44; `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-26; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #40148 - [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260916, use HIP Top-K

- 链接: https://github.com/sgl-project/sglang/pull/40148
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `45938a24ae41`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-6，可读 patch 54 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +5/-5 (10 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1019,7 +1019,7 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +5/-5 (10 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1019,7 +1019,7 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,7 +97,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260913",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260916",
@@ -1019,7 +1019,7 @@ sgl-eval run aime25 \\
-      env: ["SGLANG_OPT_USE_TOPK_V2=true"],
+      env: [],
@@ -1042,7 +1042,7 @@ sgl-eval run aime25 \\
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260913`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260916`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +5/-5; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39200 - [Perf] Fuse the glm5_next mHC attn->MLP boundary

- 链接: https://github.com/sgl-project/sglang/pull/39200
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `2fa6b94e3440`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+162/-3，可读 patch 256 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +61/-1 (62 lines); hunks: -75,6 +75,10; -117,6 +121,15; symbols: swiglu_clamped, __init__, _hc_pre, hc_ffn_pre，涉及 `swiglu_clamped, __init__, _hc_pre`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +61/-1 (62 lines); hunks: -75,6 +75,10; -117,6 +121,15; symbols: swiglu_clamped, __init__, _hc_pre, hc_ffn_pre
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -75,6 +75,10 @@
+from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
+    apply_mhc_post_pre_boundary,
+    is_cross_layer_mhc_fusion_enabled,
+)
@@ -117,6 +121,15 @@
+# Matches DeepSeek-V4's _MHC_POST_MULT_VALUE; the fused and unfused boundaries
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +61/-1
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/layernorm/test_mhc_kernels.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39688 - Fuse GLM-5.3-Flash KDA projections and prefill metadata

- 链接: https://github.com/sgl-project/sglang/pull/39688
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_bfg_fusion.py`；关联提交 `c8eb54c41da1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1027/-87，可读 patch 1507 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +149/-62 (211 lines); hunks: -36,6 +36,7; -49,6 +50,7; symbols: __init__, Glm5NextLinearAttention, _can_fuse_proj，涉及 `__init__, Glm5NextLinearAttention, _can_fuse_proj`；`test/registered/unit/models/test_glm5_next_bfg_fusion.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: MockQuantizedLinearMethod, apply, MockFp8Config, __init__，涉及 `MockQuantizedLinearMethod, apply, MockFp8Config`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +149/-62 (211 lines); hunks: -36,6 +36,7; -49,6 +50,7; symbols: __init__, Glm5NextLinearAttention, _can_fuse_proj
  - `test/registered/unit/models/test_glm5_next_bfg_fusion.py` added +182/-0 (182 lines); hunks: -0,0 +1,182; symbols: MockQuantizedLinearMethod, apply, MockFp8Config, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -36,6 +36,7 @@
+    LinearBase,
@@ -49,6 +50,7 @@
+from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
@@ -99,7 +101,13 @@
-from sglang.srt.runtime_context import get_forward, get_mm, get_parallel, get_spec
+from sglang.srt.runtime_context import (
diff -- test/registered/unit/models/test_glm5_next_bfg_fusion.py
@@ -0,0 +1,182 @@
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+import torch.nn.functional as F
+from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +149/-62
  - tests: `test/registered/unit/models/test_glm5_next_bfg_fusion.py` added +182/-0
- 验证与风险: diff 自带测试面 `test/registered/kernel/attention/test_kda_gate_beta_cumsum.py`, `test/registered/unit/layers/test_mamba2_track_ssm_indices.py`, `test/registered/unit/layers/test_mamba_prefill_track_metadata.py`, `test/registered/unit/models/test_glm5_next_bfg_fusion.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40570 - [AMD] Enable HiCache for GLM-5.2 MI355X throughput recipe

- 链接: https://github.com/sgl-project/sglang/pull/40570
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `66f19f5c468f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+5/-3，可读 patch 36 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-2 (6 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1011,7 +1011,7 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-2 (6 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\; -1011,7 +1011,7 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,7 +97,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260916",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260920",
@@ -1011,7 +1011,7 @@ sgl-eval run aime25 \\
-    // newer image (v0.5.19, see dockerImages["mi355x|mxfp4"]) than the FP8/BF16
+    // newer image (v0.5.20, see dockerImages["mi355x|mxfp4"]) than the FP8/BF16
@@ -1075,6 +1075,8 @@ sgl-eval run aime25 \\
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260916`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260920`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-2; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38546 - [AMD] [GLM-5.3-Flash Day 0] Enable FP8 and Quark MXFP4 MoE on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/38546
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py`；关联提交 `b44e2486824e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+756/-15，可读 patch 994 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +17/-3 (20 lines); hunks: -1233,11 +1233,13 @@ def forward(; -1570,6 +1572,14 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: forward, Glm5NextForConditionalGeneration, load_weights, maybe_map_fp8_block_scale_name，涉及 `forward, Glm5NextForConditionalGeneration, load_weights`；`test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` added +397/-0 (397 lines); hunks: -0,0 +1,397; symbols: TestGLM53FlashQuarkMoE, setUpClass, _make_mxfp4_bank, _quantize_fp8_weight，涉及 `TestGLM53FlashQuarkMoE, setUpClass, _make_mxfp4_bank`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +17/-3 (20 lines); hunks: -1233,11 +1233,13 @@ def forward(; -1570,6 +1572,14 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: forward, Glm5NextForConditionalGeneration, load_weights, maybe_map_fp8_block_scale_name
  - `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` added +397/-0 (397 lines); hunks: -0,0 +1,397; symbols: TestGLM53FlashQuarkMoE, setUpClass, _make_mxfp4_bank, _quantize_fp8_weight
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -1233,11 +1233,13 @@ def forward(
-            "model.language_model.": "model.",
-        }
+        },
+        orig_to_new_prefix={
+            "model.language_model.": "model.",
+        },
diff -- test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py
@@ -0,0 +1,397 @@
+"""Isolated gfx950 numerical tests for GLM-5.3-Flash Quark MoE."""
+import unittest
+from types import SimpleNamespace
+import torch
+import torch.nn.functional as F
+from aiter.ops.flydsl.moe_common import GateMode
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +17/-3
  - tests: `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` added +397/-0
- 验证与风险: diff 自带测试面 `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py`, `test/registered/unit/layers/quantization/test_fp8_moe_runner_ownership.py`, `test/registered/unit/layers/quantization/test_quark_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39779 - [AMD] [GLM-5.3-Flash Day 0] Load the MXFP4 MTP draft layer

- 链接: https://github.com/sgl-project/sglang/pull/39779
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next_nextn.py`, `test/registered/unit/models/test_glm5_next_modelopt.py`；关联提交 `c19dc43cc732`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+147/-4，可读 patch 193 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_glm5_next_modelopt.py` modified +18/-0 (18 lines); hunks: -5,6 +5,7; -99,6 +100,23 @@ def test_radixark_uniform_fp4_shared_experts_keep_fusion(self):; symbols: test_radixark_uniform_fp4_shared_experts_keep_fusion, test_nextn_mapper_routes_checkpoint_names_to_runtime_modules，涉及 `test_radixark_uniform_fp4_shared_experts_keep_fusion, test_nextn_mapper_routes_checkpoint_names_to_runtime_modules`；`python/sglang/srt/models/glm5_next_nextn.py` modified +12/-4 (16 lines); hunks: -25,10 +25,18 @@ class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCau...; symbols: Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config，涉及 `Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_glm5_next_modelopt.py` modified +18/-0 (18 lines); hunks: -5,6 +5,7; -99,6 +100,23 @@ def test_radixark_uniform_fp4_shared_experts_keep_fusion(self):; symbols: test_radixark_uniform_fp4_shared_experts_keep_fusion, test_nextn_mapper_routes_checkpoint_names_to_runtime_modules
  - `python/sglang/srt/models/glm5_next_nextn.py` modified +12/-4 (16 lines); hunks: -25,10 +25,18 @@ class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCau...; symbols: Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, _resolve_nextn_quant_config
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_glm5_next_modelopt.py
@@ -5,6 +5,7 @@
+from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
@@ -99,6 +100,23 @@ def test_radixark_uniform_fp4_shared_experts_keep_fusion(self):
+    def test_nextn_mapper_routes_checkpoint_names_to_runtime_modules(self):
+        """Draft quant lookups miss unless checkpoint names reach NextN module paths."""
+        mapper = Glm5NextForConditionalGenerationNextN.get_hf_to_sglang_mapper(
+            self._hf_config()
diff -- python/sglang/srt/models/glm5_next_nextn.py
@@ -25,10 +25,18 @@ class Glm5NextForConditionalGenerationNextN(DeepseekV3ForCausalLMNextN):
-        return WeightsMapper(
-            orig_to_new_substr={
-                f"model.layers.{text_config.num_hidden_layers}": "model.decoder",
-            },
+        n = text_config.num_hidden_layers
+        # lookups arrive as checkpoint and normalized names, so every rule has both forms
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_glm5_next_modelopt.py` modified +18/-0
  - runtime: `python/sglang/srt/models/glm5_next_nextn.py` modified +12/-4
- 验证与风险: diff 自带测试面 `test/registered/unit/layers/quantization/test_quark_config.py`, `test/registered/unit/models/test_glm5_next_modelopt.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40497 - [Docs] GLM-5.3/5.3-Flash cookbooks: enable reasoning/tool-call parsers by default via auto

- 链接: https://github.com/sgl-project/sglang/pull/40497
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；关联提交 `a0781f271462`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+83/-74，可读 patch 409 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +38/-56 (94 lines); hunks: -119,6 +119,32 @@ export const config = {; -174,15 +200,16 @@ sgl-eval run gsm8k \\；`docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +36/-9 (45 lines); hunks: -96,15 +96,45 @@ sgl-eval run aime25 \\; -162,8 +192,8 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +5/-5 (10 lines); hunks: -10,10 +10,10 @@ tag: NEW; -104,7 +104,7 @@ The **Speculative** card in the Playground changes the algor...；`docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +4/-4 (8 lines); hunks: -103,7 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -117,7 +117,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +38/-56 (94 lines); hunks: -119,6 +119,32 @@ export const config = {; -174,15 +200,16 @@ sgl-eval run gsm8k \\
  - `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +36/-9 (45 lines); hunks: -96,15 +96,45 @@ sgl-eval run aime25 \\; -162,8 +192,8 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +5/-5 (10 lines); hunks: -10,10 +10,10 @@ tag: NEW; -104,7 +104,7 @@ The **Speculative** card in the Playground changes the algor...
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +4/-4 (8 lines); hunks: -103,7 +103,7 @@ import { Playground } from "/src/snippets/_playground.jsx";; -117,7 +117,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -119,6 +119,32 @@ export const config = {
+    // Parser flags live in one overlay dim so every generated command gets
+    // them without per-cell duplication; the Parsers card toggles derive
+    // on/off from the composed flags. `auto` needs the GLM-5.3 template
+    // detection (v0.5.20+).
+    {
+      id: "parsers",
diff -- docs/src/snippets/configs/zai-org/glm-5.3.jsx
@@ -96,15 +96,45 @@ sgl-eval run aime25 \\
-    mi355x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm720-mi35x-20260618",
-    mi325x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm700-mi30x-20260616",
-    mi300x: "lmsysorg/sglang-rocm:v0.5.13.post1-rocm700-mi30x-20260616",
+    // >= v0.5.20 so `--*-parser auto` detects GLM-5.3 (#38297); the rocm700
+    // line stopped at v0.5.19, so mi30x moves to the rocm720 build.
+    mi355x: "lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260920",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -10,10 +10,10 @@ tag: NEW
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +38/-56; `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +36/-9; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +5/-5; `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +4/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #40466 - [deepep_v2] support GLM-5.3-Flash (Glm5NextForConditionalGeneration)

- 链接: https://github.com/sgl-project/sglang/pull/40466
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `28be39f72e7d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-1，可读 patch 21 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +5/-1 (6 lines); hunks: -1093,7 +1093,11 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +5/-1 (6 lines); hunks: -1093,7 +1093,11 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -1093,7 +1093,11 @@ def __init__(
-        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mooncake():
+        if (
+            get_moe_a2a_backend().is_deepep()
+            or get_moe_a2a_backend().is_mooncake()
+            or get_moe_a2a_backend().is_deepep_v2()
+        ):
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +5/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/moe_model_registry.py`, `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40862 - [CI] Update GLM-5.3-Flash H200/B200 test args

- 链接: https://github.com/sgl-project/sglang/pull/40862
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_glm53_flash_b200.py`, `test/registered/e2e/models/test_glm53_flash_h200.py`；关联提交 `86cb4a0f9796`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-18，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +5/-10 (15 lines); hunks: -1,7 +1,7; -29,20 +29,18; symbols: TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput，涉及 `TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput`；`test/registered/e2e/models/test_glm53_flash_h200.py` modified +3/-8 (11 lines); hunks: -1,6 +1,6; -28,8 +28,6; symbols: TestGLM53FlashH200LowLatency, TestGLM53FlashH200HighThroughput，涉及 `TestGLM53FlashH200LowLatency, TestGLM53FlashH200HighThroughput`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_glm53_flash_b200.py` modified +5/-10 (15 lines); hunks: -1,7 +1,7; -29,20 +29,18; symbols: TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput
  - `test/registered/e2e/models/test_glm53_flash_h200.py` modified +3/-8 (11 lines); hunks: -1,6 +1,6; -28,8 +28,6; symbols: TestGLM53FlashH200LowLatency, TestGLM53FlashH200HighThroughput
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_glm53_flash_b200.py
@@ -1,7 +1,7 @@
-Runs the Low Latency, DFlash2, and High Throughput TP4/EP4 recipes on four
-B200 GPUs. All recipes must retain GSM8K accuracy; the Low Latency recipe also
+Runs the Low Latency, DFlash2, and High Throughput TP4 recipes on four B200
+GPUs. All recipes must retain GSM8K accuracy; the Low Latency recipe also
@@ -29,20 +29,18 @@
-    "--ep-size",
diff -- test/registered/e2e/models/test_glm53_flash_h200.py
@@ -1,6 +1,6 @@
-Runs the Low Latency and High Throughput TP8/EP8 recipes on eight H200 GPUs.
+Runs the Low Latency and High Throughput TP8 recipes on eight H200 GPUs.
@@ -28,8 +28,6 @@
-    "--ep-size",
-    "8",
@@ -39,9 +37,9 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +5/-10; `test/registered/e2e/models/test_glm53_flash_h200.py` modified +3/-8
- 验证与风险: diff 自带测试面 `test/registered/e2e/models/test_glm53_flash_b200.py`, `test/registered/e2e/models/test_glm53_flash_h200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #39816 - Refactor the Cute-DSL AR fusion to support DeepseekV2 archs (GLM-5.3, etc.)

- 链接: https://github.com/sgl-project/sglang/pull/39816
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py`；关联提交 `3177d10ca6f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1327/-855，可读 patch 2658 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +2/-0 (2 lines); hunks: -28,6 +28,8 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP，涉及 `TestGLM52NVFP4TPMTP`；`python/sglang/srt/layers/moe/cutedsl_ar_fusion.py` added +478/-0 (478 lines); hunks: -0,0 +1,478; symbols: _fused_norm_gamma, _is_supported_forward_mode, _resolve_max_m, MoeFinalizeHandoff，涉及 `_fused_norm_gamma, _is_supported_forward_mode, _resolve_max_m`；`python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py` modified +298/-149 (447 lines); hunks: -3,9 +3,7; -20,8 +18,7; symbols: _import_kernel_backend, _ht_shard_split, _ht_reduction_warp_order, _ht_shard_major_is_legal，涉及 `_import_kernel_backend, _ht_shard_split, _ht_reduction_warp_order`；`python/sglang/srt/layers/moe/qwen35_flashinfer_fusion.py` removed +0/-350 (350 lines); hunks: -1,350 +0,0; symbols: is_supported_forward_mode, resolve_max_m, Qwen35MoeFinalizeHandoff, from_flashinfer，涉及 `is_supported_forward_mode, resolve_max_m, Qwen35MoeFinalizeHandoff`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +2/-0 (2 lines); hunks: -28,6 +28,8 @@ class TestGLM52NVFP4TPMTP(; symbols: TestGLM52NVFP4TPMTP
  - `python/sglang/srt/layers/moe/cutedsl_ar_fusion.py` added +478/-0 (478 lines); hunks: -0,0 +1,478; symbols: _fused_norm_gamma, _is_supported_forward_mode, _resolve_max_m, MoeFinalizeHandoff
  - `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py` modified +298/-149 (447 lines); hunks: -3,9 +3,7; -20,8 +18,7; symbols: _import_kernel_backend, _ht_shard_split, _ht_reduction_warp_order, _ht_shard_major_is_legal
  - `python/sglang/srt/layers/moe/qwen35_flashinfer_fusion.py` removed +0/-350 (350 lines); hunks: -1,350 +0,0; symbols: is_supported_forward_mode, resolve_max_m, Qwen35MoeFinalizeHandoff, from_flashinfer
  - `python/sglang/srt/models/qwen3_5.py` modified +28/-90 (118 lines); hunks: -47,6 +47,7; -172,10 +173,7 @@ def _disable_shared_experts_fusion() -> bool:; symbols: _disable_shared_experts_fusion, _maybe_enable_silu_fp4_quant_fusion, _use_mnnvl_cutedsl_fusion, _layer_communicator_class
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py
@@ -28,6 +28,8 @@ class TestGLM52NVFP4TPMTP(
+        "--flashinfer-allreduce-fusion-backend",
+        "cutedsl",
diff -- python/sglang/srt/layers/moe/cutedsl_ar_fusion.py
@@ -0,0 +1,478 @@
+"""FlashInfer MNNVL CuTe DSL AllReduce fusion, shared across architectures.
+Two patterns share one workspace, both consumed at the next layer's input
+RMSNorm: AR + residual + RMSNorm, and the same with the MoE finalize and the
+shared-expert add folded in when the runner hands back a MoeFinalizeHandoff.
+"""
+from __future__ import annotations
diff -- python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py
@@ -3,9 +3,7 @@
-import threading
-from dataclasses import dataclass, replace
-from functools import lru_cache
+from dataclasses import replace
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py` modified +2/-0
  - runtime: `python/sglang/srt/layers/moe/cutedsl_ar_fusion.py` added +478/-0; `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py` modified +298/-149; `python/sglang/srt/layers/moe/qwen35_flashinfer_fusion.py` removed +0/-350; `python/sglang/srt/models/qwen3_5.py` modified +28/-90; `python/sglang/srt/models/deepseek_v2.py` modified +66/-5; `python/sglang/srt/layers/communicator.py` modified +32/-3
- 验证与风险: diff 自带测试面 `test/registered/e2e/models/test_dsa_glm52_nvfp4_tp_mtp.py`, `test/registered/unit/layers/moe/test_cutedsl_ar_fusion.py`, `test/registered/unit/layers/moe/test_qwen35_flashinfer_fusion.py`, `test/registered/unit/layers/test_communicator_ffn_exit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41109 - [AMD] GLM-5.2 MI355X MXFP4: bump image to 20260923 daily

- 链接: https://github.com/sgl-project/sglang/pull/41109
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `6a14b801417a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -97,7 +97,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260920",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260923",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41198 - [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit

- 链接: https://github.com/sgl-project/sglang/pull/41198
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `b7f6d04a9af1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+50/-219，可读 patch 402 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +4/-29 (33 lines); hunks: -28,7 +28,6; -109,7 +108,6; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +4/-29 (33 lines); hunks: -28,7 +28,6; -109,7 +108,6; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -28,7 +28,6 @@
-    UnreducedOutput,
@@ -109,7 +108,6 @@
-    get_forward,
@@ -953,16 +951,6 @@ def forward(
-        should_allreduce_fusion = (
-            self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +4/-29
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_step3p5_dense_reduce_scatter.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41207 - [CI] Move GLM-5.2 layer-split test to extra-b-test-8-gpu-b300

- 链接: https://github.com/sgl-project/sglang/pull/41207
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py`；关联提交 `3fc7a669bfe3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py` modified +1/-1 (2 lines); hunks: -20,7 +20,7。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py` modified +1/-1 (2 lines); hunks: -20,7 +20,7
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py
@@ -20,7 +20,7 @@
-register_cuda_ci(est_time=898, stage="base-c", runner_config="8-gpu-b300")
+register_cuda_ci(est_time=898, stage="extra-b", runner_config="8-gpu-b300")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/e2e/models/test_dsa_glm52_pd_mtp_cp_layersplit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #36903 - [AMD] Add GLM-5.3-Flash MI35x nightly test

- 链接: https://github.com/sgl-project/sglang/pull/36903
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py`；关联提交 `25de80780a9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+178/-25，可读 patch 256 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: TestGLM53FlashEvalMI35x, test_glm_53_flash，涉及 `TestGLM53FlashEvalMI35x, test_glm_53_flash`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py` added +165/-0 (165 lines); hunks: -0,0 +1,165; symbols: TestGLM53FlashEvalMI35x, test_glm_53_flash
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py
@@ -0,0 +1,165 @@
+"""MI35x GLM-5.3-Flash GSM8K Accuracy Evaluation Test (8-GPU)
+Tests zai-org/GLM-5.3-Flash on MI35x (gfx950) with the AMD FP8 recipe from the
+GLM-5.3-Flash cookbook refresh (#36712): TP8 + EP8, BF16 KV cache, TileLang DSA
+prefill+decode, Triton linear attention, AITER MoE runner, SGLANG_USE_AITER=1,
+full decode graphs at batch sizes 1 and 32.
+GLM-5.3-Flash is the first GLM checkpoint whose 45 text layers mix three
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py` added +165/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi35x/test_glm53_flash_eval_mi35x.py`, `test/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41161 - [AMD] [GLM5] Fuse shared expert into AITER MoE on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/41161
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py`；关联提交 `fa443412c558`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+556/-14，可读 patch 645 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +70/-9 (79 lines); hunks: -53,6 +53,7; -1338,6 +1339,8 @@ def shared_experts_fusion_disable_reason(cls, hf_config, q...; symbols: shared_experts_fusion_disable_reason, determine_num_fused_shared_experts，涉及 `shared_experts_fusion_disable_reason, determine_num_fused_shared_experts`；`test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: TestGlm53SharedExpertFusion, _quantize_weight, _make_weights, _fmoe，涉及 `TestGlm53SharedExpertFusion, _quantize_weight, _make_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +70/-9 (79 lines); hunks: -53,6 +53,7; -1338,6 +1339,8 @@ def shared_experts_fusion_disable_reason(cls, hf_config, q...; symbols: shared_experts_fusion_disable_reason, determine_num_fused_shared_experts
  - `test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py` added +265/-0 (265 lines); hunks: -0,0 +1,265; symbols: TestGlm53SharedExpertFusion, _quantize_weight, _make_weights, _fmoe
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -53,6 +53,7 @@
+from sglang.srt.layers.quantization.utils import is_layer_skipped
@@ -1338,6 +1339,8 @@ def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
+        if getattr(text_config, "n_shared_experts", None) != 1:
+            return "Shared experts fusion requires exactly one shared expert."
@@ -1349,20 +1352,78 @@ def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
-        if not _is_cuda:
diff -- test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py
@@ -0,0 +1,265 @@
+"""gfx950 component checks for GLM-5.3 shared-expert AITER fusion."""
+import unittest
+import aiter
+import torch
+import torch.nn.functional as F
+from aiter import dtypes, pertoken_quant
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +70/-9
  - tests: `test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py` added +265/-0
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/moe/test_glm53_shared_expert_fusion.py`, `test/registered/unit/layers/moe/test_fused_shared_expert_scaling.py`, `test/registered/unit/models/test_shared_experts_fusion_gates.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41597 - [Docs][AMD] Update GLM-5.2 MI355X daily image

- 链接: https://github.com/sgl-project/sglang/pull/41597
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `26d7539799ec`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260920`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260924`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41464 - [AMD] Fix GLM-5.3 quark MoE MI35x test runner config

- 链接: https://github.com/sgl-project/sglang/pull/41464
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py`；关联提交 `05817a40c98a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` modified +2/-0 (2 lines); hunks: -49,7 +49,9 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`。
- 代码 diff 细节:
  - `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` modified +2/-0 (2 lines); hunks: -49,7 +49,9 @@ def setUpClass(cls):; symbols: setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py
@@ -49,7 +49,9 @@ def setUpClass(cls):
+                is_gated=True,
+                gemm1_beta=None,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/registered/e2e/moe/test_glm53_flash_quark_moe_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41602 - [AMD] Add GLM-5.3 MI30x and MI35x nightly accuracy tests

- 链接: https://github.com/sgl-project/sglang/pull/41602
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py`, `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py`；关联提交 `5828cd49276a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+329/-67，可读 patch 489 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: of, TestGLM53EvalMI35x, test_glm_53，涉及 `of, TestGLM53EvalMI35x, test_glm_53`；`test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: TestGLM53EvalMI30x, test_glm_53，涉及 `TestGLM53EvalMI30x, test_glm_53`。
- 代码 diff 细节:
  - `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: of, TestGLM53EvalMI35x, test_glm_53
  - `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: TestGLM53EvalMI30x, test_glm_53
- 关键代码摘录:

```diff
diff -- test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py
@@ -0,0 +1,151 @@
+"""MI35x GLM-5.3 GSM8K Accuracy Evaluation Test (8-GPU)
+Tests zai-org/GLM-5.3 (FP8) on MI35x (gfx950) with the GLM-5.3 cookbook's
+MI355X / FP8 / low-latency / single-node cell: TP8, DSA tilelang prefill+decode,
+131072 chunked prefill, 0.80 static memory fraction, and a 20-minute watchdog
+for weight loading. No MTP: the cookbook disables speculative decoding on AMD.
+The day-0 dashboard (https://rocm.github.io/sglang-ci/day0/) lists MI355X FP8 as
diff -- test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py
@@ -0,0 +1,142 @@
+"""MI30x GLM-5.3 GSM8K Accuracy Evaluation Test (8-GPU)
+Tests zai-org/GLM-5.3 (FP8) on MI30x (gfx942) with the GLM-5.3 cookbook's
+MI300X / FP8 / low-latency / single-node cell: TP8, DSA tilelang prefill+decode,
+131072 chunked prefill, 0.80 static memory fraction, and a 20-minute watchdog
+for weight loading. The MI325X cell uses the same flags. Same eval and
+threshold as the gfx950 gate in test_glm53_eval_mi35x.py.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py` added +151/-0; `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py` added +142/-0
- 验证与风险: diff 自带测试面 `test/registered/amd/accuracy/mi30x/test_glm53_eval_mi30x.py`, `test/registered/amd/accuracy/mi35x/test_glm53_eval_mi35x.py`, `test/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41135 - [AMD][DI][CI] Leave the GLM-5.2 MTP decode room to load its Triton kernels

- 链接: https://github.com/sgl-project/sglang/pull/41135
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml`；关联提交 `3b537e96e2e6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+10/-0，可读 patch 17 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` modified +10/-0 (10 lines); hunks: -51,6 +51,16 @@ runtime:。
- 代码 diff 细节:
  - `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` modified +10/-0 (10 lines); hunks: -51,6 +51,16 @@ runtime:
- 关键代码摘录:

```diff
diff -- scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml
@@ -51,6 +51,16 @@ runtime:
+  # MTP captures three graphs where the non-MTP sibling captures one: target
+  # verify 6.53 GB, draft decode 7.71 GB, draft extend 1.76 GB. At the same
+  # 0.90 that leaves 11.46 GB free after init against the sibling's 25.07 GB.
+  # Concurrency 256 spends the rest, and the DSA metadata kernels, which Triton
+  # first loads onto the device mid-serving, have nothing left to load into.
+  # The module load fails as hipErrorLaunchOutOfResources and ROCr aborts the
```

- 提取文件（未人工审阅）:
  - other: `scripts/ci/slurm/recipes/mi355x-fp4/glm52/1k1k/1p1d-mtp.yaml` modified +10/-0
- 验证与风险: 未看到显式测试文件；下一次修改同一区域时需要补足模型加载、短文本生成和 parser/多模态输入的回归验证。

### PR #39273 - [AMD] [GLM-5.3-Flash] Enable FP8 and MXFP4 serving on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/39273
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_modelopt.py`；关联提交 `f17f7705a5a6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+1045/-115，可读 patch 1966 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +159/-7 (166 lines); hunks: -1,7 +1,7; -17,6 +17,12 @@ export const config = {；`test/registered/unit/models/test_glm5_next_modelopt.py` modified +43/-2 (45 lines); hunks: -1,6 +1,8; -10,7 +12,7; symbols: test_nextn_mapper_routes_checkpoint_names_to_runtime_modules, TestGlm5NextNextNScaleLoading, _load, _param，涉及 `test_nextn_mapper_routes_checkpoint_names_to_runtime_modules, TestGlm5NextNextNScaleLoading, _load`；`python/sglang/srt/models/glm5_next.py` modified +9/-3 (12 lines); hunks: -25,6 +25,7; -317,11 +318,14 @@ def __init__(; symbols: __init__, load_weights, maybe_map_fp8_block_scale_name，涉及 `__init__, load_weights, maybe_map_fp8_block_scale_name`；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +13/-11 (24 lines); hunks: -1,6 +1,6; -16,7 +16,9 @@ Use an SGLang build that includes GLM-5.3-Flash support (v0.5....。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +159/-7 (166 lines); hunks: -1,7 +1,7; -17,6 +17,12 @@ export const config = {
  - `test/registered/unit/models/test_glm5_next_modelopt.py` modified +43/-2 (45 lines); hunks: -1,6 +1,8; -10,7 +12,7; symbols: test_nextn_mapper_routes_checkpoint_names_to_runtime_modules, TestGlm5NextNextNScaleLoading, _load, _param
  - `python/sglang/srt/models/glm5_next.py` modified +9/-3 (12 lines); hunks: -25,6 +25,7; -317,11 +318,14 @@ def __init__(; symbols: __init__, load_weights, maybe_map_fp8_block_scale_name
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +13/-11 (24 lines); hunks: -1,6 +1,6; -16,7 +16,9 @@ Use an SGLang build that includes GLM-5.3-Flash support (v0.5....
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -1,7 +1,7 @@
-  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200"],
+  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200", "mi355x"],
@@ -17,6 +17,12 @@ export const config = {
+        {
+          id: "mxfp4",
+          label: "MXFP4",
diff -- test/registered/unit/models/test_glm5_next_modelopt.py
@@ -1,6 +1,8 @@
-from unittest.mock import patch
+from unittest.mock import Mock, patch
+import torch
@@ -10,7 +12,7 @@
-register_cpu_ci(est_time=5, suite="base-a-test-cpu")
+register_cpu_ci(est_time=6, suite="base-a-test-cpu")
diff -- python/sglang/srt/models/glm5_next.py
@@ -25,6 +25,7 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +159/-7; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +13/-11
  - tests: `test/registered/unit/models/test_glm5_next_modelopt.py` modified +43/-2
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +9/-3
- 验证与风险: diff 自带测试面 `test/registered/kernels/ops/attention/test_fused_kda_conv_recurrent_verify.py`, `test/registered/kernels/ops/attention/test_kpool_topk_transform_fused.py`, `test/registered/unit/entrypoints/openai/test_serving_chat.py`, `test/registered/unit/layers/attention/test_dsa_mqa_logits_chunking.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41986 - [Docs] Add NVIDIA NVFP4 checkpoint to GLM-5.3-Flash cookbook

- 链接: https://github.com/sgl-project/sglang/pull/41986
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `40e1bb0f3667`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+258/-227，可读 patch 648 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +227/-66 (293 lines); hunks: -19,7 +19,13 @@ export const config = {; -150,6 +156,7 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +30/-160 (190 lines); hunks: -210,166 +210,6 @@ export const benchmarks = [; -509,12 +349,42 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1 (2 lines); hunks: -71,7 +71,7 @@ GLM-5.3-Flash is a natively multimodal Mixture-of-Experts mode...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +227/-66 (293 lines); hunks: -19,7 +19,13 @@ export const config = {; -150,6 +156,7 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +30/-160 (190 lines); hunks: -210,166 +210,6 @@ export const benchmarks = [; -509,12 +349,42 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1 (2 lines); hunks: -71,7 +71,7 @@ GLM-5.3-Flash is a natively multimodal Mixture-of-Experts mode...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -19,7 +19,13 @@ export const config = {
-          label: "NVFP4",
+          label: "NVFP4 (RDXA)",
+          disabled: (s) => !["gb300", "gb200", "b200", "b300"].includes(s.hw),
+          disableReason: "The NVFP4 W4A4 kernels are Blackwell-only; Hopper cannot serve this checkpoint.",
+        },
+        {
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -210,166 +210,6 @@ export const benchmarks = [
-  {
-    match: { hw: "gb300", strategy: "low-latency", quant: "nvfp4", kvDsaPair: "bf16-tilelang" },
-    sglang_version: "fe236ea6c3",
-    latencyPercentile: "Mean",
-    speed: [
-      {
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -71,7 +71,7 @@ GLM-5.3-Flash is a natively multimodal Mixture-of-Experts model built around a h
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +227/-66; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +30/-160; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42109 - [Docs] GLM-5.2 GB300 NVFP4: add env vars from InferenceX AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/42109
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `8acd36b56bfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+41/-7，可读 patch 78 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +41/-7 (48 lines); hunks: -817,28 +817,55 @@ sgl-eval run aime25 \\; -860,7 +887,14 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +41/-7 (48 lines); hunks: -817,28 +817,55 @@ sgl-eval run aime25 \\; -860,7 +887,14 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -817,28 +817,55 @@ sgl-eval run aime25 \\
-      env: [],
+      env: [
+        "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK=1",
+        "SGLANG_ENABLE_THINKING=1",
+        "SGLANG_ENABLE_UNIFIED_RADIX_TREE=1",
+        "SGLANG_HICACHE_DEBUG_LOG=1",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +41/-7
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42278 - [Docs][AMD] Update GLM-5.2 MI355X daily image to 20260930

- 链接: https://github.com/sgl-project/sglang/pull/42278
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `cbe070b6bfce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -124,7 +124,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260924`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260930`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #41870 - [AMD] GLM-5.3-Flash: fuse shared expert and KDA projections on Quark MXFP4

- 链接: https://github.com/sgl-project/sglang/pull/41870
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_bfg_fusion.py`；关联提交 `af1bef3eaf72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+245/-7，可读 patch 353 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_glm5_next_bfg_fusion.py` modified +65/-0 (65 lines); hunks: -5,6 +5,7; -30,6 +31,8 @@ class MockFp8Config:; symbols: MockFp8Config, __init__, get_name, get_quant_method，涉及 `MockFp8Config, __init__, get_name`；`python/sglang/srt/models/glm5_next.py` modified +51/-7 (58 lines); hunks: -40,7 +40,6; -54,7 +53,6; symbols: _can_fuse_proj, shared_experts_fusion_disable_reason, _quark_mxfp4_shared_fusion_disable_reason，涉及 `_can_fuse_proj, shared_experts_fusion_disable_reason, _quark_mxfp4_shared_fusion_disable_reason`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_glm5_next_bfg_fusion.py` modified +65/-0 (65 lines); hunks: -5,6 +5,7; -30,6 +31,8 @@ class MockFp8Config:; symbols: MockFp8Config, __init__, get_name, get_quant_method
  - `python/sglang/srt/models/glm5_next.py` modified +51/-7 (58 lines); hunks: -40,7 +40,6; -54,7 +53,6; symbols: _can_fuse_proj, shared_experts_fusion_disable_reason, _quark_mxfp4_shared_fusion_disable_reason
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_glm5_next_bfg_fusion.py
@@ -5,6 +5,7 @@
+from sglang.srt.layers.quantization.base_config import QuantizationConfig
@@ -30,6 +31,8 @@ class MockFp8Config:
+    is_linear_unquantized = QuantizationConfig.is_linear_unquantized
@@ -44,6 +47,35 @@ def get_quant_method(self, layer, prefix):
+def quark_mxfp4_config(excluded):
+    """A Quark MXFP4 export that keeps `excluded` in BF16, named as the HF
diff -- python/sglang/srt/models/glm5_next.py
@@ -40,7 +40,6 @@
-    LinearBase,
@@ -54,7 +53,6 @@
-from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
@@ -359,10 +357,10 @@ def _can_fuse_proj(
+            "quark",
-        probe = LinearBase(1, 1)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_glm5_next_bfg_fusion.py` modified +65/-0
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +51/-7
- 验证与风险: diff 自带测试面 `test/registered/unit/models/test_glm5_next_bfg_fusion.py`, `test/registered/unit/models/test_shared_experts_fusion_gates.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #42167 - [Docs] GLM-5.2: move GB300 AgentX recipe to the agentic HiCache section and drop no-op settings

- 链接: https://github.com/sgl-project/sglang/pull/42167
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `f2f0be731cdc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+78/-41，可读 patch 153 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +7/-41 (48 lines); hunks: -817,55 +817,28 @@ sgl-eval run aime25 \\; -887,14 +860,7 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +71/-0 (71 lines); hunks: -303,3 +303,74 @@ python3 -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +7/-41 (48 lines); hunks: -817,55 +817,28 @@ sgl-eval run aime25 \\; -887,14 +860,7 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +71/-0 (71 lines); hunks: -303,3 +303,74 @@ python3 -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -817,55 +817,28 @@ sgl-eval run aime25 \\
-      env: [
-        "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK=1",
-        "SGLANG_ENABLE_THINKING=1",
-        "SGLANG_ENABLE_UNIFIED_RADIX_TREE=1",
-        "SGLANG_HICACHE_DEBUG_LOG=1",
-        "SGLANG_HICACHE_DEBUG_SAMPLE_RATE=16384",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -303,3 +303,74 @@ python3 -m sglang.launch_server \
+**GB300 (TP4, single node):** one 4-GPU GB300 node serves the whole model. All three commands offload KV cache to host DRAM with `--hicache-size 135` (GB of host memory per rank,
+Low-latency (TP4, MTP 5-1-6, up to 16 concurrent requests):
+'''bash Command
+sglang serve \
+  --model-path nvidia/GLM-5.2-NVFP4 \
+  --trust-remote-code \
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +7/-41; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +71/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42613 - docs(cookbook): enable Top-K v2 for GLM-5.2 MI355X MTP

- 链接: https://github.com/sgl-project/sglang/pull/42613
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `c76faa1ff290`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-3，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-3 (7 lines); hunks: -1034,12 +1034,13 @@ sgl-eval run aime25 \\; -1082,7 +1083,7 @@ sgl-eval run aime25 \\。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-3 (7 lines); hunks: -1034,12 +1034,13 @@ sgl-eval run aime25 \\; -1082,7 +1083,7 @@ sgl-eval run aime25 \\
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -1034,12 +1034,13 @@ sgl-eval run aime25 \\
-    // DSA backend: triton (SGLang's ROCm default).
+    // DSA backend: triton (SGLang's ROCm default). Five-step MTP cells select
+    // the top-k v2 indexer kernel, matching InferenceX PR #3724.
-      env: [],
+      env: ["SGLANG_OPT_USE_TOPK_V2=1"],
@@ -1082,7 +1083,7 @@ sgl-eval run aime25 \\
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +4/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42693 - [GLM-5.3-Flash] Autotune MoE kernels at prefill sizes

- 链接: https://github.com/sgl-project/sglang/pull/42693
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `fcbbefa82a78`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+32/-0，可读 patch 53 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +32/-0 (32 lines); hunks: -26,6 +26,7; -51,6 +52,7; symbols: determine_num_fused_shared_experts, wants_prefill_autotune, autotune_prefill_kernels, set_eagle3_layers_to_capture，涉及 `determine_num_fused_shared_experts, wants_prefill_autotune, autotune_prefill_kernels`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +32/-0 (32 lines); hunks: -26,6 +26,7; -51,6 +52,7; symbols: determine_num_fused_shared_experts, wants_prefill_autotune, autotune_prefill_kernels, set_eagle3_layers_to_capture
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -26,6 +26,7 @@
+from sglang.srt.layers.dp_attention import is_dp_attention_enabled
@@ -51,6 +52,7 @@
+    get_moe_runner_backend,
@@ -1457,6 +1459,36 @@ def determine_num_fused_shared_experts(self):
+    def wants_prefill_autotune(self) -> bool:
+        backend = get_moe_runner_backend()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +32/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42905 - [KDA] Default GLM-5-Next spec verify to the CuTe DSL KDA kernel

- 链接: https://github.com/sgl-project/sglang/pull/42905
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/glm5_next_hook.py`；关联提交 `f47d89564dc2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+43/-0，可读 patch 51 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/glm5_next_hook.py` added +36/-0 (36 lines); hunks: -0,0 +1,36; symbols: apply_glm5_next_spec_backend_defaults，涉及 `apply_glm5_next_spec_backend_defaults`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/glm5_next_hook.py` added +36/-0 (36 lines); hunks: -0,0 +1,36; symbols: apply_glm5_next_spec_backend_defaults
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/glm5_next_hook.py
@@ -0,0 +1,36 @@
+from __future__ import annotations
+import logging
+from typing import TYPE_CHECKING
+from sglang.srt.arg_groups.overrides import (
+    declare_resolution,
+    resolving_view,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/glm5_next_hook.py` added +36/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/glm5_next_hook.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43015 - [Docs] GLM-5.3-Flash: measured MI355X MXFP4 agentic recipe

- 链接: https://github.com/sgl-project/sglang/pull/43015
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `79ef49cb6bf9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+11/-10，可读 patch 59 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-9 (17 lines); hunks: -136,12 +136,11 @@ export const config = {; -394,9 +393,9 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1 (4 lines); hunks: -29,7 +29,7 @@ Choose your hardware, then choose the operating point that mat...; -126,6 +126,8 @@ On Blackwell, the recipes default to an FP8 KV cache with TR...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-9 (17 lines); hunks: -136,12 +136,11 @@ export const config = {; -394,9 +393,9 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1 (4 lines); hunks: -29,7 +29,7 @@ Choose your hardware, then choose the operating point that mat...; -126,6 +126,8 @@ On Blackwell, the recipes default to an FP8 KV cache with TR...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -136,12 +136,11 @@ export const config = {
-            ? ["--enable-hierarchical-cache", "--hicache-ratio 0.50",
-              "--hicache-write-policy write_through", "--hicache-io-backend direct",
-              "--hicache-mem-layout page_first_direct"]
+            ? ["--enable-hierarchical-cache", "--hicache-size 180",
+              "--hicache-write-policy write_through"]
-            ? ["Host cache matches the measured 0.50-ratio, write-through MI355X recipe; check available RAM."]
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -29,7 +29,7 @@ Choose your hardware, then choose the operating point that matches your workload
-The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, Breakable Cuda Graph, and HiCache tiers
+The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, Breakable Cuda Graph, and HiCache tiers
@@ -126,6 +126,8 @@ On Blackwell, the recipes default to an FP8 KV cache with TRT-LLM DSA: on GB300
+For agentic MXFP4 serving on MI355X, select **Low Latency** with **L1 + L2**. The host tier uses `--hicache-size 180` (about 190 GB of host memory per rank once the KDA state and
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +8/-9; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +3/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42726 - [Docs] Cookbook: interactive SemiAnalysis InferenceX AgentX launches for GLM-5.2, DeepSeek-V4 and DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/42726
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；关联提交 `7b6b6ee25eed`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+16341/-255，可读 patch 1160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` added +5061/-0 (5061 lines)；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-102 (116 lines); hunks: -49,7 +49,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -67,6 +67,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` added +5061/-0 (5061 lines)
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-102 (116 lines); hunks: -49,7 +49,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -67,6 +67,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -49,7 +49,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";
-<Deployment config={config} benchmarks={benchmarks} />
+<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />
@@ -67,6 +67,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind `sglang_rou
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` added +5061/-0; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-102
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42044 - [CP] GLM-5.3-Flash Prefill CP implemented on layer boundaries

- 链接: https://github.com/sgl-project/sglang/pull/42044
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `python/sglang/srt/configs/glm5_next.py`, `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`；关联提交 `33bffcd490f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+590/-96，可读 patch 1151 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +85/-23 (108 lines); hunks: -30,6 +30,7; -68,6 +69,7; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/glm5_next_nextn.py` modified +9/-0 (9 lines); hunks: -22,6 +22,15; symbols: Glm5NextForConditionalGenerationNextN, prepare_cp_inputs, get_hf_to_sglang_mapper，涉及 `Glm5NextForConditionalGenerationNextN, prepare_cp_inputs, get_hf_to_sglang_mapper`；`python/sglang/srt/configs/glm5_next.py` modified +3/-2 (5 lines); hunks: -4,7 +4,6; -262,8 +261,10 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params，涉及 `full_attention_layer_ids, mamba2_cache_params`；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +33/-2 (35 lines); hunks: -130,7 +130,7 @@ For agentic MXFP4 serving on MI355X, select **Low Latency**...; -202,7 +202,38 @@ This topology served image requests and videos up to 238,08...。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +85/-23 (108 lines); hunks: -30,6 +30,7; -68,6 +69,7; symbols: __init__
  - `python/sglang/srt/models/glm5_next_nextn.py` modified +9/-0 (9 lines); hunks: -22,6 +22,15; symbols: Glm5NextForConditionalGenerationNextN, prepare_cp_inputs, get_hf_to_sglang_mapper
  - `python/sglang/srt/configs/glm5_next.py` modified +3/-2 (5 lines); hunks: -4,7 +4,6; -262,8 +261,10 @@ def full_attention_layer_ids(self):; symbols: full_attention_layer_ids, mamba2_cache_params
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +33/-2 (35 lines); hunks: -130,7 +130,7 @@ For agentic MXFP4 serving on MI355X, select **Low Latency**...; -202,7 +202,38 @@ This topology served image requests and videos up to 238,08...
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -30,6 +30,7 @@
+    SumGroup,
@@ -68,6 +69,7 @@
+    prepare_mm_inputs,
@@ -395,7 +397,13 @@ def __init__(
-        head_shard_size = get_parallel().attn_tp_size
+        from sglang.srt.runtime_context import (
diff -- python/sglang/srt/models/glm5_next_nextn.py
@@ -22,6 +22,15 @@
+    def prepare_cp_inputs(self, forward_batch, **kwargs):
+        # The worker has rotated the target's multimodal embeddings per request.
+        # Fill each appended token while indices still address full sequences,
+        # then let the runner shard embeddings and target states together.
+        input_embeds = self.model.embed_input_ids(
+            forward_batch.input_ids, forward_batch
diff -- python/sglang/srt/configs/glm5_next.py
@@ -4,7 +4,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +85/-23; `python/sglang/srt/models/glm5_next_nextn.py` modified +9/-0; `python/sglang/srt/configs/glm5_next.py` modified +3/-2
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +33/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`, `python/sglang/srt/configs/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43083 - [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1

- 链接: https://github.com/sgl-project/sglang/pull/43083
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；关联提交 `1fc6b8962c02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+14703/-1042，可读 patch 5223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +424/-162 (586 lines); hunks: -1,37 +1,57; -232,10 +252,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +424/-162 (586 lines); hunks: -1,37 +1,57; -232,10 +252,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,37 +1,57 @@
-// (SemiAnalysisAI/InferenceX main@0259609ce99d plus open PRs #3187, #3598, #3631, #3659, #3745), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
- "generatedOn": "2026-10-06",
+ "generatedOn": "2026-10-08",
-  "main": "0259609ce99d0f4f7bd7180c3b3436e4f0334a46",
+  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +424/-162
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #42845 - [GLM-5.3-Flash] Enable breakable prefill CUDA graph by default

- 链接: https://github.com/sgl-project/sglang/pull/42845
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_glm53_flash_b200.py`；关联提交 `72eab59bf639`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+6/-35，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +0/-2 (2 lines); hunks: -107,8 +107,6 @@ class TestGLM53FlashB200HighThroughput(; symbols: TestGLM53FlashB200HighThroughput，涉及 `TestGLM53FlashB200HighThroughput`；`python/sglang/srt/arg_groups/cuda_graph_hook.py` modified +6/-30 (36 lines); hunks: -288,9 +288,12 @@ def disable_breakable_cudagraph_if_incompatible(server_args...; -409,33 +412,6 @@ def disable_prefill_cuda_graph_for_deepseek_trtllm_mla(serv...; symbols: disable_breakable_cudagraph_if_incompatible, disable_prefill_cuda_graph_for_deepseek_trtllm_mla, apply_glm5_prefill_cuda_graph_policy, apply_deepep_adjustments，涉及 `disable_breakable_cudagraph_if_incompatible, disable_prefill_cuda_graph_for_deepseek_trtllm_mla, apply_glm5_prefill_cuda_graph_policy`；`python/sglang/srt/arg_groups/pipeline.py` modified +0/-2 (2 lines); hunks: -162,7 +162,6 @@ def run_resolution_pipeline(server_args: Any) -> None:; -239,7 +238,6 @@ def run_resolution_pipeline(server_args: Any) -> None:; symbols: run_resolution_pipeline，涉及 `run_resolution_pipeline`；`python/sglang/srt/arg_groups/resolution_hooks.py` modified +0/-1 (1 lines); hunks: -56,7 +56,6。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_glm53_flash_b200.py` modified +0/-2 (2 lines); hunks: -107,8 +107,6 @@ class TestGLM53FlashB200HighThroughput(; symbols: TestGLM53FlashB200HighThroughput
  - `python/sglang/srt/arg_groups/cuda_graph_hook.py` modified +6/-30 (36 lines); hunks: -288,9 +288,12 @@ def disable_breakable_cudagraph_if_incompatible(server_args...; -409,33 +412,6 @@ def disable_prefill_cuda_graph_for_deepseek_trtllm_mla(serv...; symbols: disable_breakable_cudagraph_if_incompatible, disable_prefill_cuda_graph_for_deepseek_trtllm_mla, apply_glm5_prefill_cuda_graph_policy, apply_deepep_adjustments
  - `python/sglang/srt/arg_groups/pipeline.py` modified +0/-2 (2 lines); hunks: -162,7 +162,6 @@ def run_resolution_pipeline(server_args: Any) -> None:; -239,7 +238,6 @@ def run_resolution_pipeline(server_args: Any) -> None:; symbols: run_resolution_pipeline
  - `python/sglang/srt/arg_groups/resolution_hooks.py` modified +0/-1 (1 lines); hunks: -56,7 +56,6
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_glm53_flash_b200.py
@@ -107,8 +107,6 @@ class TestGLM53FlashB200HighThroughput(
-        "--cuda-graph-backend-prefill",
-        "breakable",
diff -- python/sglang/srt/arg_groups/cuda_graph_hook.py
@@ -288,9 +288,12 @@ def disable_breakable_cudagraph_if_incompatible(server_args: Any):
-            # GLM-5.3 Flash supports explicit BCG opt-in, but stays off by
-            # default like other KDA models. Explicit backends skip these rules.
-            lambda: uses_kda_attention(model_config_of(server_args).hf_config),
+            # GLM-5.3 Flash is BCG-validated; other KDA models stay off by default.
+            lambda: (
+                uses_kda_attention(model_config_of(server_args).hf_config)
diff -- python/sglang/srt/arg_groups/pipeline.py
@@ -162,7 +162,6 @@ def run_resolution_pipeline(server_args: Any) -> None:
-        apply_glm5_prefill_cuda_graph_policy,
@@ -239,7 +238,6 @@ def run_resolution_pipeline(server_args: Any) -> None:
-    run_hook(apply_glm5_prefill_cuda_graph_policy, server_args)
diff -- python/sglang/srt/arg_groups/resolution_hooks.py
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +0/-2
  - runtime: `python/sglang/srt/arg_groups/cuda_graph_hook.py` modified +6/-30; `python/sglang/srt/arg_groups/pipeline.py` modified +0/-2; `python/sglang/srt/arg_groups/resolution_hooks.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_glm53_flash_b200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #43802 - [Docs] Update GLM-5.3-Flash playground: B300 default, CP8, EP and PD

- 链接: https://github.com/sgl-project/sglang/pull/43802
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `450837e770ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+92/-32，可读 patch 245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +56/-26 (82 lines); hunks: -1,7 +1,7; -270,7 +270,16 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2 (8 lines); hunks: -22,7 +22,7 @@ For MI355X, follow the [AMD GPU installation guide](/docs/hard...; -45,7 +45,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +56/-26 (82 lines); hunks: -1,7 +1,7; -270,7 +270,16 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2 (8 lines); hunks: -22,7 +22,7 @@ For MI355X, follow the [AMD GPU installation guide](/docs/hard...; -45,7 +45,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -1,7 +1,7 @@
-  supportedHardware: ["gb300", "h100", "h200", "b200", "b300", "gb200", "mi355x"],
+  supportedHardware: ["b300", "gb300", "h100", "h200", "b200", "gb200", "mi355x"],
@@ -270,7 +270,16 @@ sgl-eval run gsm8k \\
-        { id: "cp", label: "CP", values: [null, 1, 2, 4] },
+        {
+          id: "cp", label: "CP",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -22,7 +22,7 @@ For MI355X, follow the [AMD GPU installation guide](/docs/hardware-platforms/amd
-Choose your hardware, then choose the operating point that matches your workload:
+The cookbook opens on **B300**. Choose your hardware, then choose the operating point that matches your workload:
@@ -45,7 +45,7 @@ Generated commands leave `--mamba-full-memory-ratio` at its `0.9` default, which
-Use the Playground for lower-level tuning such as attention parallelism, MoE communication, speculative decoding, and reasoning or tool parsers. It inherits every selection from t
+Use the Playground for lower-level tuning such as attention parallelism, MoE communication, PD disaggregation, speculative decoding, and reasoning or tool parsers. It inherits eve
@@ -206,6 +206,8 @@ Install `torchcodec` for video and see the [encoder disaggregation guide](/docs/
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +56/-26; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +6/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43799 - [Docs] Cookbook: refresh SemiAnalysis AgentX launches (GLM-5.2 B300, DeepSeek-V4.1 GB300)

- 链接: https://github.com/sgl-project/sglang/pull/43799
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；关联提交 `b0c84d45189a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1624/-590，可读 patch 3227 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +223/-136 (359 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +223/-136 (359 lines); hunks: -1,28 +1,28; -34,23 +34,18 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,28 +1,28 @@
-// (SemiAnalysisAI/InferenceX main@ceb50ba21208 plus open PRs #2978, #3606, #3701, #3744, #3782, #3816, #3817, #3836, #3840), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
- "generatedOn": "2026-10-08",
+ "generatedOn": "2026-10-12",
-  "main": "ceb50ba212080174e0563d2be1db9b0d654ab2ef",
+  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +223/-136
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43983 - [Docs] Cookbook: refresh SemiAnalysis AgentX launches (DeepSeek-V4.1 GB200/GB300, GLM-5.2 FP8 B300)

- 链接: https://github.com/sgl-project/sglang/pull/43983
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；关联提交 `dbad07a06fbe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+451/-845，可读 patch 2033 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +111/-43 (154 lines); hunks: -1,52 +1,47; -2513,10 +2508,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +111/-43 (154 lines); hunks: -1,52 +1,47; -2513,10 +2508,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,52 +1,47 @@
-// (SemiAnalysisAI/InferenceX main@4f00011e81e6 plus open PRs #2978, #3606, #3701, #3817, #3836, #3859, #3860, #3890), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@029d019d1b4b plus open PRs #2978, #3606, #3817, #3836, #3859, #3860, #3927), with SA-specific settings removed.
-  "main": "4f00011e81e6d9eb9bda5c0f6870b58d2254f40b",
+  "main": "029d019d1b4bb89717ca8db137e6000d8e6bf583",
-   "2978": {
-    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/34548026742",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +111/-43
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43975 - [CI] Use sgl-eval for GLM-5.3-Flash GSM8K tests

- 链接: https://github.com/sgl-project/sglang/pull/43975
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_glm53_flash_b200.py`；关联提交 `195cb7afb49f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+45/-22，可读 patch 130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +24/-12 (36 lines); hunks: -75,12 +75,14 @@ class TestGLM53FlashB200LowLatency(; -100,9 +102,14 @@ class TestGLM53FlashB200HighThroughput(; symbols: TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2，涉及 `TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_glm53_flash_b200.py` modified +24/-12 (36 lines); hunks: -75,12 +75,14 @@ class TestGLM53FlashB200LowLatency(; -100,9 +102,14 @@ class TestGLM53FlashB200HighThroughput(; symbols: TestGLM53FlashB200LowLatency, TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_glm53_flash_b200.py
@@ -75,12 +75,14 @@ class TestGLM53FlashB200LowLatency(
-    gsm8k_score_threshold = 0.93
-    # Match the established DSA+MTP accuracy workload. The generic 200-question,
-    # 5-shot defaults leave a single question worth 0.5 percentage points and
-    # make this tight quality floor unnecessarily sensitive to kernel numerics.
-    gsm8k_num_examples = 500
-    gsm8k_num_shots = 20
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +24/-12
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_glm53_flash_b200.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #41790 - [DSA] Q8KV8 FP8 Sparse Prefill on GLM-5.3-Flash with BF16 KV Cache

- 链接: https://github.com/sgl-project/sglang/pull/41790
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `5100f8d11d1d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+752/-63，可读 patch 1013 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-2 (24 lines); hunks: -91,6 +91,22 @@ export const config = {; -927,7 +943,9 @@ sgl-eval run gsm8k \\；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +6/-0 (6 lines); hunks: -265,6 +265,12 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-0 (2 lines); hunks: -122,6 +122,8 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In...；`python/sglang/srt/layers/attention/dsa_backend.py` modified +172/-49 (221 lines); hunks: -21,13 +21,15; -404,6 +406,77 @@ def _resolve_dsa_triton_union(*, union: int, deterministic:...; symbols: _resolve_dsa_triton_union, _validate_flashmla_sparse_q8_backend, DeepseekSparseAttnBackend, __init__，涉及 `_resolve_dsa_triton_union, _validate_flashmla_sparse_q8_backend, DeepseekSparseAttnBackend`。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-2 (24 lines); hunks: -91,6 +91,22 @@ export const config = {; -927,7 +943,9 @@ sgl-eval run gsm8k \\
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +6/-0 (6 lines); hunks: -265,6 +265,12 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-0 (2 lines); hunks: -122,6 +122,8 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In...
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +172/-49 (221 lines); hunks: -21,13 +21,15; -404,6 +406,77 @@ def _resolve_dsa_triton_union(*, union: int, deterministic:...; symbols: _resolve_dsa_triton_union, _validate_flashmla_sparse_q8_backend, DeepseekSparseAttnBackend, __init__
  - `python/sglang/srt/layers/attention/dsa/dsa_backend_kpool.py` modified +9/-0 (9 lines); hunks: -39,6 +39,15 @@ def _check_kpool_tail_backend(; symbols: _check_kpool_tail_backend
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -91,6 +91,22 @@ export const config = {
+        // Order matters: a disabled pick is re-seated onto the first enabled
+        // option, so this entry must stay after BF16 + TileLang to keep the
+        // Hopper default unchanged.
+        {
+          id: "bf16-q8-prefill",
+          label: "BF16 + Q8 sparse prefill",
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -265,6 +265,12 @@ export const benchmarks = [
+  // BF16 + Q8 sparse prefill has only a relative A/B so far; these empty entries outrank the hw + strategy rows above.
+  // A defaultAccuracy added to glm-5.3-flash.jsx would show on them as if it were measured.
+  { match: { hw: "h200", strategy: "low-latency", kvDsaPair: "bf16-q8-prefill" } },
+  { match: { hw: "h200", strategy: "high-throughput", kvDsaPair: "bf16-q8-prefill" } },
+  { match: { hw: "h100", strategy: "low-latency", kvDsaPair: "bf16-q8-prefill" } },
+  { match: { hw: "h100", strategy: "high-throughput", kvDsaPair: "bf16-q8-prefill" } },
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -122,6 +122,8 @@ Keep the checkpoint's KDA lower-bound setting unchanged. In particular, do not o
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +22/-2; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +6/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +2/-0
  - runtime: `python/sglang/srt/layers/attention/dsa_backend.py` modified +172/-49; `python/sglang/srt/layers/attention/dsa/dsa_backend_kpool.py` modified +9/-0; `python/sglang/kernels/ops/attention/dsa/dequant_k_cache.py` modified +103/-7; `python/sglang/kernels/ops/kvcache/cache_ops.py` modified +8/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/dsa_backend.py`, `python/sglang/srt/layers/attention/dsa/dsa_backend_kpool.py`, `python/sglang/kernels/ops/attention/dsa/dequant_k_cache.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43735 - [DCP] Decode context parallelism for DSA (GLM-5.2 / GLM-5.3) with MTP

- 链接: https://github.com/sgl-project/sglang/pull/43735
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/dcp/test_glm53_dcp2.py`；关联提交 `8bf145d11903`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+565/-88，可读 patch 1241 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/dcp/test_glm53_dcp2.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: TestGLM53NVFP4DCP2MTP，涉及 `TestGLM53NVFP4DCP2MTP`；`python/sglang/srt/layers/attention/dsa/dsa_dcp.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: trtllm_rows_per_call, DcpPageTableCache, localize_dcp_page_table, dcp_trtllm_sparse_attention，涉及 `trtllm_rows_per_call, DcpPageTableCache, localize_dcp_page_table`；`python/sglang/srt/layers/attention/dsa_backend.py` modified +55/-11 (66 lines); hunks: -58,6 +58,11; -456,6 +461,13 @@ def __init__(; symbols: __init__, _multi_ctas_kv_counter_for, _ensure_multi_ctas_kv_counter_capacity，涉及 `__init__, _multi_ctas_kv_counter_for, _ensure_multi_ctas_kv_counter_capacity`；`python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +31/-19 (50 lines); hunks: -92,15 +92,6 @@ def _select_local_dcp_heads_for_autotune(; -131,6 +122,26 @@ def _apply_attention_output_gate(module, attn_output, gate):; symbols: _select_local_dcp_heads_for_autotune, is_dcp_mla_decode_phase, is_mla_dcp_lse_base_on_e, _apply_attention_output_gate，涉及 `_select_local_dcp_heads_for_autotune, is_dcp_mla_decode_phase, is_mla_dcp_lse_base_on_e`。
- 代码 diff 细节:
  - `test/registered/dcp/test_glm53_dcp2.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: TestGLM53NVFP4DCP2MTP
  - `python/sglang/srt/layers/attention/dsa/dsa_dcp.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: trtllm_rows_per_call, DcpPageTableCache, localize_dcp_page_table, dcp_trtllm_sparse_attention
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +55/-11 (66 lines); hunks: -58,6 +58,11; -456,6 +461,13 @@ def __init__(; symbols: __init__, _multi_ctas_kv_counter_for, _ensure_multi_ctas_kv_counter_capacity
  - `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +31/-19 (50 lines); hunks: -92,15 +92,6 @@ def _select_local_dcp_heads_for_autotune(; -131,6 +122,26 @@ def _apply_attention_output_gate(module, attn_output, gate):; symbols: _select_local_dcp_heads_for_autotune, is_dcp_mla_decode_phase, is_mla_dcp_lse_base_on_e, _apply_attention_output_gate
  - `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py` modified +11/-13 (24 lines); hunks: -51,7 +51,6; -441,7 +440,7 @@ def _can_fuse_bmm_rope_cat_and_cache(attn: DeepseekV2Attenti...; symbols: _can_fuse_bmm_rope_cat_and_cache, forward_absorb_rocm_prepare
- 关键代码摘录:

```diff
diff -- test/registered/dcp/test_glm53_dcp2.py
@@ -0,0 +1,22 @@
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.server_fixtures.dsa_mtp_fixture import (
+    DsaMtpEvalConfigDefaults,
+    DsaMtpServerBase,
diff -- python/sglang/srt/layers/attention/dsa/dsa_dcp.py
@@ -0,0 +1,118 @@
+from __future__ import annotations
+from typing import Optional
+import msgspec
+import torch
+from sglang.kernels.ops.attention.dsa.transform_index import (
+    transform_index_page_table_dcp,
diff -- python/sglang/srt/layers/attention/dsa_backend.py
@@ -58,6 +58,11 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/dcp/test_glm53_dcp2.py` added +22/-0
  - runtime: `python/sglang/srt/layers/attention/dsa/dsa_dcp.py` added +118/-0; `python/sglang/srt/layers/attention/dsa_backend.py` modified +55/-11; `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +31/-19; `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py` modified +11/-13; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +9/-9; `python/sglang/srt/model_executor/pool_configurator.py` modified +4/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/dcp/test_glm53_dcp2.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44098 - [GLM-5.3-Flash] Drop the NextN layer from the KDA state pool

- 链接: https://github.com/sgl-project/sglang/pull/44098
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/glm5_next.py`；关联提交 `7f0434e4af02`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-11，可读 patch 32 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/glm5_next.py` modified +0/-5 (5 lines); hunks: -250,11 +250,6 @@ def is_kda_layer(self, layer_idx: int):; symbols: is_kda_layer, linear_layer_ids, nextn_layer_ids, full_attention_layer_ids，涉及 `is_kda_layer, linear_layer_ids, nextn_layer_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/glm5_next.py` modified +0/-5 (5 lines); hunks: -250,11 +250,6 @@ def is_kda_layer(self, layer_idx: int):; symbols: is_kda_layer, linear_layer_ids, nextn_layer_ids, full_attention_layer_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/glm5_next.py
@@ -250,11 +250,6 @@ def is_kda_layer(self, layer_idx: int):
-    @property
-    def nextn_layer_ids(self):
-        num_nextn_layers = self.num_nextn_predict_layers or 0
-        return [self.num_hidden_layers + i for i in range(num_nextn_layers)]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/glm5_next.py` modified +0/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44192 - [CI] glm5.2: Temporarily disable PD HiSparse+MTP B300 test

- 链接: https://github.com/sgl-project/sglang/pull/44192
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；关联提交 `ff8d964cf5b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-1，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +8/-1 (9 lines); hunks: -10,11 +10,18; symbols: TestGLM52PDHiSparseSpec，涉及 `TestGLM52PDHiSparseSpec`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +8/-1 (9 lines); hunks: -10,11 +10,18; symbols: TestGLM52PDHiSparseSpec
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_hisparse.py
@@ -10,11 +10,18 @@
-register_cuda_ci(est_time=700, stage="extra-b", runner_config="8-gpu-b300")
+register_cuda_ci(
+    est_time=700,
+    stage="extra-b",
+    runner_config="8-gpu-b300",
+    disabled="Temporarily disabled: NaN in EAGLE verify target logits on B300.",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +8/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44065 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches to InferenceX main (GLM-5.2 NVFP4 B300 agg TP4, Dynamo frontend counts)

- 链接: https://github.com/sgl-project/sglang/pull/44065
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；关联提交 `721953c6f640`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+1177/-3524，可读 patch 6663 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +607/-206 (813 lines); hunks: -1,47 +1,22; -158,57 +133,49 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +607/-206 (813 lines); hunks: -1,47 +1,22; -158,57 +133,49 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,47 +1,22 @@
-// (SemiAnalysisAI/InferenceX main@029d019d1b4b plus open PRs #2978, #3606, #3817, #3836, #3859, #3860, #3927), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@01e3b46aea55 plus open PRs #3927, #3953), with SA-specific settings removed.
- "generatedOn": "2026-10-12",
+ "generatedOn": "2026-10-13",
-  "main": "029d019d1b4bb89717ca8db137e6000d8e6bf583",
+  "main": "01e3b46aea55f1840b5a430efafc2112de01b68b",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +607/-206
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43625 - [sgl-router] Render GLM-5.3 and GLM-5.3-Flash through sglang-processor

- 链接: https://github.com/sgl-project/sglang/pull/43625
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/sglang-processor/src/render/models/glm53.rs`, `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json`, `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json`, `rust/sglang-processor/tests/fixtures/parity/glm-5.3.json`；关联提交 `4560da58eebe`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 29 个文件，+1743/-94，可读 patch 2456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/sglang-processor/src/render/models/glm53.rs` added +321/-0 (321 lines); hunks: -0,0 +1,321；`rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json` added +465/-0 (465 lines); hunks: -0,0 +1,465；`rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json` added +114/-0 (114 lines); hunks: -0,0 +1,114；`rust/sglang-processor/tests/fixtures/parity/glm-5.3.json` added +114/-0 (114 lines); hunks: -0,0 +1,114。
- 代码 diff 细节:
  - `rust/sglang-processor/src/render/models/glm53.rs` added +321/-0 (321 lines); hunks: -0,0 +1,321
  - `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json` added +465/-0 (465 lines); hunks: -0,0 +1,465
  - `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json` added +114/-0 (114 lines); hunks: -0,0 +1,114
  - `rust/sglang-processor/tests/fixtures/parity/glm-5.3.json` added +114/-0 (114 lines); hunks: -0,0 +1,114
- 关键代码摘录:

```diff
diff -- rust/sglang-processor/src/render/models/glm53.rs
@@ -0,0 +1,321 @@
+//! GLM-5.3 prompts as SGLang's `serving_chat.py` renders them with the
+//! checkpoint's Jinja template, on Dynamo's template formatter.
+use std::collections::HashMap;
+use dynamo_renderer::{OAIChatLikeRequest, PromptFormatter};
+use serde_json::{Value, json};
+use super::deepseek_v4::{engine_message, normalize_tools, split_continuation};
diff -- rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json
@@ -0,0 +1,465 @@
+{
+  "model": "zai-org/GLM-5.3",
+  "revision": "aca966e4e02791568aa6a4ced368624b3d897f42",
+  "settings": {"reasoning_parser": "glm45", "tool_call_parser": "glm47"},
+  "cases": [
+    {
diff -- rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json
@@ -0,0 +1,114 @@
```

- 提取文件（未人工审阅）:
  - runtime: `rust/sglang-processor/src/render/models/glm53.rs` added +321/-0
  - tests: `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json` added +465/-0; `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json` added +114/-0; `rust/sglang-processor/tests/fixtures/parity/glm-5.3.json` added +114/-0
- 验证与风险: 选中的变更文件包含测试 `rust/sglang-processor/tests/fixtures/openai_parity/glm-5.3.json`, `rust/sglang-processor/tests/fixtures/parity/glm-5.3-flash.json`, `rust/sglang-processor/tests/fixtures/parity/glm-5.3.json`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44256 - [Fix] glm5.2: Align PD HiSparse prefill KV layout

- 链接: https://github.com/sgl-project/sglang/pull/44256
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；关联提交 `7b53a134016c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-4，可读 patch 29 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-4 (10 lines); hunks: -14,14 +14,11; -53,7 +50,12 @@ class TestGLM52PDHiSparseSpec(PDDisaggregationServerBase, GSM...; symbols: TestGLM52PDHiSparseSpec，涉及 `TestGLM52PDHiSparseSpec`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-4 (10 lines); hunks: -14,14 +14,11; -53,7 +50,12 @@ class TestGLM52PDHiSparseSpec(PDDisaggregationServerBase, GSM...; symbols: TestGLM52PDHiSparseSpec
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_hisparse.py
@@ -14,14 +14,11 @@
-    disabled="Temporarily disabled: NaN in EAGLE verify target logits on B300.",
-# Also skip selective reruns, which bypass the registry's disabled marker.
-@unittest.skip("Temporarily disabled: NaN in EAGLE verify target logits on B300")
@@ -53,7 +50,12 @@ class TestGLM52PDHiSparseSpec(PDDisaggregationServerBase, GSM8KMixin):
-    extra_prefill_args = common_args
+    # PD transfers KV bytes without converting layouts. Match FlashMLA decode's
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-4
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44303 - [Fix] glm5.2: Align HiSparse warmup backends and move test to nightly

- 链接: https://github.com/sgl-project/sglang/pull/44303
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；关联提交 `b67785153a55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+6/-3，可读 patch 30 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-3 (9 lines); hunks: -12,8 +12,8; -22,7 +22,7; symbols: TestGLM52PDHiSparseSpec，涉及 `TestGLM52PDHiSparseSpec`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-3 (9 lines); hunks: -12,8 +12,8; -22,7 +22,7; symbols: TestGLM52PDHiSparseSpec
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_hisparse.py
@@ -12,8 +12,8 @@
-    stage="extra-b",
-    runner_config="8-gpu-b300",
+    stage="nightly",
+    runner_config="8-gpu-b200",
@@ -22,7 +22,7 @@
-    # Match the existing GLM-5.2 PD test: NVFP4 fits TP4 + TP4 on eight B300s.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +6/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44093 - [Fix] glm5_next: Correct num_experts_per_tok default to 8

- 链接: https://github.com/sgl-project/sglang/pull/44093
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/glm5_next.py`；关联提交 `c4870d98cfef`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/glm5_next.py` modified +1/-1 (2 lines); hunks: -104,7 +104,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/glm5_next.py` modified +1/-1 (2 lines); hunks: -104,7 +104,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/glm5_next.py
@@ -104,7 +104,7 @@ def __init__(
-        num_experts_per_tok: int = 7,
+        num_experts_per_tok: int = 8,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/glm5_next.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44597 - [CI] glm5.2: Keep EOS in HiSparse needle test output

- 链接: https://github.com/sgl-project/sglang/pull/44597
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；关联提交 `4fc86f73c224`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +1/-0 (1 lines); hunks: -147,6 +147,7 @@ def _test_long_context_spec_swap(self, temperature):; symbols: _test_long_context_spec_swap，涉及 `_test_long_context_spec_swap`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +1/-0 (1 lines); hunks: -147,6 +147,7 @@ def _test_long_context_spec_swap(self, temperature):; symbols: _test_long_context_spec_swap
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_dsa_glm52_hisparse.py
@@ -147,6 +147,7 @@ def _test_long_context_spec_swap(self, temperature):
+                    "skip_special_tokens": False,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_dsa_glm52_hisparse.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_dsa_glm52_hisparse.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44892 - [Fix] [H200] ci: Split GLM-5.3-Flash serving recipes into separate tests

- 链接: https://github.com/sgl-project/sglang/pull/44892
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/test/glm53_flash_common.py`, `test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py`, `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py`；关联提交 `8dee3f6bdb29`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+132/-121，可读 patch 257 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: TestGLM53FlashH200LowLatency，涉及 `TestGLM53FlashH200LowLatency`；`test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGLM53FlashH200HighThroughput，涉及 `TestGLM53FlashH200HighThroughput`；`python/sglang/test/glm53_flash_common.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: _stop_server, _GLM53FlashH200Base, setUpClass, tearDownClass，涉及 `_stop_server, _GLM53FlashH200Base, setUpClass`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py` added +42/-0 (42 lines); hunks: -0,0 +1,42; symbols: TestGLM53FlashH200LowLatency
  - `test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: TestGLM53FlashH200HighThroughput
  - `python/sglang/test/glm53_flash_common.py` added +57/-0 (57 lines); hunks: -0,0 +1,57; symbols: _stop_server, _GLM53FlashH200Base, setUpClass, tearDownClass
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_glm53_flash_h200_low_latency.py
@@ -0,0 +1,42 @@
+"""H200 per-commit coverage for the GLM-5.3-Flash low latency recipe."""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.glm53_flash_common import COMMON_SERVER_ARGS, _GLM53FlashH200Base
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+from sglang.test.kits.spec_decoding_kit import SpecDecodingMixin
diff -- test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py
@@ -0,0 +1,33 @@
+"""H200 per-commit coverage for the GLM-5.3-Flash high throughput recipe."""
+import unittest
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.glm53_flash_common import COMMON_SERVER_ARGS, _GLM53FlashH200Base
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
+register_cuda_ci(est_time=1200, stage="extra-b", runner_config="8-gpu-h200")
diff -- python/sglang/test/glm53_flash_common.py
@@ -0,0 +1,57 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py` added +42/-0; `test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py` added +33/-0; `python/sglang/test/glm53_flash_common.py` added +57/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_glm53_flash_h200_low_latency.py`, `test/registered/e2e/models/test_glm53_flash_h200_high_throughput.py`, `python/sglang/test/glm53_flash_common.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45154 - [Feat] glm-5.3: Render GLM-5.3 and GLM-5.3-Flash chat prompts with a Python chat template

- 链接: https://github.com/sgl-project/sglang/pull/45154
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/parser/glm53_chat_template.py`, `test/registered/unit/parser/test_glm53_chat_template.py`；关联提交 `ca473ef3e437`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1438/-6，可读 patch 1554 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/parser/test_glm53_chat_template.py` added +645/-0 (645 lines); hunks: -0,0 +1,645; symbols: _render, _glm53_like_template, _hf_config, _tiny_tokenizer，涉及 `_render, _glm53_like_template, _hf_config`；`python/sglang/srt/parser/glm53_chat_template.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: _get, _first, _string, _is_iterable，涉及 `_get, _first, _string`。
- 代码 diff 细节:
  - `test/registered/unit/parser/test_glm53_chat_template.py` added +645/-0 (645 lines); hunks: -0,0 +1,645; symbols: _render, _glm53_like_template, _hf_config, _tiny_tokenizer
  - `python/sglang/srt/parser/glm53_chat_template.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: _get, _first, _string, _is_iterable
- 关键代码摘录:

```diff
diff -- test/registered/unit/parser/test_glm53_chat_template.py
@@ -0,0 +1,645 @@
+"""GLM-5.3 / GLM-5.3-Flash Python chat templates.
+The expected prompts below were rendered with the checkpoints' chat_template.jinja.
+Set SGLANG_TEST_GLM53_CHECKPOINT / SGLANG_TEST_GLM53_FLASH_CHECKPOINT to model
+directories to also compare against their Jinja templates directly.
+"""
+import inspect
diff -- python/sglang/srt/parser/glm53_chat_template.py
@@ -0,0 +1,438 @@
+# Adapted from the GLM-5.3 / GLM-5.3-Flash reference chat_template.py by Z.ai.
+"""Python version of the GLM-5.3 and GLM-5.3-Flash chat templates.
+The two templates are the same apart from the multimodal block, so a single
+renderer serves both. The output is byte-identical to the Jinja templates.
+Where a template fails on malformed input, the renderer fails at the same
+point, raising ``ValueError`` for Jinja's ``UndefinedError`` and the very
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/parser/test_glm53_chat_template.py` added +645/-0
  - runtime: `python/sglang/srt/parser/glm53_chat_template.py` added +438/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/parser/test_glm53_chat_template.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45326 - [Doc] cookbook: add TPU7x recipe for GLM-5.3-Flash

- 链接: https://github.com/sgl-project/sglang/pull/45326
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `c1c287a42928`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+155/-17，可读 patch 334 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +118/-15 (133 lines); hunks: -1,15 +1,24; -41,6 +50,7 @@ export const config = {；`docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +21/-0 (21 lines); hunks: -210,6 +210,27 @@ export const benchmarks = [；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +16/-2 (18 lines); hunks: -1,6 +1,6; -20,14 +20,24 @@ For the listed NVIDIA hardware, the deployment panel can ren...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +118/-15 (133 lines); hunks: -1,15 +1,24; -41,6 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +21/-0 (21 lines); hunks: -210,6 +210,27 @@ export const benchmarks = [
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +16/-2 (18 lines); hunks: -1,6 +1,6; -20,14 +20,24 @@ For the listed NVIDIA hardware, the deployment panel can ren...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -1,15 +1,24 @@
-  supportedHardware: ["b300", "gb300", "h100", "h200", "b200", "gb200", "mi355x"],
+  supportedHardware: ["b300", "gb300", "h100", "h200", "b200", "gb200", "mi355x", "tpu7x"],
+  // One TPU7x (Ironwood) host: 4 chips, 8 TensorCores, served by sglang-torchtpu.
+  hardware: [{ id: "tpu7x", label: "TPU7x", vram: "192GB", vendor: "tpu" }],
-        { id: "high-throughput", label: "High Throughput", subtitle: "Spec decode off" },
+        {
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx
@@ -210,6 +210,27 @@ export const benchmarks = [
+  {
+    match: { hw: "tpu7x", strategy: "low-latency", quant: "fp8" },
+    sglang_version: "sglang-torchtpu 46a6f50291",
+    latencyPercentile: "P50",
+    speed: [
+      {
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +118/-15; `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx` modified +21/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +16/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash-benchmarks.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #45513 - [Doc] cookbook: Add GLM-5.3 AgentX section and refresh with eight open InferenceX PRs

- 链接: https://github.com/sgl-project/sglang/pull/45513
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`；关联提交 `1689cb2d5262`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2698/-1040，可读 patch 1739 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` added +450/-0 (450 lines); hunks: -0,0 +1,450；`docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +71/-49 (120 lines); hunks: -1,37 +1,52; -226,18 +241,20 @@ export const agentx = {；`docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +14/-1 (15 lines); hunks: -50,7 +50,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -64,6 +64,19 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` added +450/-0 (450 lines); hunks: -0,0 +1,450
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +71/-49 (120 lines); hunks: -1,37 +1,52; -226,18 +241,20 @@ export const agentx = {
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +14/-1 (15 lines); hunks: -50,7 +50,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -64,6 +64,19 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.3.jsx
@@ -0,0 +1,450 @@
+// GENERATED by the sa-infx-cookbook sync scripts — do not edit by hand.
+// Launch commands mirrored from SemiAnalysis InferenceX AgentX submissions
+// (SemiAnalysisAI/InferenceX main@6046414d2d1a plus open PRs #3930, #4333, #4341, #4342, #4343, #4344, #4346, #4350), with SA-specific settings removed.
+export const agentx = {
+ "model": "GLM-5.3",
+ "generatedOn": "2026-10-20",
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,37 +1,52 @@
-// (SemiAnalysisAI/InferenceX main@660b5a8dbda9 plus open PRs #3817, #4300, #4327, #4333, #4334), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@6046414d2d1a plus open PRs #3930, #4333, #4341, #4342, #4343, #4344, #4346, #4350), with SA-specific settings removed.
- "generatedOn": "2026-10-19",
+ "generatedOn": "2026-10-20",
-  "main": "660b5a8dbda948f1042f1f11da354b2d2a39e169",
+  "main": "6046414d2d1ad2fb17aa857f01fd3146f429b4fc",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -50,7 +50,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` added +450/-0; `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +71/-49; `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +14/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43774 - [Feat] glm5.3flash: Support padded CP BCG and prefix replay with PD/DFlash2

- 链接: https://github.com/sgl-project/sglang/pull/43774
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`, `test/registered/e2e/models/test_glm53_flash_b200.py`；关联提交 `ea226cf78267`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+398/-195，可读 patch 821 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +1/-25 (26 lines); hunks: -1,6 +1,6; -22,7 +22,6; symbols: TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2，涉及 `TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2`；`test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestGlm53CpBcgDflashPD, setUpClass, launch_lb, _prompt，涉及 `TestGlm53CpBcgDflashPD, setUpClass, launch_lb`；`python/sglang/srt/layers/cp/bcg/interleave_bcg.py` modified +18/-17 (35 lines); hunks: -1,8 +1,7; -27,16 +26,14 @@ def create(cls, runner):; symbols: create, allows_replay, supports, prepare，涉及 `create, allows_replay, supports`；`python/sglang/srt/layers/attention/graph_utils.py` modified +20/-3 (23 lines); hunks: -32,8 +32,23 @@ def _zero_padded_tokens(output, actual_tokens):; -56,9 +71,11 @@ def attention_input_scope(forward_batch, output, query_tokens...; symbols: _zero_padded_tokens, attention_query_tokens, attention_output_tokens, attention_input_scope，涉及 `_zero_padded_tokens, attention_query_tokens, attention_output_tokens`。
- 代码 diff 细节:
  - `test/registered/e2e/models/test_glm53_flash_b200.py` modified +1/-25 (26 lines); hunks: -1,6 +1,6; -22,7 +22,6; symbols: TestGLM53FlashB200HighThroughput, TestGLM53FlashB200DFlash2
  - `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` added +223/-0 (223 lines); hunks: -0,0 +1,223; symbols: TestGlm53CpBcgDflashPD, setUpClass, launch_lb, _prompt
  - `python/sglang/srt/layers/cp/bcg/interleave_bcg.py` modified +18/-17 (35 lines); hunks: -1,8 +1,7; -27,16 +26,14 @@ def create(cls, runner):; symbols: create, allows_replay, supports, prepare
  - `python/sglang/srt/layers/attention/graph_utils.py` modified +20/-3 (23 lines); hunks: -32,8 +32,23 @@ def _zero_padded_tokens(output, actual_tokens):; -56,9 +71,11 @@ def attention_input_scope(forward_batch, output, query_tokens...; symbols: _zero_padded_tokens, attention_query_tokens, attention_output_tokens, attention_input_scope
  - `python/sglang/srt/layers/cp/padding.py` modified +19/-0 (19 lines); hunks: -60,3 +60,22 @@ def pad_local_rows(x: torch.Tensor, metadata: Any, dim: int)...; symbols: pad_local_rows, attention_query_tokens, attention_output_tokens
- 关键代码摘录:

```diff
diff -- test/registered/e2e/models/test_glm53_flash_b200.py
@@ -1,6 +1,6 @@
-Runs the Low Latency, DFlash2, and High Throughput TP4 recipes on four B200
+Runs the Low Latency and High Throughput TP4 recipes on four B200
@@ -22,7 +22,6 @@
-DFLASH2_DRAFT_MODEL_PATH = "incoai/GLM-5.3-Flash-DFlash2"
@@ -118,28 +117,5 @@ class TestGLM53FlashB200HighThroughput(
-class TestGLM53FlashB200DFlash2(
diff -- test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py
@@ -0,0 +1,223 @@
+"""GLM CP4/BCG prefill -> TP4 DFlash2 decode, with padding and cached prefixes."""
+import unittest
+import requests
+from transformers import AutoTokenizer
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
diff -- python/sglang/srt/layers/cp/bcg/interleave_bcg.py
@@ -1,8 +1,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models/test_glm53_flash_b200.py` modified +1/-25; `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` added +223/-0
  - runtime: `python/sglang/srt/layers/cp/bcg/interleave_bcg.py` modified +18/-17; `python/sglang/srt/layers/attention/graph_utils.py` modified +20/-3; `python/sglang/srt/layers/cp/padding.py` modified +19/-0; `python/sglang/srt/layers/cp/base.py` modified +17/-0; `python/sglang/srt/layers/cp/interleave.py` modified +12/-2; `python/sglang/srt/layers/radix_attention.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models/test_glm53_flash_b200.py`, `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45642 - [Doc] [NPU] cookbook: add A3 deployment scenarios to GLM-5.2

- 链接: https://github.com/sgl-project/sglang/pull/45642
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `d1bbcbdc0db5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+17/-4，可读 patch 51 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +2/-2 (4 lines); hunks: -101,7 +101,7 @@ sgl-eval run aime25 \\; -291,7 +291,7 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +15/-2 (17 lines); hunks: -49,10 +49,10 @@ Use a Linux host with the Ascend driver and a compatible CAN...; -188,6 +188,19 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +2/-2 (4 lines); hunks: -101,7 +101,7 @@ sgl-eval run aime25 \\; -291,7 +291,7 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +15/-2 (17 lines); hunks: -49,10 +49,10 @@ Use a Linux host with the Ascend driver and a compatible CAN...; -188,6 +188,19 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -101,7 +101,7 @@ sgl-eval run aime25 \\
-    a3: "quay.io/ascend/sglang:cann9.0.0-a3-v0.5.16",
+    a3: "quay.io/ascend/sglang:v0.5.22-cann9.1.0-a3",
@@ -291,7 +291,7 @@ sgl-eval run aime25 \\
-      commands: { python: router.command, docker: `docker run --network host --rm ${s.hw === "a5" ? "<your-compatible-950pr-dt-series-image>" : "quay.io/ascend/sglang:cann9.0.0-a3
+      commands: { python: router.command, docker: `docker run --network host --rm ${s.hw === "a5" ? "<your-compatible-950pr-dt-series-image>" : "quay.io/ascend/sglang:v0.5.22-cann
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -49,10 +49,10 @@ Use a Linux host with the Ascend driver and a compatible CANN / TorchNPU environ
-docker pull quay.io/ascend/sglang:cann9.0.0-a3-v0.5.16
+docker pull quay.io/ascend/sglang:v0.5.22-cann9.1.0-a3
-Run the following setup before copying the generated command (CANN 9.0.0). CPU tuning requires host privileges.
+Run the following setup before copying the generated command (CANN 9.1.0). CPU tuning requires host privileges.
@@ -188,6 +188,19 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
+- **Ascend NPU (A3 Series) topology.** One A3 node is 8 cards x 2 dies = **16 devices**, so every A3 recipe runs `--tp-size 16` per node. **Single Node** is PD mixed on one node;
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +2/-2; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +15/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46825 - [Doc] [AMD] cookbook: Add GLM-5.3 MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/46825
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；关联提交 `f854e3df13cd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+64/-1，可读 patch 79 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +64/-1 (65 lines); hunks: -131,6 +131,69 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....; -178,7 +241,7 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +64/-1 (65 lines); hunks: -131,6 +131,69 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....; -178,7 +241,7 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3...
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -131,6 +131,69 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3.jsx";
+### MI355X deployment measured with SemiAnalysis InferenceX
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4593](https://github.com/SemiAnalysisAI/Inf
+- **Container image.** `lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261025` (`sha256:bb3370918fb7fc4adce40d4192e61ad7dbccbc8159e2f6063318120d0bc0e949`, the image tested in Inferen
+- **Batch limits.** Set `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency. The commands below use concurrency 10 for TP4·EP4 and 4 for TP8·EP1.
+- **HiCache.** `--hicache-size` is the host tier in GB per rank, so 180 GB needs about 720 GB of host memory across the four ranks.
+'''bash TP4·EP4 (concurrency 4–16)
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +64/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47331 - [Doc] [AMD] cookbook: Add DCP4 to the GLM-5.2 MI355X MXFP4 high-throughput recipe

- 链接: https://github.com/sgl-project/sglang/pull/47331
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/src/snippets/configs/zai-org/glm-5.2.jsx`；关联提交 `56280587141d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+7/-7，可读 patch 49 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6 (12 lines); hunks: -107,7 +107,7 @@ sgl-eval run aime25 \\; -1269,9 +1269,9 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -186,7 +186,7 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6 (12 lines); hunks: -107,7 +107,7 @@ sgl-eval run aime25 \\; -1269,9 +1269,9 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1 (2 lines); hunks: -186,7 +186,7 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.2.jsx
@@ -107,7 +107,7 @@ sgl-eval run aime25 \\
-    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260923",
+    "mi355x|mxfp4": "lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261028",
@@ -1269,9 +1269,9 @@ sgl-eval run aime25 \\
-    // newer image (v0.5.20, see dockerImages["mi355x|mxfp4"]) than the FP8/BF16
-    // mi355x cells. Low-Latency uses validated TP8/EP1; High-Throughput uses
-    // validated TP4/EP4. Both use five-step MTP from InferenceX PR #2900.
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -186,7 +186,7 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
-- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260930`. Choose **Lo
+- **MTP / EAGLE speculative decoding on AMD.** Five-step MTP is validated for `amd/GLM-5.2-MXFP4` on MI355X with `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261028`. Choose **Lo
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.2.jsx` modified +6/-6; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.2.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47615 - [Doc] [AMD] cookbook: Add GLM-5.2 MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/47615
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `2e80af28577d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+90/-0，可读 patch 97 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +90/-0 (90 lines); hunks: -129,6 +129,96 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +90/-0 (90 lines); hunks: -129,6 +129,96 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5....
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -129,6 +129,96 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
+### MI355X deployment measured with SemiAnalysis InferenceX
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4064](https://github.com/SemiAnalysisAI/Inf
+Image: `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261028` (`sha256:2456fff6cfaffb822026d089a0629a4859c84d2448864ffd6d5fa4f945ef2c86`). Set `--max-running-requests` to twice the
+These commands match the InferenceX runs; the Deploy panel cells above are general-purpose starting points.
+'''bash TP8·EP1 (concurrency 1–4)
+SGLANG_OPT_USE_TOPK_V2=true \
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +90/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #46662 - [Doc] [AMD] GLM-5.3: Enable MTP on MI355X and add the agentic recipe with the AMD monokernel

- 链接: https://github.com/sgl-project/sglang/pull/46662
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3.jsx`；关联提交 `c117e31f9f6b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+80/-8，可读 patch 126 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +24/-7 (31 lines); hunks: -236,13 +236,23 @@ sgl-eval run aime25 \\; -1089,9 +1099,12 @@ sgl-eval run aime25 \\；`docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +56/-1 (57 lines); hunks: -194,6 +194,61 @@ python -m sglang.launch_server \; -241,7 +296,7 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +24/-7 (31 lines); hunks: -236,13 +236,23 @@ sgl-eval run aime25 \\; -1089,9 +1099,12 @@ sgl-eval run aime25 \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +56/-1 (57 lines); hunks: -194,6 +194,61 @@ python -m sglang.launch_server \; -241,7 +296,7 @@ python -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3.jsx
@@ -236,13 +236,23 @@ sgl-eval run aime25 \\
-          disable: { hw: ["mi355x", "mi325x", "mi300x"] },
-          disableReason: "MTP/EAGLE speculative decoding is not yet validated on AMD ROCm (MI300X/MI325X/MI355X): the gfx950 spec-decode draft kernel is not yet validated and at -
+          disable: [
+            { when: { hw: ["mi325x", "mi300x"] },
+              reason: "Not validated on MI300X/MI325X." },
+            { when: { hw: ["mi355x"], quant: ["bf16"] },
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -194,6 +194,61 @@ python -m sglang.launch_server \
+### MI355X FP8 deployment with the AMD monokernel
+Official FP8 checkpoint `zai-org/GLM-5.3` with EAGLE MTP, an FP8 E4M3 KV cache, and the AMD monokernel on MI355X, measured with the InferenceX AgentX harness ([InferenceX #4829](h
+- **Checkpoint.** The monokernel accepts only FP8 block-128 weights. With the MXFP4 checkpoint of the [recipe above](#mi355x-deployment-measured-with-semianalysis-inferencex), `--
+- **Monokernel.** `--enable-amd-monokernel` runs the target model's verify step on the gfx950 monokernel when one or two requests are running (4 or 8 tokens a step). Larger steps
+- **KV cache.** Keep `--kv-cache-dtype fp8_e4m3`. The monokernel also accepts the BF16 cache, but BF16 KV slows the DSA prefill and raises TTFT on long agentic prompts.
+- **Container image.** Use `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261105` or a later MI35x image. Its SGLang pins sgl-amd-mono [`e52803f9`](https://github.com/sgl-project/s
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3.jsx` modified +24/-7; `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +56/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47893 - [Perf] [NVIDIA] glm5_next: Run the fused KDA decode kernel at 8 and 16 heads per rank

- 链接: https://github.com/sgl-project/sglang/pull/47893
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `644dd3ac4ae9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+353/-45，可读 patch 734 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +98/-3 (101 lines); hunks: -1,4 +1,5; -7,6 +8,7; symbols: swiglu_clamped, __init__, _prepare_fused_decode, forward_qkvbfg，涉及 `swiglu_clamped, __init__, _prepare_fused_decode`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +98/-3 (101 lines); hunks: -1,4 +1,5; -7,6 +8,7; symbols: swiglu_clamped, __init__, _prepare_fused_decode, forward_qkvbfg
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -1,4 +1,5 @@
+import math
@@ -7,6 +8,7 @@
+from sglang.kernels.ops.attention import kda_fused_decode
@@ -110,7 +112,7 @@
-from sglang.srt.models.utils import WeightsMapper
+from sglang.srt.models.utils import WeightsMapper, bind_or_assign
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +98/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48807 - [Test] [Ascend] npu: GLM-5.3 1P1D accuracy cases + weekday gsm8k

- 链接: https://github.com/sgl-project/sglang/pull/48807
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py`；关联提交 `5c4244400236`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+347/-129，可读 patch 1093 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` renamed +70/-37 (107 lines); hunks: -5,7 +5,7; -16,7 +16,7; symbols: TestNPUGLM5_2_W8A8_2P2D_DCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_dcp_gpqa, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa，涉及 `TestNPUGLM5_2_W8A8_2P2D_DCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_dcp_gpqa`；`test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` renamed +59/-36 (95 lines); hunks: -5,7 +5,7; -16,7 +16,7; symbols: TestNPUGLM5_2_W8A8_2P2D_PCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_pcp_gpqa, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa，涉及 `TestNPUGLM5_2_W8A8_2P2D_PCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_pcp_gpqa`；`test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` renamed +25/-17 (42 lines); hunks: -6,7 +6,7; -17,7 +17,7; symbols: TestNPUGLM_5_2_W8A8_16P_GPQA, TestNPUGLM_5_3_W8A8_16P_GPQA, test_npu_glm_5_2_w8a8_16p_gpqa, test_npu_glm_5_3_w8a8_16p_gpqa，涉及 `TestNPUGLM_5_2_W8A8_16P_GPQA, TestNPUGLM_5_3_W8A8_16P_GPQA, test_npu_glm_5_2_w8a8_16p_gpqa`；`test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py` renamed +3/-3 (6 lines); hunks: -169,10 +169,10; -187,7 +187,7 @@ class TestNPUGLM5_3_W8A8_2P2D_32P_In128k_Out1k_Prefix90_20ms(; symbols: TestNPUGLM5_3_W8A8_2P2D_32P_In128k_Out1k_Prefix90_20ms, TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms, test_npu_glm_5_3_w8a8_2p2d_32p_in128k_out1k_prefix90_20ms, test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms，涉及 `TestNPUGLM5_3_W8A8_2P2D_32P_In128k_Out1k_Prefix90_20ms, TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms, test_npu_glm_5_3_w8a8_2p2d_32p_in128k_out1k_prefix90_20ms`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` renamed +70/-37 (107 lines); hunks: -5,7 +5,7; -16,7 +16,7; symbols: TestNPUGLM5_2_W8A8_2P2D_DCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_dcp_gpqa, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` renamed +59/-36 (95 lines); hunks: -5,7 +5,7; -16,7 +16,7; symbols: TestNPUGLM5_2_W8A8_2P2D_PCP_GPQA, TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_2_w8a8_2p2d_pcp_gpqa, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` renamed +25/-17 (42 lines); hunks: -6,7 +6,7; -17,7 +17,7; symbols: TestNPUGLM_5_2_W8A8_16P_GPQA, TestNPUGLM_5_3_W8A8_16P_GPQA, test_npu_glm_5_2_w8a8_16p_gpqa, test_npu_glm_5_3_w8a8_16p_gpqa
  - `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py` renamed +3/-3 (6 lines); hunks: -169,10 +169,10; -187,7 +187,7 @@ class TestNPUGLM5_3_W8A8_2P2D_32P_In128k_Out1k_Prefix90_20ms(; symbols: TestNPUGLM5_3_W8A8_2P2D_32P_In128k_Out1k_Prefix90_20ms, TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms, test_npu_glm_5_3_w8a8_2p2d_32p_in128k_out1k_prefix90_20ms, test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py
@@ -5,7 +5,7 @@
-    GLM_5_2_W8A8_MODEL_PATH,
+    GLM_5_3_W8A8_MODEL_PATH,
@@ -16,7 +16,7 @@
-GLM_5_2_DCP_PD_SEP_PREFILL_ENVS = {
+GLM_5_3_DCP_PD_SEP_PREFILL_ENVS = {
@@ -28,7 +28,7 @@
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py
@@ -5,7 +5,7 @@
-    GLM_5_2_W8A8_MODEL_PATH,
+    GLM_5_3_W8A8_MODEL_PATH,
@@ -16,7 +16,7 @@
-GLM_5_2_PCP_PD_SEP_PREFILL_ENVS = {
+GLM_5_3_PCP_PD_SEP_PREFILL_ENVS = {
@@ -28,7 +28,7 @@
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py
@@ -6,7 +6,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` renamed +70/-37; `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` renamed +59/-36; `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` renamed +25/-17; `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py` renamed +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49071 - [Doc] GLM-5.3-Flash: Add B300 TP4 AgentX tuning results

- 链接: https://github.com/sgl-project/sglang/pull/49071
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；关联提交 `7bd413016839`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+81/-0，可读 patch 88 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +81/-0 (81 lines); hunks: -183,6 +183,87 @@ Keep the prefix cache enabled for every strategy.。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +81/-0 (81 lines); hunks: -183,6 +183,87 @@ Keep the prefix cache enabled for every strategy.
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -183,6 +183,87 @@ Keep the prefix cache enabled for every strategy.
+### Tune B300 TP4 for long-context agent traffic
+For long-context agent workloads with prefix reuse, tune the prefill interval together with the KV/KDA memory split. On **four NVIDIA B300 GPUs with TP4 and FP8 weights**, the con
+| Parameter | Baseline | Tuned |
+| --- | --- | --- |
+| `--prefill-decode-interval` | `0` | `1` |
+| `--chunked-prefill-size` | `16384` | `16384` |
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +81/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49614 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX GLM-5.2 MXFP4 MTP curve on MI35x

- 链接: https://github.com/sgl-project/sglang/pull/49614
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py`；关联提交 `7e9c55927f14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+150/-0，可读 patch 162 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: TestGLM52MXFP4AgentXMI35x, test_agentx_point，涉及 `TestGLM52MXFP4AgentXMI35x, test_agentx_point`。
- 代码 diff 细节:
  - `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` added +43/-0 (43 lines); hunks: -0,0 +1,43; symbols: TestGLM52MXFP4AgentXMI35x, test_agentx_point
- 关键代码摘录:

```diff
diff -- test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py
@@ -0,0 +1,43 @@
+"""MI35x InferenceX AgentX curve for GLM-5.2 MXFP4 with EAGLE MTP, one point per
+run.
+Runs the point AGENTX_POINT (``tp8-c1``, ``tp4-c16``, ``tp4-dcp4-c48``, ...) of
+InferenceX's ``glm5.2-fp4-mi355x-sglang-agentic-mtp`` row against this checkout;
+see ``sglang.test.agentx_common``. The row has three arms: TP8 on GPU KV, TP4
+with HiCache host-DRAM offload, and TP4 with DCP4. Both TP4 arms have a c16
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` added +43/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50018 - [Perf] model_overrides: Default GLM-5.3-Flash to an agentic Mamba pool split

- 链接: https://github.com/sgl-project/sglang/pull/50018
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/glm5_next.py`；关联提交 `36027fd1529e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+85/-0，可读 patch 99 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/glm5_next.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: _glm5_next_overrides，涉及 `_glm5_next_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/glm5_next.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: _glm5_next_overrides
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/glm5_next.py
@@ -0,0 +1,32 @@
+"""Config-time override declarations for glm5_next."""
+from typing import Any, Dict
+from sglang.srt.arg_groups.model_override_base import (
+    _register_for,
+    resolving_view,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/glm5_next.py` added +32/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50041 - [Doc] cookbook: Pin GLM-5.3-Flash high-throughput recipes to mamba ratio 0.9

- 链接: https://github.com/sgl-project/sglang/pull/50041
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `353ab94207c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+7/-1，可读 patch 57 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-0 (6 lines); hunks: -905,6 +905,7 @@ sgl-eval run gsm8k \\; -985,6 +986,7 @@ sgl-eval run gsm8k \\；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1 (2 lines); hunks: -101,7 +101,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/gl...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-0 (6 lines); hunks: -905,6 +905,7 @@ sgl-eval run gsm8k \\; -985,6 +986,7 @@ sgl-eval run gsm8k \\
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1 (2 lines); hunks: -101,7 +101,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/gl...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -905,6 +905,7 @@ sgl-eval run gsm8k \\
+        "--mamba-full-memory-ratio 0.9",
@@ -985,6 +986,7 @@ sgl-eval run gsm8k \\
+        "--mamba-full-memory-ratio 0.9",
@@ -1155,6 +1157,7 @@ sgl-eval run gsm8k \\
+        "--mamba-full-memory-ratio 0.9",
@@ -1296,6 +1299,7 @@ sgl-eval run gsm8k \\
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -101,7 +101,7 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.3-flash-benchmar
-Generated commands leave `--mamba-full-memory-ratio` at its `0.9` default, which is a generic starting point rather than a workload-tuned split: too low starves the KDA state pool
+GLM-5.3-Flash defaults to `--mamba-full-memory-ratio 0.25` with `--mamba-radix-cache-strategy extra_buffer_lazy`: a small KDA state pool and a large KV pool, so multi-turn agent s
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +6/-0; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50456 - [Doc] [AMD] cookbook: Refresh GLM-5.2 MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/50456
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `263011ca42cb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+16/-14，可读 patch 93 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +16/-14 (30 lines); hunks: -131,29 +131,31 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -166,11 +168,11 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +16/-14 (30 lines); hunks: -131,29 +131,31 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -166,11 +168,11 @@ python -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -131,29 +131,31 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4064](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4748](https://github.com/SemiAnalysisAI/Inf
-Image: `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261028` (`sha256:2456fff6cfaffb822026d089a0629a4859c84d2448864ffd6d5fa4f945ef2c86`). Set `--max-running-requests` to twice the
+Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261113` (`sha256:d4bb5c35e50960e209341f5f9b5e01564f31c9dbfc86a499bfba0c6e8664fd26`). Set `--max-running-requests` to twice the
-'''bash TP8·EP1 (concurrency 1–4)
+'''bash TP8·EP1 with Gluon target MoE (concurrency 1–2)
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +16/-14
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49089 - [Feat] glm5.3flash: Allow PD prefill CP with native MTP or without speculative decoding

- 链接: https://github.com/sgl-project/sglang/pull/49089
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`；关联提交 `4167502ea57f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+59/-10，可读 patch 116 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` modified +57/-8 (65 lines); hunks: -1,4 +1,4; -12,7 +12,7; symbols: TestGlm53CpBcgDflashPD, speculative_args, setUpClass, _prefill_graph_passes，涉及 `TestGlm53CpBcgDflashPD, speculative_args, setUpClass`；`python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py` modified +2/-2 (4 lines); hunks: -93,13 +93,13 @@ def resolve_cp_tp_group_sharing(server_args: Any, model: Any...; symbols: resolve_cp_tp_group_sharing，涉及 `resolve_cp_tp_group_sharing`。
- 代码 diff 细节:
  - `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` modified +57/-8 (65 lines); hunks: -1,4 +1,4; -12,7 +12,7; symbols: TestGlm53CpBcgDflashPD, speculative_args, setUpClass, _prefill_graph_passes
  - `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py` modified +2/-2 (4 lines); hunks: -93,13 +93,13 @@ def resolve_cp_tp_group_sharing(server_args: Any, model: Any...; symbols: resolve_cp_tp_group_sharing
- 关键代码摘录:

```diff
diff -- test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py
@@ -1,4 +1,4 @@
-"""GLM CP4/BCG prefill -> TP4 DFlash2 decode, with padding and cached prefixes."""
+"""GLM CP4/BCG prefill -> TP4 decode with DFlash2 or MTP, with padding and cached prefixes."""
@@ -12,7 +12,7 @@
-register_cuda_ci(est_time=900, stage="extra-b", runner_config="8-gpu-b300")
+register_cuda_ci(est_time=1800, stage="extra-b", runner_config="8-gpu-b300")
@@ -23,10 +23,6 @@
diff -- python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py
@@ -93,13 +93,13 @@ def resolve_cp_tp_group_sharing(server_args: Any, model: Any) -> None:
+            # Decode pairs with this prefill as plain TP whether it runs no
+            # speculation or one of the algorithms the check above admits.
-                "speculative-algorithm != DFLASH": cfg.speculative_algorithm
-                != "DFLASH",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py` modified +57/-8
  - runtime: `python/sglang/srt/arg_groups/cp_tp_group_sharing_hook.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/disaggregation/test_glm53_cp_bcg_dflash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #45655 - [Doc] [NPU] cookbook: add A3 deployment scenarios to GLM-5.1

- 链接: https://github.com/sgl-project/sglang/pull/45655
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx`, `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx`；关联提交 `2605373abbdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+299/-3，可读 patch 326 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx` added +254/-0 (254 lines); hunks: -0,0 +1,254；`docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +45/-3 (48 lines); hunks: -1,7 +1,7; -24,17 +24,59 @@ This section provides deployment configurations optimized fo...。
- 代码 diff 细节:
  - `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx` added +254/-0 (254 lines); hunks: -0,0 +1,254
  - `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +45/-3 (48 lines); hunks: -1,7 +1,7; -24,17 +24,59 @@ This section provides deployment configurations optimized fo...
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx
@@ -0,0 +1,254 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+//
+// Ascend NPU (Atlas 800I A3) deployments for GLM-5.1. The GPU recipes on the
+// same page still come from the legacy generator (glm-51-deployment.jsx); this
+// config only carries the A3 cells, so it can fold into a config-driven
diff -- docs/cookbook/autoregressive/GLM/GLM-5.1.mdx
@@ -1,7 +1,7 @@
-    description: "Deploy GLM-5.1 with SGLang on NVIDIA H100/H200/B300/GB300 and AMD MI300X/MI325X/MI355X."
+    description: "Deploy GLM-5.1 with SGLang on NVIDIA H100/H200/B300/GB300, AMD MI300X/MI325X/MI355X, and Ascend Atlas 800I A3 NPUs."
@@ -24,17 +24,59 @@ This section provides deployment configurations optimized for different hardware
-**Interactive Command Generator**: Use the configuration selector below to automatically generate the appropriate deployment command for your hardware platform, quantization metho
+**Interactive Command Generator**: Use the configuration selector below to automatically generate the appropriate deployment command for your hardware platform, quantization metho
+import { Deployment } from '/src/snippets/_deployment.jsx'
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx` added +254/-0; `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` modified +45/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/zai-org/glm-5.1-ascend.jsx`, `docs/cookbook/autoregressive/GLM/GLM-5.1.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #50678 - [Doc] [AMD] cookbook: Run the GLM-5.3 MI355X AgentX TP4 command with write-back HiCache

- 链接: https://github.com/sgl-project/sglang/pull/50678
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；关联提交 `488889009d07`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-4，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +8/-4 (12 lines); hunks: -133,15 +133,18 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -160,9 +163,10 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +8/-4 (12 lines); hunks: -133,15 +133,18 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -160,9 +163,10 @@ python -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -133,15 +133,18 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4593](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4593](https://github.com/SemiAnalysisAI/Inf
-- **HiCache.** `--hicache-size` is the host tier in GB per rank, so 180 GB needs about 720 GB of host memory across the four ranks.
+- **HiCache.** `--hicache-size` is the host tier in GB per rank, so 180 GB needs about 720 GB of host memory across the four ranks. With `--hicache-write-policy write_back`, a pag
+- **TreeCore backend.** Set `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python` with write-back. Each rank picks the Rust or the Python TreeCore on its own, and the two fold the write
+- **Prefill CUDA graphs.** TP4·EP4 captures prefill with `--cuda-graph-backend-prefill breakable`. TP8·EP1 keeps eager prefill: in this image, aiter `gemm_afp4wfp4` returns non-fi
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +8/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #43305 - [Feat] [NPU] glm5: Support GLM-5.3-Flash on Ascend A3/A5

- 链接: https://github.com/sgl-project/sglang/pull/43305
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py`, `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`；关联提交 `5b35f1badbd6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1347/-125，可读 patch 2129 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +27/-0 (27 lines); hunks: -126,6 +126,7; -242,6 +243,7 @@ def __init__(; symbols: __init__, Glm5NextForConditionalGeneration, register_modelslim_projection_aliases，涉及 `__init__, Glm5NextForConditionalGeneration, register_modelslim_projection_aliases`；`python/sglang/srt/models/glm5_next_nextn.py` modified +3/-0 (3 lines); hunks: -70,6 +70,9 @@ def _resolve_nextn_quant_config(self, config, quant_config):; symbols: _resolve_nextn_quant_config, __init__，涉及 `_resolve_nextn_quant_config, __init__`；`python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: _npu_image_patchify, _npu_video_patchify, npu_apply_glm5_next_preprocess_patch，涉及 `_npu_image_patchify, _npu_video_patchify, npu_apply_glm5_next_preprocess_patch`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +27/-0 (27 lines); hunks: -126,6 +126,7; -242,6 +243,7 @@ def __init__(; symbols: __init__, Glm5NextForConditionalGeneration, register_modelslim_projection_aliases
  - `python/sglang/srt/models/glm5_next_nextn.py` modified +3/-0 (3 lines); hunks: -70,6 +70,9 @@ def _resolve_nextn_quant_config(self, config, quant_config):; symbols: _resolve_nextn_quant_config, __init__
  - `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: _npu_image_patchify, _npu_video_patchify, npu_apply_glm5_next_preprocess_patch
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -126,6 +126,7 @@
+from sglang.srt.utils import is_npu
@@ -242,6 +243,7 @@ def __init__(
+            layer_norm_eps=rms_norm_eps,
@@ -1306,6 +1308,16 @@ class Glm5NextForConditionalGeneration(nn.Module):
+            **(
+                {
diff -- python/sglang/srt/models/glm5_next_nextn.py
@@ -70,6 +70,9 @@ def _resolve_nextn_quant_config(self, config, quant_config):
+        Glm5NextForConditionalGeneration.register_modelslim_projection_aliases(
+            quant_config
+        )
diff -- python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py
@@ -0,0 +1,54 @@
+"""NPU-safe patch extraction for Transformers GLM5-Next processors.
+The generated Transformers GLM5-Next image and video processors materialize
+9- and 10-dimensional tensors in ``patchify``. Ascend's ``aclnnPermute`` supports
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +27/-0; `python/sglang/srt/models/glm5_next_nextn.py` modified +3/-0; `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py` added +54/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`, `python/sglang/srt/models/glm5_next_nextn.py`, `python/sglang/srt/hardware_backend/npu/modules/glm5_next_processor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50965 - [Test] [Ascend] npu: Rotate GLM-5.3 DCP/PCP accuracy suites by date parity and disable EPLB

- 链接: https://github.com/sgl-project/sglang/pull/50965
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；关联提交 `6a31888b3304`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+197/-109，可读 patch 488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +26/-24 (50 lines); hunks: -123,16 +123,17; -193,16 +194,17; symbols: TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa，涉及 `TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa`；`test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +26/-24 (50 lines); hunks: -124,16 +124,17; -192,16 +193,17; symbols: TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa，涉及 `TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +26/-24 (50 lines); hunks: -123,16 +123,17; -193,16 +194,17; symbols: TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +26/-24 (50 lines); hunks: -124,16 +124,17; -192,16 +193,17; symbols: TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py
@@ -123,16 +123,17 @@
-    # EPLB
-    "--enable-eplb",
-    "--expert-distribution-recorder-mode",
-    "stat",
-    "--ep-num-redundant-experts",
-    16,
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py
@@ -124,16 +124,17 @@
-    # EPLB
-    "--enable-eplb",
-    "--expert-distribution-recorder-mode",
-    "stat",
-    "--ep-num-redundant-experts",
-    16,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +26/-24; `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +26/-24
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #51172 - [Doc] [AMD] cookbook: Add the GLM-5.3-Flash MI300X and MI325X AgentX commands from InferenceX

- 链接: https://github.com/sgl-project/sglang/pull/51172
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；关联提交 `9aa3b9e33816`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+121/-1，可读 patch 142 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +121/-1 (122 lines); hunks: -1,6 +1,6; -20,6 +20,8 @@ For the listed NVIDIA hardware, the deployment panel can rende...。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +121/-1 (122 lines); hunks: -1,6 +1,6; -20,6 +20,8 @@ For the listed NVIDIA hardware, the deployment panel can rende...
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -1,6 +1,6 @@
-description: "Deploy GLM-5.3-Flash with SGLang using recipes for H100, H200, B200, B300, GB200, GB300, MI355X, and TPU7x, with MTP and multimodal serving, plus Ascend A3 and 950PR
+description: "Deploy GLM-5.3-Flash with SGLang using recipes for H100, H200, B200, B300, GB200, GB300, MI300X, MI325X, MI355X, and TPU7x, with MTP and multimodal serving, plus Asc
@@ -20,6 +20,8 @@ For the listed NVIDIA hardware, the deployment panel can render a complete `dock
+For MI300X and MI325X, use the `lmsysorg/sglang:v0.5.22-rocm10-mi30x` image and the launch commands in [MI300X and MI325X deployment measured with SemiAnalysis InferenceX](#mi300x
@@ -112,6 +114,124 @@ import { Playground } from "/src/snippets/_playground.jsx";
+## Agentic Long-Context Deployment
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +121/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #47047 - [Fix] glm5_next: Gather DFlash aux hidden states for every scattered MoE all-to-all backend

- 链接: https://github.com/sgl-project/sglang/pull/47047
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py`；关联提交 `448764da636a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+71/-10，可读 patch 143 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +18/-10 (28 lines); hunks: -33,6 +33,7; -57,6 +58,7; symbols: __init__, get_input_embeddings, _captures_attn_tp_slices, _prepare_aux_hidden_state，涉及 `__init__, get_input_embeddings, _captures_attn_tp_slices`；`test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py` modified +47/-0 (47 lines); hunks: -5,6 +5,9; -13,8 +16,16; symbols: test_dflash_contracts_mhc_hidden_state_without_residual, test_capture_after_a_rank_row_moe_gathers_only_split_rows, batch，涉及 `test_dflash_contracts_mhc_hidden_state_without_residual, test_capture_after_a_rank_row_moe_gathers_only_split_rows, batch`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +18/-10 (28 lines); hunks: -33,6 +33,7; -57,6 +58,7; symbols: __init__, get_input_embeddings, _captures_attn_tp_slices, _prepare_aux_hidden_state
  - `test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py` modified +47/-0 (47 lines); hunks: -5,6 +5,9; -13,8 +16,16; symbols: test_dflash_contracts_mhc_hidden_state_without_residual, test_capture_after_a_rank_row_moe_gathers_only_split_rows, batch
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -33,6 +33,7 @@
+    TokenAxis,
@@ -57,6 +58,7 @@
+    is_moe_input_scattered_across_dp_ranks,
@@ -1175,19 +1177,19 @@ def __init__(
-        if (
-            get_moe_a2a_backend().is_deepep()
diff -- test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py
@@ -5,6 +5,9 @@
+Under a MoE that runs on each rank's attention-TP rows, the capture is gathered
+over attention TP only for a batch whose captured rows are on those slices.
@@ -13,8 +16,16 @@
+from sglang.srt.layers.layer_boundary import (
+    append_stages,
+    declare_attn,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +18/-10
  - tests: `test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py` modified +47/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/layer_boundary/test_glm5_next_dflash_capture.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50906 - [Feat] glm5_next: Support LayerNorm sequence parallelism

- 链接: https://github.com/sgl-project/sglang/pull/50906
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/models/test_glm5_next_layernorm_sp.py`；关联提交 `cb337923d576`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+346/-16，可读 patch 491 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/models/test_glm5_next_layernorm_sp.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: _rank1_group, reduce_scatter, _layer, _run_attn_sp，涉及 `_rank1_group, reduce_scatter, _layer`；`python/sglang/srt/models/glm5_next.py` modified +84/-11 (95 lines); hunks: -24,13 +24,15; -52,6 +54,7; symbols: forward, _run_attn, _run_attn_sp，涉及 `forward, _run_attn, _run_attn_sp`。
- 代码 diff 细节:
  - `test/registered/unit/models/test_glm5_next_layernorm_sp.py` added +181/-0 (181 lines); hunks: -0,0 +1,181; symbols: _rank1_group, reduce_scatter, _layer, _run_attn_sp
  - `python/sglang/srt/models/glm5_next.py` modified +84/-11 (95 lines); hunks: -24,13 +24,15; -52,6 +54,7; symbols: forward, _run_attn, _run_attn_sp
- 关键代码摘录:

```diff
diff -- test/registered/unit/models/test_glm5_next_layernorm_sp.py
@@ -0,0 +1,181 @@
+from functools import partial
+from types import SimpleNamespace
+from unittest.mock import MagicMock, patch
+import torch
+from sglang.srt.layers.layer_boundary import AttentionInputs, get_attn_tp_context
+from sglang.srt.models import glm5_next
diff -- python/sglang/srt/models/glm5_next.py
@@ -24,13 +24,15 @@
+from sglang.srt.layers import layernorm_sp
+    AttentionInputs,
@@ -52,6 +54,7 @@
+from sglang.srt.layers.moe import post_experts_output_is_complete
@@ -118,6 +121,7 @@
+    get_forward,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/models/test_glm5_next_layernorm_sp.py` added +181/-0
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +84/-11
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_glm5_next_layernorm_sp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52484 - [CI] [NPU] test: Collect pod logs on failure and add L3 Mooncake HiCache to the GLM-5.3 PCP GPQA case

- 链接: https://github.com/sgl-project/sglang/pull/52484
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；关联提交 `2be81e0ddc57`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+776/-291，可读 patch 1482 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +84/-21 (105 lines); hunks: -1,12 +1,21; -37,6 +46,19; symbols: TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, setUpClass, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa，涉及 `TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, setUpClass, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +84/-21 (105 lines); hunks: -1,12 +1,21; -37,6 +46,19; symbols: TestNPUGLM5_3_W8A8_1P1D_PCP_GPQA, setUpClass, test_npu_glm_5_3_w8a8_1p1d_pcp_gpqa
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py
@@ -1,12 +1,21 @@
+import json
-from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
+    NIC_NAME,
+    get_mooncake_master_server_address,
+)
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +84/-21
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52460 - [Doc] [AMD] glm-5.2: PD disaggregation on MI355X with the Infera router

- 链接: https://github.com/sgl-project/sglang/pull/52460
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `3255a00b17c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+130/-0，可读 patch 137 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +130/-0 (130 lines); hunks: -221,6 +221,136 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +130/-0 (130 lines); hunks: -221,6 +221,136 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -221,6 +221,136 @@ sglang serve \
+### MI355X prefill/decode disaggregation with the Infera router
+MXFP4 checkpoint with EAGLE MTP on MI355X as prefill/decode disaggregation behind [Infera](https://github.com/AMD-AGI/Infera)'s KV-aware router, benchmarked in [SemiAnalysis Infer
+| Shape | Prefill | Decode | GPUs | Concurrency | Router `--decode-request-weight` |
+|---|---|---|---|---|---|
+| 1P1D | 1 × TP1·PP4 | TP8, DP attention 8 | 12 | 32–88 | `1000000` |
+| 1P + 4-GPU decode | 1 × TP1·PP4 | TP4, DP attention 4 | 8 | 64–80 | default (`0`) |
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +130/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53486 - [Doc] [AMD] GLM-5.3: Add the MI355X FP8 DCP4 recipe for concurrency 16-24

- 链接: https://github.com/sgl-project/sglang/pull/53486
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；关联提交 `6fb9096be004`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+69/-0，可读 patch 76 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +69/-0 (69 lines); hunks: -253,6 +253,75 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +69/-0 (69 lines); hunks: -253,6 +253,75 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -253,6 +253,75 @@ sglang serve \
+### MI355X FP8 high-concurrency deployment with DCP4
+Official FP8 checkpoint `zai-org/GLM-5.3` at concurrency 16 and 24 on one 8×MI355X node, measured with the InferenceX AgentX harness ([InferenceX #5168](https://github.com/SemiAna
+- **Decode context parallelism.** At TP8 every rank holds a full copy of the KV cache, so the pool stays near 3.3M tokens. From concurrency 16, the agentic working set no longer f
+- **KV cache.** The GPU pool holds the working set at DCP4, so these commands run without HiCache. Adding `--enable-hierarchical-cache --hicache-ratio 1.0` changed throughput by l
+- **Prefill.** Pass `--cuda-graph-backend-prefill disabled`: breakable prefill CUDA graphs fail with DCP larger than 1 on this image. The prefill delayer batches up to two long pr
+- **MTP.** EAGLE runs 3 steps with 4 draft tokens. 5 steps with 6 draft tokens slowed each decode step enough to cancel the higher acceptance length.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +69/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #49812 - [Fix] [AMD] deterministic: Batch-invariant mHC pre for GLM-5.3 on ROCm

- 链接: https://github.com/sgl-project/sglang/pull/49812
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `a8f2d96a8f64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+357/-5，可读 patch 431 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +7/-1 (8 lines); hunks: -13,6 +13,7; -978,7 +979,12 @@ def hc_ffn_post_pre(; symbols: hc_ffn_post_pre，涉及 `hc_ffn_post_pre`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +7/-1 (8 lines); hunks: -13,6 +13,7; -978,7 +979,12 @@ def hc_ffn_post_pre(; symbols: hc_ffn_post_pre
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -13,6 +13,7 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
@@ -978,7 +979,12 @@ def hc_ffn_post_pre(
-        if num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS:
+        # The fused boundary is used only up to a token count, so in batch-invariant
+        # mode a token's kernels would follow its batch size.
+        if (
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +7/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42795 - [Fix] lora: Correct GLM-5.3 Flash projection dimensions

- 链接: https://github.com/sgl-project/sglang/pull/42795
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `e4da960392eb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+49/-0，可读 patch 83 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +11/-0 (11 lines); hunks: -74,6 +74,7; -1412,6 +1413,16 @@ class Glm5NextForConditionalGeneration(nn.Module):; symbols: Glm5NextForConditionalGeneration, get_hidden_dim, register_modelslim_projection_aliases，涉及 `Glm5NextForConditionalGeneration, get_hidden_dim, register_modelslim_projection_aliases`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +11/-0 (11 lines); hunks: -74,6 +74,7; -1412,6 +1413,16 @@ class Glm5NextForConditionalGeneration(nn.Module):; symbols: Glm5NextForConditionalGeneration, get_hidden_dim, register_modelslim_projection_aliases
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -74,6 +74,7 @@
+from sglang.srt.lora.utils import get_default_hidden_dim
@@ -1412,6 +1413,16 @@ class Glm5NextForConditionalGeneration(nn.Module):
+    def get_hidden_dim(self, module_name: str, layer_idx: int):
+        if self.config.is_kda_layer(layer_idx):
+            linear = self.config.linear_attn_config
+            width = linear["num_heads"] * linear["head_dim"]
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54225 - [Doc] [AMD] GLM-5.3: Align the MI355X FP8 C1-C10 recipes with InferenceX #5168

- 链接: https://github.com/sgl-project/sglang/pull/54225
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；关联提交 `980770a30621`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+58/-13，可读 patch 121 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +58/-13 (71 lines); hunks: -200,62 +200,107 @@ python -m sglang.launch_server \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +58/-13 (71 lines); hunks: -200,62 +200,107 @@ python -m sglang.launch_server \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -200,62 +200,107 @@ python -m sglang.launch_server \
-Official FP8 checkpoint `zai-org/GLM-5.3` with EAGLE MTP, an FP8 E4M3 KV cache, and the AMD monokernel on MI355X, measured with the InferenceX AgentX harness ([InferenceX #4829](h
+Official FP8 checkpoint `zai-org/GLM-5.3` with EAGLE MTP, an FP8 E4M3 KV cache, and the AMD monokernel on MI355X, measured with the InferenceX AgentX harness ([InferenceX #5168](h
-The braced value `{max-running-requests}` follows concurrency and sets both `--max-running-requests` and `--cuda-graph-max-bs-decode`:
+`--max-running-requests` and `--cuda-graph-max-bs-decode` stay at 80 at every concurrency.
+'''bash TP8·EP1 (concurrency 1–4)
+SGLANG_OPT_USE_TOPK_V2=false \
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +58/-13
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54345 - [Fix] [AMD] test: Bound the GLM-5.2 DCP4 evicted HiCache GSM8K budget

- 链接: https://github.com/sgl-project/sglang/pull/54345
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/dcp/test_glm52_dcp4_hicache_amd.py`；关联提交 `6f0788437967`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-0，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/dcp/test_glm52_dcp4_hicache_amd.py` modified +3/-0 (3 lines); hunks: -76,6 +76,9 @@ class TestGLM52MXFP4DCP4MTPHiCacheEvicted(TestGLM52MXFP4DCP4MT...; symbols: TestGLM52MXFP4DCP4MTPHiCacheEvicted, _generate，涉及 `TestGLM52MXFP4DCP4MTPHiCacheEvicted, _generate`。
- 代码 diff 细节:
  - `test/registered/dcp/test_glm52_dcp4_hicache_amd.py` modified +3/-0 (3 lines); hunks: -76,6 +76,9 @@ class TestGLM52MXFP4DCP4MTPHiCacheEvicted(TestGLM52MXFP4DCP4MT...; symbols: TestGLM52MXFP4DCP4MTPHiCacheEvicted, _generate
- 关键代码摘录:

```diff
diff -- test/registered/dcp/test_glm52_dcp4_hicache_amd.py
@@ -76,6 +76,9 @@ class TestGLM52MXFP4DCP4MTPHiCacheEvicted(TestGLM52MXFP4DCP4MTPHiCache):
+    # The pool holds 16384 tokens (4096 rows x DCP4); a request needing more is
+    # rejected, so leave room for the few-shot prompt.
+    gsm8k_max_new_tokens = 9000
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/dcp/test_glm52_dcp4_hicache_amd.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/dcp/test_glm52_dcp4_hicache_amd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54483 - [Doc] [AMD] GLM-5.2/5.3: Align the MI355X MXFP4 recipes with InferenceX #5306

- 链接: https://github.com/sgl-project/sglang/pull/54483
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`；关联提交 `4765cf233d23`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+30/-22，可读 patch 140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +16/-12 (28 lines); hunks: -133,13 +133,14 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -172,27 +173,30 @@ python -m sglang.launch_server \；`docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-10 (24 lines); hunks: -131,21 +131,24 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -154,12 +157,13 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +16/-12 (28 lines); hunks: -133,13 +133,14 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -172,27 +173,30 @@ python -m sglang.launch_server \
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-10 (24 lines); hunks: -131,21 +131,24 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -154,12 +157,13 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3.mdx
@@ -133,13 +133,14 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.3.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4593](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5306](https://github.com/SemiAnalysisAI/Inf
-- **Container image.** `lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261025` (`sha256:bb3370918fb7fc4adce40d4192e61ad7dbccbc8159e2f6063318120d0bc0e949`, the image tested in Inferen
-- **Batch limits.** Set `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency. The commands below use concurrency 10 for TP4·EP4 and 4 for TP8·EP1.
+- **Container image.** `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261120` (`sha256:d548ce1ad6479ec8004521e1964a464ebecd8b1f28b4625cf05b88646264a386`), the image tested in Infere
+- **Batch limits.** For TP4·EP4, set `--max-running-requests` and `--cuda-graph-max-bs-decode` to twice the concurrency; the command below uses concurrency 10.
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -131,21 +131,24 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4748](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5306](https://github.com/SemiAnalysisAI/Inf
-Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261113` (`sha256:d4bb5c35e50960e209341f5f9b5e01564f31c9dbfc86a499bfba0c6e8664fd26`). Set `--max-running-requests` to twice the
+Image: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261120` (`sha256:d548ce1ad6479ec8004521e1964a464ebecd8b1f28b4625cf05b88646264a386`). Its sgl-amd-mono ([`32a1220`](https://gith
+- **Monokernel.** `--enable-amd-monokernel` runs the verify step of one or two running requests (4 or 8 tokens) and the NextN draft steps on the gfx950 monokernel; larger steps ta
+- **Weights.** The checkpoint keeps its attention and dense matrices, and the NextN layer's experts, in bf16. The monokernel copies them to 128 x 128 block FP8 at startup (the sta
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +16/-12; `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +14/-10
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54356 - [Test] [NPU] glm5_3: Fail fast on a stuck PD warmup in the DCP case

- 链接: https://github.com/sgl-project/sglang/pull/54356
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`；关联提交 `0315cb687687`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+50/-1，可读 patch 74 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +50/-1 (51 lines); hunks: -1,9 +1,12; -225,6 +228,46; symbols: assert_pd_service_warmup, setUpClass, run_accuracy, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa，涉及 `assert_pd_service_warmup, setUpClass, run_accuracy`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +50/-1 (51 lines); hunks: -1,9 +1,12; -225,6 +228,46; symbols: assert_pd_service_warmup, setUpClass, run_accuracy, test_npu_glm_5_3_w8a8_1p1d_dcp_gpqa
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py
@@ -1,9 +1,12 @@
+import os
+import requests
-from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
@@ -225,6 +228,46 @@
+PD_WARMUP_TIMEOUT = 120
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +50/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54619 - [Doc] [AMD] GLM-5.2: Restore the MI355X MXFP4 Gluon recipe

- 链接: https://github.com/sgl-project/sglang/pull/54619
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `31c7474f0af9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+10/-14，可读 patch 63 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-14 (24 lines); hunks: -132,24 +132,21 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -158,13 +155,12 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-14 (24 lines); hunks: -132,24 +132,21 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5...; -158,13 +155,12 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -132,24 +132,21 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5306](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4748](https://github.com/SemiAnalysisAI/Inf
-Image: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261120` (`sha256:d548ce1ad6479ec8004521e1964a464ebecd8b1f28b4625cf05b88646264a386`). Its sgl-amd-mono ([`32a1220`](https://gith
-- **Monokernel.** `--enable-amd-monokernel` runs the verify step of one or two running requests (4 or 8 tokens) and the NextN draft steps on the gfx950 monokernel; larger steps ta
-- **Weights.** The checkpoint keeps its attention and dense matrices, and the NextN layer's experts, in bf16. The monokernel copies them to 128 x 128 block FP8 at startup (the sta
+Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261113` (`sha256:d4bb5c35e50960e209341f5f9b5e01564f31c9dbfc86a499bfba0c6e8664fd26`). Set `--max-running-requests` to twice the
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +10/-14
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55065 - [Doc] cookbook: Add GLM-5.3-Flash AgentX launches and refresh SemiAnalysis AgentX lanes

- 链接: https://github.com/sgl-project/sglang/pull/55065
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`；关联提交 `21b83e264aa2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+5754/-1156，可读 patch 2875 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` added +4107/-0 (4107 lines)；`docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +643/-370 (1013 lines)；`docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-16 (37 lines); hunks: -1,32 +1,37；`docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-2 (13 lines); hunks: -101,7 +101,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -117,7 +117,16 @@ import { Playground } from "/src/snippets/_playground.jsx";。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` added +4107/-0 (4107 lines)
  - `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +643/-370 (1013 lines)
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-16 (37 lines); hunks: -1,32 +1,37
  - `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-2 (13 lines); hunks: -101,7 +101,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";; -117,7 +117,16 @@ import { Playground } from "/src/snippets/_playground.jsx";
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,32 +1,37 @@
-// (SemiAnalysisAI/InferenceX main@a76d56f23f75 plus open PRs #5021, #5063, #5065, #5242), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
- "generatedOn": "2026-11-29",
+ "generatedOn": "2026-12-03",
-  "main": "a76d56f23f75c1545376c47c53407f99fe0f1f3a",
+  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -101,7 +101,7 @@ import { Deployment } from "/src/snippets/_deployment.jsx";
-<Deployment config={config} benchmarks={benchmarks} />
+<Deployment config={config} benchmarks={benchmarks} agenticLink="agentic-long-context-deployment" />
@@ -117,7 +117,16 @@ import { Playground } from "/src/snippets/_playground.jsx";
-Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. This section gives comple
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind a router wh
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` added +4107/-0; `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +643/-370; `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-16; `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +11/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55336 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3 H200, DSV4.1 B300, Kimi-K3.1-Pro GB300)

- 链接: https://github.com/sgl-project/sglang/pull/55336
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`；关联提交 `e452d7d5da3f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2029/-1149，可读 patch 4277 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +18/-747 (765 lines); hunks: -1,26 +1,36; -47,10 +57,6 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +344/-49 (393 lines); hunks: -1,26 +1,36; -43,11 +53,18 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +74/-29 (103 lines); hunks: -1,26 +1,36; -425,17 +435,22 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +18/-747 (765 lines); hunks: -1,26 +1,36; -47,10 +57,6 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +344/-49 (393 lines); hunks: -1,26 +1,36; -43,11 +53,18 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +74/-29 (103 lines); hunks: -1,26 +1,36; -425,17 +435,22 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,26 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
- "generatedOn": "2026-12-03",
+ "generatedOn": "2026-12-04",
-  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
+  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
diff -- docs/src/snippets/agentx/zai-org/glm-5.3.jsx
@@ -1,26 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@1e6dd5bc3e58 plus open PRs #5063, #5312, #5346, #5354, #5364), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
- "generatedOn": "2026-12-03",
+ "generatedOn": "2026-12-04",
-  "main": "1e6dd5bc3e58962e33c8f70eae342744280ca271",
+  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
diff -- docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx
@@ -1,26 +1,36 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +18/-747; `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +344/-49; `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +74/-29
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53518 - [Fix] tokenizer: Stop GLM-5.3 at a generated assistant turn marker

- 链接: https://github.com/sgl-project/sglang/pull/53518
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/hf_transformers/common.py`；关联提交 `98677066978b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+42/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/hf_transformers/common.py` modified +7/-0 (7 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/hf_transformers/common.py` modified +7/-0 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/hf_transformers/common.py` modified +7/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/hf_transformers/common.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45862 - [Perf] [NVIDIA] gemm: Add W8A16 small-M GEMM for GLM-5.2 block-FP8 decode projections

- 链接: https://github.com/sgl-project/sglang/pull/45862
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py`；关联提交 `64267f1444f5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+1084/-6，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/kernels/ops/gemm/test_dsv3_fused_a_gemm.py` modified +318/-4 (322 lines)；`test/registered/kernels/benchmark/gemm/bench_dsv3_fused_a_gemm.py` modified +74/-1 (75 lines)；`python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py` modified +55/-1 (56 lines)。
- 代码 diff 细节:
  - `test/registered/kernels/ops/gemm/test_dsv3_fused_a_gemm.py` modified +318/-4 (322 lines)
  - `test/registered/kernels/benchmark/gemm/bench_dsv3_fused_a_gemm.py` modified +74/-1 (75 lines)
  - `python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py` modified +55/-1 (56 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/kernels/ops/gemm/test_dsv3_fused_a_gemm.py` modified +318/-4; `test/registered/kernels/benchmark/gemm/bench_dsv3_fused_a_gemm.py` modified +74/-1
  - runtime: `python/sglang/kernels/ops/gemm/dsv3_fused_a_gemm.py` modified +55/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/kernels/ops/gemm/test_dsv3_fused_a_gemm.py`, `test/registered/kernels/benchmark/gemm/bench_dsv3_fused_a_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #53533 - [Test] [NPU] deepseek_v4/glm5_3: enable breakable prefill graph in accuracy cases

- 链接: https://github.com/sgl-project/sglang/pull/53533
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py`；关联提交 `aa962a2c1551`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+30/-12，可读 patch 100 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` modified +9/-3 (12 lines); hunks: -56,6 +56,12; -65,9 +71,9。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` modified +9/-3 (12 lines); hunks: -56,6 +56,12; -65,9 +71,9
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py
@@ -56,6 +56,12 @@
+    "--cuda-graph-backend-prefill",
+    "breakable",
+    "--cuda-graph-bs-prefill",
+    128,
+    512,
+    1024,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py` modified +9/-3
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_16p_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55321 - [Test] [NPU] glm5.3-flash: add the W8A8 1P1D 16P perf and accuracy cases

- 链接: https://github.com/sgl-project/sglang/pull/55321
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；关联提交 `23d57a4ecb34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+600/-2，可读 patch 674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_GPQA, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa，涉及 `TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_GPQA, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa`；`test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix100_20ms, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms，涉及 `TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix100_20ms, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` added +312/-0 (312 lines); hunks: -0,0 +1,312; symbols: TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_GPQA, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa
  - `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: TestNPUGLM5_3_FLASH_W8A8_1P1D_16P_In128k_Out1k_Prefix100_20ms, setUpClass, test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py
@@ -0,0 +1,312 @@
+import json
+import unittest
+from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
+    TestNpuAccuracyMultiNodePdSepTestCaseBase,
+)
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
diff -- test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py
@@ -0,0 +1,252 @@
+import importlib.util
+import unittest
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
+from sglang.test.ascend.e2e.test_npu_performance_utils import (
+    AISBENCHMARK,
+    AISBENCHMARK_DATASET_GSM8K,
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` added +312/-0; `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` added +252/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46426 - [Perf] [NVIDIA] GLM-5.3-Flash: Add opt-in FP8 for the BF16 KDA projections

- 状态/时间: merged / 2026-12-07T08:19:10Z

GLM-5.3-Flash 检查点中的 KDA 投影原为 BF16。新的可选路径加载时量化指定权重、逐 token 量化激活，并分别检查融合输入投影与输出投影的适用性。应结合启用模块列表、量化比例和实际 GEMM 形状，对照原 BF16 logits。

`_KdaFp8Config(is_checkpoint_fp8_serialized=False) if fp8_modules else None` · [改动源码: `python/sglang/srt/models/glm5_next.py`](https://github.com/sgl-project/sglang/blob/70a4db899aa7dd9293146cb6898aaddfee0b6db4/python/sglang/srt/models/glm5_next.py) · [完整补丁 2,157 行，17 个文件，+1954/−2](https://github.com/sgl-project/sglang/pull/46426/files)

### PR #55648 - [Fix] mm: Make GLM-4.1V/4.5V/4.6V and GLM-5.3-Flash GPU image preprocessing bit-exact

- 状态/时间: merged / 2026-12-07T18:50:09Z

GLM 与 Qwen 视觉处理器改用共用的 CUDA 图像处理路径，复现 CPU 的 uint8 缩放并利用基准处理器生成的表输出归一化像素。未覆盖的格式和采样模式会回落 CPU。先逐元素对齐图像 patch 张量，再测完整模型输出。

`reason = _cpu_fallback_reason(images, kwargs, reads_size=reads_size)` · [改动源码: `python/sglang/srt/multimodal/exact_gpu_image_preprocess.py`](https://github.com/sgl-project/sglang/blob/91c1c89e03141d602cc0e50a66d7857b4ed410d3/python/sglang/srt/multimodal/exact_gpu_image_preprocess.py) · [完整补丁 3,214 行，22 个文件，+1282/−1110](https://github.com/sgl-project/sglang/pull/55648/files)

### PR #56151 - [CI] [NPU] npu-nightly: Fix GLM-5.3-Flash router policy and Kimi-K3 32P warmup timeout

- 链接: https://github.com/sgl-project/sglang/pull/56151
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；关联提交 `ced7b28436cd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+4/-5，可读 patch 30 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` modified +0/-2 (2 lines); hunks: -293,8 +293,6 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`；`test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` modified +0/-2 (2 lines); hunks: -188,8 +188,6。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` modified +0/-2 (2 lines); hunks: -293,8 +293,6 @@ def setUpClass(cls):; symbols: setUpClass
  - `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` modified +0/-2 (2 lines); hunks: -188,8 +188,6
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py
@@ -293,8 +293,6 @@ def setUpClass(cls):
-                "--policy",
-                "round_robin",
diff -- test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py
@@ -188,8 +188,6 @@
-        "--policy",
-        "round_robin",
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` modified +0/-2; `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` modified +0/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #56356 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (Qwen3.8 RTX PRO 6000, GLM-5.3 B300 / H200)

- 链接: https://github.com/sgl-project/sglang/pull/56356
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`；关联提交 `7f61bb6e6291`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2258/-389，可读 patch 3761 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +1269/-86 (1355 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +37/-35 (72 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-21 (42 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +1269/-86 (1355 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +37/-35 (72 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-21 (42 lines); hunks: -1,36 +1,36; -39,8 +39,8 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.3.jsx
@@ -1,36 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
- "generatedOn": "2026-12-04",
+ "generatedOn": "2026-12-08",
-  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
+  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
diff -- docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx
@@ -1,36 +1,36 @@
-// (SemiAnalysisAI/InferenceX main@e2bd14eadc46 plus open PRs #5063, #5312, #5346, #5364, #5366, #5371, #5380), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@7e5bf5b5a26f plus open PRs #5063, #5312, #5346, #5371, #5417, #5418, #5419), with SA-specific settings removed.
- "generatedOn": "2026-12-04",
+ "generatedOn": "2026-12-08",
-  "main": "e2bd14eadc46b0fc2456680cb79b127331d06635",
+  "main": "7e5bf5b5a26f021510ce2c0a824852c99e141402",
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,36 +1,36 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +1269/-86; `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +37/-35; `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +21/-21
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56770 - [Doc] [AMD] cookbook: Move the GLM-5.2 MI355X AgentX recipe to the rocm724-mi35x-20261202 and put DCP4 on HiCache

- 链接: https://github.com/sgl-project/sglang/pull/56770
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `eb0cca77ce14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-6，可读 patch 56 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-6 (15 lines); hunks: -132,9 +132,9 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2...; -166,7 +166,7 @@ sglang serve \。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-6 (15 lines); hunks: -132,9 +132,9 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2...; -166,7 +166,7 @@ sglang serve \
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -132,9 +132,9 @@ import { agentx } from "/src/snippets/agentx/zai-org/glm-5.2.jsx";
-MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #4748](https://github.com/SemiAnalysisAI/Inf
+MXFP4 checkpoint with EAGLE MTP on MI355X, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/) ([InferenceX #5128](https://github.com/SemiAnalysisAI/Inf
-Image: `lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261113` (`sha256:d4bb5c35e50960e209341f5f9b5e01564f31c9dbfc86a499bfba0c6e8664fd26`). Set `--max-running-requests` to twice the
+Image: `lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261202` (`sha256:f5ef55e362aea027d6fca7a8ac119430f45e2bf0a5b5d0eb47d3cbd4f0bdbdd4`), the first tag used here that carries [sgl-
@@ -166,7 +166,7 @@ sglang serve \
-'''bash TP4·EP4 HiCache (concurrency 4–16)
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +9/-6
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56929 - [Test] [NPU] glm5.3: add HiCache L3 Mooncake storage to DCP and PCP accuracy cases

- 链接: https://github.com/sgl-project/sglang/pull/56929
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；关联提交 `14ed0673867b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+67/-8，可读 patch 144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +58/-2 (60 lines); hunks: -1,3 +1,4; -6,12 +7,17; symbols: TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, setUpClass，涉及 `TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, setUpClass`；`test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +9/-6 (15 lines); hunks: -141,13 +141,13; -279,13 +279,16 @@ def setUpClass(cls):; symbols: setUpClass，涉及 `setUpClass`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +58/-2 (60 lines); hunks: -1,3 +1,4; -6,12 +7,17; symbols: TestNPUGLM5_3_W8A8_1P1D_DCP_GPQA, setUpClass
  - `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +9/-6 (15 lines); hunks: -141,13 +141,13; -279,13 +279,16 @@ def setUpClass(cls):; symbols: setUpClass
- 关键代码摘录:

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py
@@ -1,3 +1,4 @@
+import json
@@ -6,12 +7,17 @@
-from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
+    NIC_NAME,
+    check_role,
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py
@@ -141,13 +141,13 @@
-    # A fixed --hicache-size 80 allocated ~88 GB per PP2 rank, which exhausted
-    # the host huge pages and made the Mooncake store's HalMemCreate fall back
-    # to 2MB pages (12+ minutes per rank, or a hard hang).
+    # A fixed --hicache-size 80 allocated ~88 GB of host pool per rank, which
+    # exhausted the host huge pages and made the Mooncake store's HalMemCreate
+    # fall back to 2MB pages (12+ minutes per rank, or a hard hang).
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py` modified +58/-2; `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +9/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py`, `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55224 - [Fix] GLM-5.3-Flash: Relay image embeddings across MTP prefill stages

- 链接: https://github.com/sgl-project/sglang/pull/55224
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `70bc9b16ffea`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+20/-0，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/glm5_next.py` modified +20/-0 (20 lines); hunks: -2110,6 +2110,13 @@ def forward(; -2140,6 +2147,19 @@ def forward(; symbols: forward, load_weights，涉及 `forward, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/glm5_next.py` modified +20/-0 (20 lines); hunks: -2110,6 +2110,13 @@ def forward(; -2140,6 +2147,19 @@ def forward(; symbols: forward, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -2110,6 +2110,13 @@ def forward(
+        # Only the first stage embeds multimodal inputs, but the MTP draft
+        # prefill on the last stage needs the vision-injected embeddings.
+        if pp_proxy_tensors is not None:
+            mm_input_embeds = pp_proxy_tensors.tensors.get("mm_input_embeds")
+            if mm_input_embeds is not None:
+                forward_batch.mm_input_embeds = mm_input_embeds
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/glm5_next.py` modified +20/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/glm5_next.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57304 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches (GLM-5.3-Flash GB300 megakernel, MiniMax-M3.1-Flash GB300 Dynamo, Qwen3.8 B200 Dynamo agg)

- 链接: https://github.com/sgl-project/sglang/pull/57304
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`；关联提交 `ddaf8161086f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+2442/-1012，可读 patch 5107 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +343/-331 (674 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +127/-40 (167 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {；`docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +22/-12 (34 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {。
- 代码 diff 细节:
  - `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +343/-331 (674 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +127/-40 (167 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
  - `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +22/-12 (34 lines); hunks: -1,16 +1,31; -28,15 +43,10 @@ export const agentx = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx
@@ -1,16 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
- "generatedOn": "2026-12-09",
+ "generatedOn": "2026-12-11",
-  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
+  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
diff -- docs/src/snippets/agentx/zai-org/glm-5.3.jsx
@@ -1,16 +1,31 @@
-// (SemiAnalysisAI/InferenceX main@303f14b87bbe plus open PRs #5312, #5346, #5371, #5417, #5418, #5419, #5460), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ccea2e536c2d plus open PRs #5312, #5346, #5417, #5418, #5419, #5488, #5490, #5506, #5516), with SA-specific settings removed.
- "generatedOn": "2026-12-09",
+ "generatedOn": "2026-12-11",
-  "main": "303f14b87bbea23e4d04e1846bc8b862f36e50c7",
+  "main": "ccea2e536c2daeef06647ab8626ca0f4975c4470",
diff -- docs/src/snippets/agentx/zai-org/glm-5.2.jsx
@@ -1,16 +1,31 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx` modified +343/-331; `docs/src/snippets/agentx/zai-org/glm-5.3.jsx` modified +127/-40; `docs/src/snippets/agentx/zai-org/glm-5.2.jsx` modified +22/-12
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/agentx/zai-org/glm-5.3-flash.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.3.jsx`, `docs/src/snippets/agentx/zai-org/glm-5.2.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #57359 - [Doc] [AMD] glm-5.2: PD disaggregation on MI355X with the SGLang router

- 链接: https://github.com/sgl-project/sglang/pull/57359
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`；关联提交 `578933c1fc99`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+109/-0，可读补丁 116 行。

- `docs/cookbook/autoregressive/GLM/GLM-5.2.mdx` modified +109/-0 (109 lines); hunks: -355,6 +355,115 @@ Settings that matter on this deployment:

```diff
diff -- docs/cookbook/autoregressive/GLM/GLM-5.2.mdx
@@ -355,6 +355,115 @@ Settings that matter on this deployment:
+### MI355X prefill/decode disaggregation with the SGLang router
+MXFP4 checkpoint with EAGLE MTP on MI355X as prefill/decode disaggregation behind SGLang's own router, benchmarked in [SemiAnalysis InferenceX](https://inferencex.semianalysis.com
+| Shape | Prefill | Decode | GPUs | Concurrency | Decode `--load-balance-method` |
+|---|---|---|---|---|---|
+| 1P1D | 1 × TP1·PP4 | TP8, DP attention 8 | 12 | 32–88 | `total_requests` |
+| 1P + 4-GPU decode | 1 × TP1·PP4 | TP4, DP attention 4 | 8 | 64–80 | `total_tokens` |
```

### PR #57916 - [Doc] cookbook: Add CUDA IPC transport to GLM-5.3-Flash with its measured TTFT and KV cost

- 链接: https://github.com/sgl-project/sglang/pull/57916
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`；关联提交 `028699542e74`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+17/-7，可读补丁 80 行。

- `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +16/-6 (22 lines); hunks: -184,6 +184,16 @@ export const config = {; -726,7 +736,7 @@ sgl-eval run gsm8k \\
- `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +1/-1 (2 lines); hunks: -421,7 +421,7 @@ For agentic MXFP4 serving on MI355X, select **Low Latency**...

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -184,6 +184,16 @@ export const config = {
+        {
+          id: "cuda-ipc",
+          label: "CUDA IPC",
+          subtitle: "Lower TTFT",
+          disabled: (s) => ["mi355x", "tpu7x"].includes(s.hw),
+          disableReason: "CUDA IPC transport requires NVIDIA GPUs.",
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -421,7 +421,7 @@ For agentic MXFP4 serving on MI355X, select **Low Latency** with **L1 + L2**. Th
-The default multimodal feature transport is automatic, and on a single CUDA node auto resolves to CPU transport. The MI355X selection explicitly emits CPU transport, matching its
+The default multimodal feature transport is automatic, and on a single CUDA node auto resolves to CPU transport. The MI355X selection explicitly emits CPU transport, matching its
```

### PR #56222 - [Perf] [NPU] moe/glm5: Fuse clamped SwiGLU with npu_clipped_swiglu in MoE and fix NPU ViT compile crash

- 链接: https://github.com/sgl-project/sglang/pull/56222
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `12d5c674b130`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+132/-15，可读补丁 194 行。

- `python/sglang/srt/models/glm5_next.py` modified +1/-1 (2 lines); hunks: -383,7 +383,7 @@ def _apply_dynamic_per_token(; symbols: _apply_dynamic_per_token, swiglu_clamped

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -383,7 +383,7 @@ def _apply_dynamic_per_token(
-@torch.compile
+@torch.compile(disable=is_npu())
```

### PR #57271 - [Test] [NPU] glm5.3: update the GLM-5.3 and GLM-5.3-Flash NPU test cases

- 链接: https://github.com/sgl-project/sglang/pull/57271
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；关联提交 `c1afbba7d9a2`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+12/-0，可读补丁 33 行。

- `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` modified +8/-0 (8 lines); hunks: -164,6 +164,10; -218,6 +222,10
- `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` modified +4/-0 (4 lines); hunks: -124,6 +124,10

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py
@@ -164,6 +164,10 @@
+    "--reasoning-parser",
+    "glm45",
+    "--tool-call-parser",
+    "glm47",
@@ -218,6 +222,10 @@
+    "--reasoning-parser",
diff -- test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py
@@ -124,6 +124,10 @@
+    "--reasoning-parser",
+    "glm45",
+    "--tool-call-parser",
+    "glm47",
```

### PR #58680 - [Test] [NPU] glm5.3: align the 32P 128k perf case with ascend_ops and mooncake

- 链接: https://github.com/sgl-project/sglang/pull/58680
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py`；关联提交 `adafc63d8943`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+192/-63，可读补丁 379 行。

- `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py` modified +192/-63 (255 lines); hunks: -1,37 +1,61; -40,121 +64,142; symbols: TestNPUGLM5_3_W8A8_1P1D_32P_In128k_Out1k_Prefix90_20ms, setUpClass, test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms, test_npu_glm_5_3_w8a8_1p1d_32p_in16k_out1k_prefix0_20ms

```diff
diff -- test/registered/npu/performance/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_in128k_out1k_prefix90_20ms.py
@@ -1,37 +1,61 @@
+import importlib.util
-from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
+import requests
+from sglang.test.ascend.e2e.gen_dataset_fixed_len import generate_gsm8k_dataset
+from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME, check_role
+    GSM8K_DATASET_TEST_FILE,
```

### PR #58969 - [CI] [AMD] agentx: Declare the DRAM pool of the GLM-5.2 TP4 HiCache points

- 链接: https://github.com/sgl-project/sglang/pull/58969
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py`；关联提交 `e588da5fd379`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+23/-1，可读补丁 52 行。

- `test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py` modified +7/-0 (7 lines); hunks: -20,6 +20,12; -38,6 +44,7 @@ def test_agentx_point(self):; symbols: test_agentx_point

```diff
diff -- test/registered/amd/perf/mi35x/test_glm52_mxfp4_agentx_mi35x.py
@@ -20,6 +20,12 @@
+# The DRAM KV-offload pool of the TP4 HiCache points. Since InferenceX #5435 (in
+# the harness's pin) the AgentX client refuses a dram point that does not declare
+# it, and this row's recipe declares it only from InferenceX #5128 on, as 766GB for
+# the same server args. Drop it once the curve's InferenceX commit is past #5128.
+KV_OFFLOAD_DRAM_SIZE = "766GB"
@@ -38,6 +44,7 @@ def test_agentx_point(self):
```

### PR #57060 - [Feat] [NPU] GLM-5.3-Flash: Add model support and route DSA attention path on Ascend

- 链接: https://github.com/sgl-project/sglang/pull/57060
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`, `test/registered/unit/npu/mem_cache/test_npu_glm53_flash_layer_split.py`；关联提交 `511e5c9f809a`
- 自动提取（不是人工审计）: GitHub files API，17 个文件，+1054/-122，可读补丁 1656 行。

- `python/sglang/srt/models/glm5_next.py` modified +32/-0 (32 lines); hunks: -36,6 +36,9; -1044,6 +1047,9 @@ def __init__(; symbols: __init__, forward, _run_attn
- `test/registered/unit/npu/mem_cache/test_npu_glm53_flash_layer_split.py` added +579/-0 (579 lines); hunks: -0,0 +1,579; symbols: _FakeConfigurator, gate, __init__, TestHybridFullAttentionPoolClass

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -36,6 +36,9 @@
+from sglang.srt.layers.attention.dsa.utils import (
+    maybe_prefetch_next_full_attention_kv,
+)
@@ -1044,6 +1047,9 @@ def __init__(
+        # DSA layer-split KV prefetch: global id of the next local
+        # full-attention layer, wired by the model after make_pp_layers.
diff -- test/registered/unit/npu/mem_cache/test_npu_glm53_flash_layer_split.py
@@ -0,0 +1,579 @@
+"""GLM-5.3-Flash NPU DSA cache layer split: the core regression points."""
+import contextlib
+import unittest
+from functools import partial
+from types import SimpleNamespace
+from unittest.mock import Mock, patch
```

### PR #60751 - [CI] [NPU] test: Enable HiSparse for GLM-5.3 PCP accuracy case

- 链接: https://github.com/sgl-project/sglang/pull/60751
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py`；关联提交 `d9b007aaf02c`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+9/-1，可读补丁 24 行。

- `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py` modified +6/-0 (6 lines); hunks: -76,6 +76,12

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_w8a8_1p1d_32p_pcp_gpqa.py
@@ -76,6 +76,12 @@
+    # HiSparse on Ascend: enable sparsity-driven KV offload on decode with the
+    # fused LIM/CopySFA path so PD receives KV into the host sparse pool.
+    "SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD": "1",
+    "SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA": "1",
+    # 4 draft tokens * model index_topk (2048).
+    "SGLANG_NPU_SPARSE_KV_CACHE_SIZE": "8192",
```

### PR #60829 - [Test] [NPU] glm5.3-flash: drop TORCH_TRANSFER_TO_NPU

- 链接: https://github.com/sgl-project/sglang/pull/60829
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py`, `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py`；关联提交 `a5a652eefff3`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+0/-3，可读补丁 24 行。

- `test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py` modified +0/-1 (1 lines); hunks: -51,7 +51,6
- `test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py` modified +0/-1 (1 lines); hunks: -43,7 +43,6

```diff
diff -- test/registered/npu/accuracy/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_gpqa.py
@@ -51,7 +51,6 @@
-    "TORCH_TRANSFER_TO_NPU": "1",
diff -- test/registered/npu/performance/glm5_3/test_npu_glm_5_3_flash_w8a8_1p1d_16p_in128k_out1k_prefix100_20ms.py
@@ -43,7 +43,6 @@
-    "TORCH_TRANSFER_TO_NPU": "1",
```

### PR #60943 - [Doc] cookbook: Add GLM-5.4 recipes for NVIDIA, AMD, TPU7x, and T-HEAD Zhenwu PPU

- 链接: https://github.com/sgl-project/sglang/pull/60943
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx`, `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx`, `docs/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx`, `docs/src/snippets/configs/zai-org/glm-5.4.jsx` 等 8 个文件；关联提交 `a75b22ce225d`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+3915/-6，可读补丁 1071 行。

- `docs/src/snippets/configs/zai-org/glm-5.4.jsx` added +2918/-0 (2918 lines)
- `docs/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx` added +373/-0 (373 lines); hunks: -0,0 +1,373
- `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx` added +562/-0 (562 lines); hunks: -0,0 +1,562
- `python/sglang/cli/_commands/zai-org--GLM-5.4.json` added +15/-0 (15 lines); hunks: -0,0 +1,15
- `python/sglang/cli/_commands/RadixArk--GLM-5.4-NVFP4.json` added +14/-0 (14 lines); hunks: -0,0 +1,14
- `python/sglang/cli/_commands/zai-org--GLM-5.4-FP8.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- `docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx
@@ -0,0 +1,373 @@
+// GLM-5.4 measurements by deployment selection (P50 latency). Notes identify separate accuracy runs.
+// `tokens_per_sec_per_gpu` = total (input + output) tokens/s divided by total deployment GPUs
+// (4 GPUs for single-tray 4x GB300; 8 GPUs for 8x B300, 2x4 GB300, and 8x H200).
+export const benchmarks = [
+  // ==================== 8x B300 Single Node & Co-Hosted 4P+4D PD (MXFP8) ====================
+  {
diff -- docs/cookbook/autoregressive/GLM/GLM-5.4.mdx
@@ -0,0 +1,562 @@
+---
+title: GLM-5.4
+description: "Deploy GLM-5.4 with SGLang — Z.ai's 744B LoopLM multimodal Mixture-of-Experts model with 1M context, dual-bank MLA + DSA sparse attention, and built-in MTP on NVIDIA
+canonical: https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4
+tag: NEW
+modalities: [text]
diff -- python/sglang/cli/_commands/zai-org--GLM-5.4.json
@@ -0,0 +1,15 @@
```

### PR #60044 - [Feat] [Intel] GLM-5.3-Flash: [4/N] Add mHC CPU kernels

- 链接: https://github.com/sgl-project/sglang/pull/60044
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next.py`；关联提交 `97300d7eb03c`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+2682/-13，可读补丁 2890 行。

- `python/sglang/srt/models/glm5_next.py` modified +5/-3 (8 lines); hunks: -163,7 +163,9; -172,6 +174,7; symbols: hc_ffn_post_pre

```diff
diff -- python/sglang/srt/models/glm5_next.py
@@ -163,7 +163,9 @@
+    cpu_has_amx_support,
+    is_cpu,
@@ -172,6 +174,7 @@
+_is_cpu = is_cpu() and cpu_has_amx_support()
@@ -1272,9 +1275,8 @@ def hc_ffn_post_pre(
-            num_tokens > _MHC_FUSED_BOUNDARY_MAX_TOKENS
```

### PR #60525 - [Feat] multimodal: Add GLM-5.3 image strategy to token-space processor

- 链接: https://github.com/sgl-project/sglang/pull/60525
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/multimodal/token_space_mm_process/models/glm5_next.py`；关联提交 `a205905662a9`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+146/-15，可读补丁 235 行。

- `python/sglang/srt/multimodal/token_space_mm_process/models/glm5_next.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: Glm5NextTokenSpaceServingSpec, build_mm_tokens, Glm5NextTokenSpaceProcessStrategy, __init__

```diff
diff -- python/sglang/srt/multimodal/token_space_mm_process/models/glm5_next.py
@@ -0,0 +1,110 @@
+from types import MappingProxyType
+import torch
+from sglang.srt.multimodal.modality import Modality
+from sglang.srt.multimodal.mrope_rope_index import (
+    _glm4v_uses_mrope,
+    get_rope_index_glm4v,
```

### PR #61125 - [Doc] [PPU] cookbook: Mark 16x Zhenwu 810E GLM-5.4 recipes Verified and align EAGLE 3/1/4

- 链接: https://github.com/sgl-project/sglang/pull/61125
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx`, `docs/src/snippets/configs/zai-org/glm-5.4.jsx`；关联提交 `067a67fe9d81`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+15/-14，可读补丁 106 行。

- `docs/src/snippets/configs/zai-org/glm-5.4.jsx` modified +7/-7 (14 lines); hunks: -165,7 +165,7 @@ export const config = {; -2817,7 +2817,7 @@ sgl-eval run ruler2 \\
- `docs/cookbook/autoregressive/GLM/GLM-5.4.mdx` modified +8/-7 (15 lines); hunks: -29,8 +29,8 @@ See Install SGLang for host driver and container to; -39,15 +39,16 @@ import { benchmarks } from "/src/snippets/configs/zai-org/gl...

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.4.jsx
@@ -165,7 +165,7 @@ export const config = {
-            "Long Context supports Blackwell MXFP8 and NVFP4 (1M), H200 Block-128 FP8 (~256K–320K), single-node M890 MXFP4-FP8 (up to 964K in fp8_e4m3 KV / 578K KV pool in bfloat1
+            "Long Context supports Blackwell MXFP8 and NVFP4 (1M), H200 Block-128 FP8 (~256K–320K), single-node M890 MXFP4-FP8 (up to 964K in fp8_e4m3 KV / 578K KV pool in bfloat1
@@ -2817,7 +2817,7 @@ sgl-eval run ruler2 \\
-      verified: false,
+      verified: true,
@@ -2850,24 +2850,24 @@ sgl-eval run ruler2 \\
diff -- docs/cookbook/autoregressive/GLM/GLM-5.4.mdx
@@ -29,8 +29,8 @@ See [Install SGLang](/docs/get-started/install) for host driver and container to
-- **High Throughput** (`DEP8`, `DEP4`, `DEP16`, `WideEP16`, or `4D DEP4`) combines DP-Attention and expert parallelism for concurrent requests. On Zhenwu 810E, select DEP16 with D
-- **Long Context** uses prefill context parallelism or pipeline parallelism; tested active context depends on hardware HBM and KV dtype (`991K` on Blackwell MXFP8, native `1M` on
+- **High Throughput** (`DEP8`, `DEP4`, `DEP16`, `WideEP16`, or `4D DEP4`) combines DP-Attention and expert parallelism for concurrent requests. On Zhenwu 810E, select DEP16 with D
+- **Long Context** uses prefill context parallelism or pipeline parallelism; tested active context depends on hardware HBM and KV dtype (`991K` on Blackwell MXFP8, native `1M` on
@@ -39,15 +39,16 @@ import { benchmarks } from "/src/snippets/configs/zai-org/glm-5.4-benchmarks.jsx
-The selector covers **81 recipes** across 11 hardware choices. **58 Verified** and **23 Not Verified** badges reflect checks for each specific recipe and workload.
```

### PR #55864 - [Doc] [AMD] glm-5.3-flash: Document the MI355X AgentX recipe

- 链接: https://github.com/sgl-project/sglang/pull/55864
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`, `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx`, `python/sglang/cli/_commands/RadixArk--GLM-5.3-Flash-NVFP4.json`, `python/sglang/cli/_commands/amd--GLM-5.3-Flash-Quark-MXFP4.json`, `python/sglang/cli/_commands/nvidia--GLM-5.3-Flash-NVFP4.json` 等 6 个文件；关联提交 `0bfc872fbc35`
- 自动提取（不是人工审计）: GitHub files API，9 个文件，+745/-418，可读补丁 605 行。

- `docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx` modified +154/-46 (200 lines); hunks: -14,7 +14,8 @@ export const config = {; -61,8 +62,8 @@ export const config = {
- `docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx` modified +143/-9 (152 lines); hunks: -21,7 +21,7 @@ docker pull lmsysorg/sglang:latest; -90,14 +90,14 @@ Replace network placeholders such as ` `, ` `,
- `python/sglang/cli/_commands/zai-org--GLM-5.3-Flash.json` modified +14/-14 (28 lines); hunks: -1,16 +1,16
- `python/sglang/cli/_commands/RadixArk--GLM-5.3-Flash-NVFP4.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10
- `python/sglang/cli/_commands/nvidia--GLM-5.3-Flash-NVFP4.json` modified +8/-8 (16 lines); hunks: -1,10 +1,10
- `python/sglang/cli/_commands/amd--GLM-5.3-Flash-Quark-MXFP4.json` added +4/-0 (4 lines); hunks: -0,0 +1,4

```diff
diff -- docs/src/snippets/configs/zai-org/glm-5.3-flash.jsx
@@ -14,7 +14,8 @@ export const config = {
-        { id: "low-latency", label: "Low Latency", subtitle: "MTP 5/1/6" },
+        { id: "low-latency", label: "Low Latency", subtitle: "MTP 5/1/6", showWhen: (s) => s.hw !== "mi355x" || !["c4", "c8"].includes(s.conc) },
+        { id: "low-latency", label: "Low Latency", subtitle: "MTP 3/1/4", showWhen: (s) => s.hw === "mi355x" && ["c4", "c8"].includes(s.conc) },
@@ -61,8 +62,8 @@ export const config = {
-      s.hicache === "off" &&
-      s.bcg === "off"
diff -- docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx
@@ -21,7 +21,7 @@ docker pull lmsysorg/sglang:latest
-For MI355X, follow the [AMD GPU installation guide](/docs/hardware-platforms/amd_gpu) and run the generated **Python** command on four GPUs. Select FP8 or [MXFP4](https://huggingf
+For MI355X, follow the [AMD GPU installation guide](/docs/hardware-platforms/amd_gpu) and run the generated **Python** command on four GPUs. Select FP8 or [MXFP4](https://huggingf
@@ -90,14 +90,14 @@ Replace network placeholders such as `<network-interface>`, `<prefill-head-ip>`,
-- **Low Latency** starts with MTP 5/1/6 speculative decoding and tensor parallelism to shorten interactive responses.
+- **Low Latency** starts with MTP 5/1/6 speculative decoding (3/1/4 on MI355X at concurrency 1–8) and tensor parallelism to shorten interactive responses.
-The recommended selection is only a starting point. The same panel also lets you override the KV/DSA pairing, multimodal feature transport, Breakable CUDA Graph, and HiCache tiers
diff -- python/sglang/cli/_commands/zai-org--GLM-5.3-Flash.json
@@ -1,16 +1,16 @@
```

### PR #52765 - [Perf] [AMD] GLM-5.3-Flash: Lighter NextN draft step on gfx950

- 链接: https://github.com/sgl-project/sglang/pull/52765
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/glm5_next_nextn.py`；关联提交 `a58016f786d5`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+315/-6，可读补丁 441 行。

- `python/sglang/srt/models/glm5_next_nextn.py` modified +21/-0 (21 lines); hunks: -17,9 +17,12; -50,6 +53,24 @@ def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:; symbols: Glm5NextForConditionalGenerationNextN, get_hf_to_sglang_mapper, shared_experts_fusion_disable_reason, num_fusable_shared_experts

```diff
diff -- python/sglang/srt/models/glm5_next_nextn.py
@@ -17,9 +17,12 @@
+from sglang.srt.utils import is_gfx95_supported, is_hip
+_is_gfx95 = is_hip() and is_gfx95_supported()
@@ -50,6 +53,24 @@ def get_hf_to_sglang_mapper(cls, config) -> WeightsMapper:
+    @classmethod
+    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
+        if not _is_gfx95:
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
