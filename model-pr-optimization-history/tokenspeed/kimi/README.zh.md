# TokenSpeed Kimi K2/K2.5/K3/Linear/VL 模型 PR 优化历史

## 2026-12-07 K3.1 解码与图捕获

排查 K3.1 的 FP8 query 舍入时，应查看 `glm5.py` 共享的 DSA mixin。排查释放显存后的图重放时，还需检查捕获用的 adapter；K3.1 的 padded-prefill 测试关闭了显存托管。[解码投影](https://github.com/lightseekorg/tokenspeed/pull/4314) · [图显存管理](https://github.com/lightseekorg/tokenspeed/pull/3826)

## 2026-08-23 源码 head 刷新

已复核 TokenSpeed 上游 main：
`lightseekorg/tokenspeed@2706143a8669d50a8f56466b9d340b86922b8f2d`。
已读完上一 head `d73bf0454422092f306d5575e803a08fd35ac41c`
之后的 2-commit 完整增量。

结果：PR #821 新增 Kimi K3 FlatKV/KDA/MLA 部署契约，并在保留硬件与验证限制的
前提下提升为源码指南；PR #823 只增加 README 新闻链接。本文继续覆盖 DP + EAGLE3
collective-size hang、Kimi incremental DFlash capture，以及 Kimi-K2.7 EAGLE3.1
模型语义。

| 合并日期 | PR | Runtime 信号 |
| --- | --- | --- |
| 2026-07-27 | [#821](https://github.com/lightseekorg/tokenspeed/pull/821) | Kimi K3 部署契约 |
| 2026-07-07 | [#596](https://github.com/lightseekorg/tokenspeed/pull/596) | DP + EAGLE3 mixed-step hang |
| 2026-07-25 | [#795](https://github.com/lightseekorg/tokenspeed/pull/795) | Kimi-K2.7 EAGLE3.1 |
| 2026-07-26 | [#797](https://github.com/lightseekorg/tokenspeed/pull/797) | incremental DFlash capture |

## 2026-06-27 PR 补漏复核

已按 TokenSpeed 上游 `HEAD@d0a7faddb5ec0d4c6d037c4c3e6a781d2c5164a8` 复核。本文覆盖 Kimi K2.5/K2.x 相关的 merged PR，并采用 SGLang 风格的时间线和逐 PR diff 审计卡。

本轮筛选规则：标题/文件命中 `Kimi`、`kimi_k25`、`K2.5`、`NVFP4`、`MXFP4`、`MXINT4`、`lm_head`、`top_k/top_p`、`InstantTensor`、`OCR`、`FA4`、`vision`、`MLA` 的 merged PR；过滤纯格式化和不影响模型/runtime/CI lane 的基础设施 PR。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/recipes/kimi-k2-5-k2-6.md` | [#4830](https://github.com/lightseekorg/tokenspeed/pull/4830) |
| `docs/recipes/kimi-k3-1-pro.md` | [#4347](https://github.com/lightseekorg/tokenspeed/pull/4347), [#4400](https://github.com/lightseekorg/tokenspeed/pull/4400), [#4427](https://github.com/lightseekorg/tokenspeed/pull/4427), [#4744](https://github.com/lightseekorg/tokenspeed/pull/4744) |
| `docs/recipes/kimi-k3.md` | 未匹配到收录的 PR |
| `python/tokenspeed/runtime/configs/kimi_k25_config.py` | 未匹配到收录的 PR |
| `python/tokenspeed/runtime/configs/kimi_k2_config.py` | 未匹配到收录的 PR |
| `python/tokenspeed/runtime/configs/kimi_k3_config.py` | [#822](https://github.com/lightseekorg/tokenspeed/pull/822), [#3015](https://github.com/lightseekorg/tokenspeed/pull/3015) |
| `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` | [#924](https://github.com/lightseekorg/tokenspeed/pull/924), [#1031](https://github.com/lightseekorg/tokenspeed/pull/1031), [#3015](https://github.com/lightseekorg/tokenspeed/pull/3015) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` | [#995](https://github.com/lightseekorg/tokenspeed/pull/995), [#1147](https://github.com/lightseekorg/tokenspeed/pull/1147), [#1152](https://github.com/lightseekorg/tokenspeed/pull/1152), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#3015](https://github.com/lightseekorg/tokenspeed/pull/3015), [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082), [#3545](https://github.com/lightseekorg/tokenspeed/pull/3545), [#3691](https://github.com/lightseekorg/tokenspeed/pull/3691), [#4203](https://github.com/lightseekorg/tokenspeed/pull/4203) |
| `python/tokenspeed/runtime/models/kimi_k25.py` | [#477](https://github.com/lightseekorg/tokenspeed/pull/477), [#797](https://github.com/lightseekorg/tokenspeed/pull/797), [#822](https://github.com/lightseekorg/tokenspeed/pull/822), [#3130](https://github.com/lightseekorg/tokenspeed/pull/3130), [#3378](https://github.com/lightseekorg/tokenspeed/pull/3378) |
| `python/tokenspeed/runtime/models/kimi_k3.py` | [#822](https://github.com/lightseekorg/tokenspeed/pull/822), [#852](https://github.com/lightseekorg/tokenspeed/pull/852), [#878](https://github.com/lightseekorg/tokenspeed/pull/878), [#906](https://github.com/lightseekorg/tokenspeed/pull/906), [#919](https://github.com/lightseekorg/tokenspeed/pull/919), [#924](https://github.com/lightseekorg/tokenspeed/pull/924), [#926](https://github.com/lightseekorg/tokenspeed/pull/926), [#957](https://github.com/lightseekorg/tokenspeed/pull/957), [#958](https://github.com/lightseekorg/tokenspeed/pull/958), [#959](https://github.com/lightseekorg/tokenspeed/pull/959), [#995](https://github.com/lightseekorg/tokenspeed/pull/995), [#1031](https://github.com/lightseekorg/tokenspeed/pull/1031), ... (100 total) |
| `python/tokenspeed/runtime/models/kimi_k31.py` | [#3015](https://github.com/lightseekorg/tokenspeed/pull/3015), [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082), [#3083](https://github.com/lightseekorg/tokenspeed/pull/3083), [#3184](https://github.com/lightseekorg/tokenspeed/pull/3184), [#3199](https://github.com/lightseekorg/tokenspeed/pull/3199), [#3206](https://github.com/lightseekorg/tokenspeed/pull/3206), [#3238](https://github.com/lightseekorg/tokenspeed/pull/3238), [#3269](https://github.com/lightseekorg/tokenspeed/pull/3269), [#3327](https://github.com/lightseekorg/tokenspeed/pull/3327), [#3494](https://github.com/lightseekorg/tokenspeed/pull/3494), [#3527](https://github.com/lightseekorg/tokenspeed/pull/3527), [#3645](https://github.com/lightseekorg/tokenspeed/pull/3645), ... (20 total) |
| `python/tokenspeed/runtime/models/kimi_k3_comm.py` | [#1062](https://github.com/lightseekorg/tokenspeed/pull/1062), [#1128](https://github.com/lightseekorg/tokenspeed/pull/1128), [#1174](https://github.com/lightseekorg/tokenspeed/pull/1174), [#1300](https://github.com/lightseekorg/tokenspeed/pull/1300), [#1318](https://github.com/lightseekorg/tokenspeed/pull/1318), [#1330](https://github.com/lightseekorg/tokenspeed/pull/1330), [#1358](https://github.com/lightseekorg/tokenspeed/pull/1358), [#1383](https://github.com/lightseekorg/tokenspeed/pull/1383), [#1457](https://github.com/lightseekorg/tokenspeed/pull/1457), [#1471](https://github.com/lightseekorg/tokenspeed/pull/1471), [#1489](https://github.com/lightseekorg/tokenspeed/pull/1489), [#1539](https://github.com/lightseekorg/tokenspeed/pull/1539), ... (35 total) |
| `python/tokenspeed/runtime/models/kimi_k3_deepep.py` | [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1790](https://github.com/lightseekorg/tokenspeed/pull/1790), [#4347](https://github.com/lightseekorg/tokenspeed/pull/4347), [#4771](https://github.com/lightseekorg/tokenspeed/pull/4771) |
| `python/tokenspeed/runtime/models/kimi_k3_dspark.py` | [#924](https://github.com/lightseekorg/tokenspeed/pull/924), [#995](https://github.com/lightseekorg/tokenspeed/pull/995), [#1031](https://github.com/lightseekorg/tokenspeed/pull/1031), [#1060](https://github.com/lightseekorg/tokenspeed/pull/1060), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#3239](https://github.com/lightseekorg/tokenspeed/pull/3239), [#3276](https://github.com/lightseekorg/tokenspeed/pull/3276), [#3297](https://github.com/lightseekorg/tokenspeed/pull/3297), [#3494](https://github.com/lightseekorg/tokenspeed/pull/3494), [#3545](https://github.com/lightseekorg/tokenspeed/pull/3545), [#3719](https://github.com/lightseekorg/tokenspeed/pull/3719) |
| `python/tokenspeed/runtime/models/kimi_k3_nextn.py` | [#822](https://github.com/lightseekorg/tokenspeed/pull/822), [#919](https://github.com/lightseekorg/tokenspeed/pull/919), [#1060](https://github.com/lightseekorg/tokenspeed/pull/1060), [#1102](https://github.com/lightseekorg/tokenspeed/pull/1102), [#1383](https://github.com/lightseekorg/tokenspeed/pull/1383), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1790](https://github.com/lightseekorg/tokenspeed/pull/1790), [#2115](https://github.com/lightseekorg/tokenspeed/pull/2115), [#3613](https://github.com/lightseekorg/tokenspeed/pull/3613) |
| `python/tokenspeed/runtime/models/kimi_k3_projection.py` | [#2115](https://github.com/lightseekorg/tokenspeed/pull/2115), [#3527](https://github.com/lightseekorg/tokenspeed/pull/3527), [#4679](https://github.com/lightseekorg/tokenspeed/pull/4679) |
| `python/tokenspeed/runtime/models/moonvit.py` | [#822](https://github.com/lightseekorg/tokenspeed/pull/822) |
| `test/agentic_benchmark/kimi_k2.5/sglang/agentic_bench.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/sglang/collect_outputs.py` | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326) |
| `test/agentic_benchmark/kimi_k2.5/sglang/configs/attn_tp4_moe_ep4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/sglang/configs/attn_tp4_moe_tp4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md` | [#1340](https://github.com/lightseekorg/tokenspeed/pull/1340) |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/agentic_bench.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/collect_outputs.py` | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326) |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_dp8_moe_ep8.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_dp8_moe_tp8.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_tp4_moe_ep4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_tp4_moe_tp4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_tp8_moe_ep8.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/tokenspeed/configs/attn_tp8_moe_tp8.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/README.md` | [#1340](https://github.com/lightseekorg/tokenspeed/pull/1340) |
| `test/agentic_benchmark/kimi_k2.5/trtllm/agentic_bench.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/collect_outputs.py` | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326) |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_dp8_moe_ep8.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_dp8_moe_tp8.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_tp4_moe_ep4.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_tp4_moe_tp4.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_tp8_moe_ep8.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/trtllm/configs/attn_tp8_moe_tp8.yaml` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/vllm/agentic_bench.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/vllm/collect_outputs.py` | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326) |
| `test/agentic_benchmark/kimi_k2.5/vllm/configs/attn_tp4_moe_ep4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k2.5/vllm/configs/attn_tp4_moe_tp4.sh` | 未匹配到收录的 PR |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891), [#4892](https://github.com/lightseekorg/tokenspeed/pull/4892) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/agentx_client.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/bench_agentx.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/agg_dcp8.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/gateway.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2.json` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2_services.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/engine_control.py` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/serve_dcp8.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/serve_dwdp16_dep16.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584), [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) |
| `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` | [#1187](https://github.com/lightseekorg/tokenspeed/pull/1187), [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326), [#1853](https://github.com/lightseekorg/tokenspeed/pull/1853), [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) |
| `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326), [#1456](https://github.com/lightseekorg/tokenspeed/pull/1456), [#1853](https://github.com/lightseekorg/tokenspeed/pull/1853), [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) |
| `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` | [#1187](https://github.com/lightseekorg/tokenspeed/pull/1187), [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326), [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) |
| `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` | [#1187](https://github.com/lightseekorg/tokenspeed/pull/1187), [#1242](https://github.com/lightseekorg/tokenspeed/pull/1242), [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326), [#2282](https://github.com/lightseekorg/tokenspeed/pull/2282), [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) |
| `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` | [#1187](https://github.com/lightseekorg/tokenspeed/pull/1187), [#1242](https://github.com/lightseekorg/tokenspeed/pull/1242), [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326), [#2282](https://github.com/lightseekorg/tokenspeed/pull/2282), [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/README.md` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/agentx_client.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/bench_agentx.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/agg_dcp8.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/gateway.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2.json` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/engine_control.py` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/serve_dcp8.sh` | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/serve_dwdp16_dep16.sh` | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860), [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) |
| `test/ci/deepswe/install_kimi_code.sh` | 未匹配到收录的 PR |
| `test/ci/deepswe/kimi_code_environment.py` | 未匹配到收录的 PR |
| `test/ci/deepswe/kimi_code_pier_agent.py` | 未匹配到收录的 PR |
| `test/ci/deepswe/test_kimi_code.py` | 未匹配到收录的 PR |
| `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml` | [#806](https://github.com/lightseekorg/tokenspeed/pull/806) |
| `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` | [#806](https://github.com/lightseekorg/tokenspeed/pull/806), [#1684](https://github.com/lightseekorg/tokenspeed/pull/1684) |
| `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml` | [#806](https://github.com/lightseekorg/tokenspeed/pull/806) |
| `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml` | [#806](https://github.com/lightseekorg/tokenspeed/pull/806) |
| ... | 120 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc)（2026-12-26）
- git 追溯 PR 数: 193
- 原文档显式引用补充 PR 数: 31
- 当前文档总 PR 数: 224
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-05-08 | [#29](https://github.com/lightseekorg/tokenspeed/pull/29) | merged | Add Kimi K2.5 agentic perf CI task | perf YAML, CI pipeline |
| 2026-05-13 | [#126](https://github.com/lightseekorg/tokenspeed/pull/126) | merged | perf(K2.5): Optimize lm_head | `logits_processor.py`, CUDA `lm_head_gemm` |
| 2026-05-20 | [#184](https://github.com/lightseekorg/tokenspeed/pull/184) | merged | perf(K2.5): optimize top_k_renorm_prob + top_p_renorm_prob | fused sampling CUDA, backend/server args |
| 2026-05-28 | [#253](https://github.com/lightseekorg/tokenspeed/pull/253) | merged | ci(eval): add Kimi-K2.5-NVFP4 ocr_bench task | OCR eval YAML |
| 2026-06-14 | [#444](https://github.com/lightseekorg/tokenspeed/pull/444) | merged | feat(moe): add trtllm mxint4 MoE path for Kimi-K2.x | MXINT4 weights and FlashInfer TRT-LLM MoE op |
| 2026-06-15 | [#418](https://github.com/lightseekorg/tokenspeed/pull/418) | merged | Add InstantTensor weight loader | loader, weight utils, `kimi_k25.py`, docs/CI |
| 2026-06-16 | [#454](https://github.com/lightseekorg/tokenspeed/pull/454) | merged | [AMD] Support Kimi K2.5 MXFP4 serving | MXFP4 layers, dense path, MLA backend, Kimi model |
| 2026-06-19 | [#477](https://github.com/lightseekorg/tokenspeed/pull/477) | merged | perf(kernel): Optimize Kimi Vision FA4 QKV + RoPE | Kimi model, mm attention, packed complex rotary |
| 2026-06-19 | [#482](https://github.com/lightseekorg/tokenspeed/pull/482) | merged | ci: use FA4 mm attention for Kimi OCR eval | OCR eval YAML |
| 2026-06-23 | [#354](https://github.com/lightseekorg/tokenspeed/pull/354) | merged | feat(video) Generalize multimodal runtime support and add Qwen3.5 video | `python/tokenspeed/runtime/multimodal/encoder_cudagraph.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/multimodal/embedder.py` |
| 2026-06-26 | [#476](https://github.com/lightseekorg/tokenspeed/pull/476) | merged | Add AMD Kimi MXFP4 CI job | AMD eval YAML, MLA metadata unit test |
| 2026-07-07 | [#596](https://github.com/lightseekorg/tokenspeed/pull/596) | merged | fix(spec): fix Kimi DP EAGLE3 mixed-step hang | `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/models/deepseek_v3.py`, `python/tokenspeed/runtime/models/qwen3_5_nextn.py` |
| 2026-07-25 | [#795](https://github.com/lightseekorg/tokenspeed/pull/795) | merged | feat: support EAGLE3.1 for Deepseek EAGLE MLA / Kimi K2.7 Code | `python/tokenspeed/runtime/models/deepseek_v3.py` |
| 2026-07-26 | [#806](https://github.com/lightseekorg/tokenspeed/pull/806) | merged | fix(ci): extend Kimi engine startup timeout | `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml` |
| 2026-07-26 | [#797](https://github.com/lightseekorg/tokenspeed/pull/797) | merged | fix(runtime): support incremental DFlash capture for Kimi | `python/tokenspeed/runtime/models/kimi_k25.py` |
| 2026-07-27 | [#822](https://github.com/lightseekorg/tokenspeed/pull/822) | merged | feat(kimi-k3): integrate Kimi K3 support | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/moonvit.py`, `python/tokenspeed/runtime/models/kimi_k25.py` |
| 2026-07-27 | [#821](https://github.com/lightseekorg/tokenspeed/pull/821) | merged | docs(kimi-k3): add deployment recipe | `docs/recipes/models.md` |
| 2026-07-30 | [#843](https://github.com/lightseekorg/tokenspeed/pull/843) | merged | ci(kimi-k3): add 8-GPU TP8/EP8 AIME26 eval and 4k/1k perf tasks | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` |
| 2026-07-30 | [#847](https://github.com/lightseekorg/tokenspeed/pull/847) | merged | fix(kimi3): correct AMD KDA safe gate | `tokenspeed-kernel/test/kimi3_reference.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/kda.py` |
| 2026-07-30 | [#852](https://github.com/lightseekorg/tokenspeed/pull/852) | merged | refactor(kimi-k3): replace tokenspeed-situ sidecar with flashinfer native SiTU MoE | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-03 | [#876](https://github.com/lightseekorg/tokenspeed/pull/876) | merged | chore(kimi-k3): serve on GB200 -- LCM packing, layer derivation, kda la… | `test/runtime/test_kimi_k3_config.py`, `python/tokenspeed/runtime/multimodal/shm_transport.py`, `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` |
| 2026-08-03 | [#906](https://github.com/lightseekorg/tokenspeed/pull/906) | merged | Kimi K3 support dummy weight | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-03 | [#909](https://github.com/lightseekorg/tokenspeed/pull/909) | merged | fix(k3): derive Kimi-K3 KDA page packing from the MLA plane size | `test/runtime/test_kimi_k3_cache_spec.py`, `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` |
| 2026-08-04 | [#921](https://github.com/lightseekorg/tokenspeed/pull/921) | merged | perf(kimi-k3): warm up the 4k benchmark shape | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` |
| 2026-08-04 | [#935](https://github.com/lightseekorg/tokenspeed/pull/935) | merged | fix(ci): stabilize Kimi K3 perf metrics | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` |
| 2026-08-05 | [#926](https://github.com/lightseekorg/tokenspeed/pull/926) | merged | perf(kimi-k3): router cublas dispatch, grouped MoE-join reduce | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-06 | [#958](https://github.com/lightseekorg/tokenspeed/pull/958) | merged | fix(k3): fix eagle3 for kimi k3 | `test/runtime/models/test_kimi_k3_eagle3_e2e.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_eagle3.py` |
| 2026-08-07 | [#919](https://github.com/lightseekorg/tokenspeed/pull/919) | merged | perf(kimi3): fuse semantic MLA decode stages | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-07 | [#924](https://github.com/lightseekorg/tokenspeed/pull/924) | merged | feat(dspark): complete Kimi K3 draft execution | `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-08 | [#878](https://github.com/lightseekorg/tokenspeed/pull/878) | merged | perf: Optimize Kimi K3 MoE input projections and low-token decode | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/kimi3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-08 | [#995](https://github.com/lightseekorg/tokenspeed/pull/995) | merged | feat(K3): Support K3 On H200 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py` |
| 2026-08-11 | [#1012](https://github.com/lightseekorg/tokenspeed/pull/1012) | merged | fix(k3): restore DSpark cache view on unified arena | `test/runtime/test_kimi_k3_cache_pool.py`, `test/runtime/test_kimi_k3_cache_spec.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/mla.py` |
| 2026-08-11 | [#1056](https://github.com/lightseekorg/tokenspeed/pull/1056) | merged | fix(k3): advance attnres launch and join | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/models/test_kimi_k3_attnres_hoist.py` |
| 2026-08-12 | [#959](https://github.com/lightseekorg/tokenspeed/pull/959) | merged | perf(kimi3): fuse AttnRes projection and collectives | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-12 | [#1038](https://github.com/lightseekorg/tokenspeed/pull/1038) | merged | perf(kimi3): fuse MoE norm projection and collectives | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-13 | [#1060](https://github.com/lightseekorg/tokenspeed/pull/1060) | merged | feat(kimi-k3): support cross-DP EP token gather | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py` |
| 2026-08-13 | [#1084](https://github.com/lightseekorg/tokenspeed/pull/1084) | merged | perf(kimi-k3): keep small AMD decode batches on one stream | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-14 | [#957](https://github.com/lightseekorg/tokenspeed/pull/957) | merged | perf(k3): latent moe multicast tail | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-14 | [#1086](https://github.com/lightseekorg/tokenspeed/pull/1086) | merged | perf(kimi3): fuse KDA decode core | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-14 | [#1089](https://github.com/lightseekorg/tokenspeed/pull/1089) | merged | perf(kimi3): fuse batched AttnRes graph on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py` |
| 2026-08-15 | [#1102](https://github.com/lightseekorg/tokenspeed/pull/1102) | merged | perf(k3): fold the latent-tail projection into the reduction epilogue and pool its symmetric buffers | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/layers/test_kimi_k3_addmm_fold.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py` |
| 2026-08-15 | [#1109](https://github.com/lightseekorg/tokenspeed/pull/1109) | merged | ci(kimi-k3): refresh MI35x perf baseline | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` |
| 2026-08-17 | [#1062](https://github.com/lightseekorg/tokenspeed/pull/1062) | merged | perf(kimi3): fold the MoE finalize into the multicast latent tail (+ extract the K3 comm layer) | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-18 | [#1121](https://github.com/lightseekorg/tokenspeed/pull/1121) | merged | ci(kimi-k3): exercise DSpark in the AIME26 gate | `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` |
| 2026-08-18 | [#1131](https://github.com/lightseekorg/tokenspeed/pull/1131) | merged | ci: run Kimi K3 on two GB300 Slurm nodes | `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-08-19 | [#1128](https://github.com/lightseekorg/tokenspeed/pull/1128) | merged | Support nvidia/Kimi-K3-NVFP4: ModelOpt FP8_PB_WO attention + NVFP4 SiTU MoE | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-19 | [#1129](https://github.com/lightseekorg/tokenspeed/pull/1129) | merged | perf(kimi3): avoid packed KDA QKV copies | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_attn_res.py` |
| 2026-08-19 | [#1147](https://github.com/lightseekorg/tokenspeed/pull/1147) | merged | perf(cache): sparsify and budget Kimi-K3 state cache | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_spec.py` |
| 2026-08-19 | [#1155](https://github.com/lightseekorg/tokenspeed/pull/1155) | merged | ci: load GB300 Kimi weights from local RAID | `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-08-20 | [#1157](https://github.com/lightseekorg/tokenspeed/pull/1157) | merged | perf(k3): route decode GEMV per shape | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-20 | [#1159](https://github.com/lightseekorg/tokenspeed/pull/1159) | merged | ci: add GB300 two-node AIME26 gates for K3-NVFP4 and K3-NVFP4+DSpark | `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-08-20 | [#1179](https://github.com/lightseekorg/tokenspeed/pull/1179) | merged | perf(k3): ll bf16 router GEMM | `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-21 | [#1165](https://github.com/lightseekorg/tokenspeed/pull/1165) | merged | ci: add manual K3 DSpark vision evals | `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` |
| 2026-08-21 | [#1184](https://github.com/lightseekorg/tokenspeed/pull/1184) | merged | perf(k3): route a whole verify window through the packed top-k | `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` |
| 2026-08-22 | [#1200](https://github.com/lightseekorg/tokenspeed/pull/1200) | merged | perf(gemm): route the unrouted K3 decode projections | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-22 | [#1203](https://github.com/lightseekorg/tokenspeed/pull/1203) | merged | ci: move Kimi K3 benchmarks to MI350 | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` |
| 2026-08-23 | [#1031](https://github.com/lightseekorg/tokenspeed/pull/1031) | merged | feat(kimi-k3): serve DSpark drafts (fc_norm + AttnRes tap) | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` |
| 2026-08-23 | [#1174](https://github.com/lightseekorg/tokenspeed/pull/1174) | merged | perf(k3): extend latent-tail fusion to M64 with split collectives | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-08-23 | [#1187](https://github.com/lightseekorg/tokenspeed/pull/1187) | merged | test: kimi-k3 agentic decode-throughput bench | `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` |
| 2026-08-24 | [#1135](https://github.com/lightseekorg/tokenspeed/pull/1135) | merged | perf(kimi3): tune small-batch latent projection | `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` |
| 2026-08-24 | [#1225](https://github.com/lightseekorg/tokenspeed/pull/1225) | merged | ci(k3): give the Slurm aime26 gates the budget their context window allow | `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-08-25 | [#1242](https://github.com/lightseekorg/tokenspeed/pull/1242) | merged | chore(kimi-k3): use TokenSpeed MLA for agentic drafter | `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` |
| 2026-08-27 | [#1140](https://github.com/lightseekorg/tokenspeed/pull/1140) | merged | perf(kimi-k3): tune small-M MoE decode | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-27 | [#1152](https://github.com/lightseekorg/tokenspeed/pull/1152) | merged | fix(cache): support attention-DP for Kimi-K3 by deriving the MLA packing from the KDA state size | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-27 | [#1263](https://github.com/lightseekorg/tokenspeed/pull/1263) | merged | perf(kimi-k3): select SiTU routing by forward phase | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-08-27 | [#1270](https://github.com/lightseekorg/tokenspeed/pull/1270) | merged | fix(kimi3): warm the MoE auxiliary stream before graph capture | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-08-28 | [#1283](https://github.com/lightseekorg/tokenspeed/pull/1283) | merged | ci(kimi-k3): cover TP8/EP1 on gfx950 with manual trigger | `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-08-29 | [#1280](https://github.com/lightseekorg/tokenspeed/pull/1280) | merged | ci: run Kimi K3 vision evals nightly | `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` |
| 2026-08-29 | [#1289](https://github.com/lightseekorg/tokenspeed/pull/1289) | merged | ci: fix kimi k3 perf tokenizer cache | `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` |
| 2026-08-29 | [#1300](https://github.com/lightseekorg/tokenspeed/pull/1300) | merged | perf(k3): end the fused MoE tail at its profit edge, not its capacity | `python/tokenspeed/runtime/models/kimi_k3_comm.py` |
| 2026-08-30 | [#1306](https://github.com/lightseekorg/tokenspeed/pull/1306) | merged | ci: add B300 Kimi K3 DeepSWE workflow | `test/ci/eval/kimi-k3-deepswe-b300.yaml` |
| 2026-08-30 | [#1315](https://github.com/lightseekorg/tokenspeed/pull/1315) | merged | ci: trust Kimi K3 tokenizer code | `test/ci/eval/kimi-k3-deepswe-b300.yaml` |
| 2026-08-31 | [#1318](https://github.com/lightseekorg/tokenspeed/pull/1318) | merged | perf(k3): decode gates, GEMV route QA, and FlashInfer 0.6.18 re-tune | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-08-31 | [#1330](https://github.com/lightseekorg/tokenspeed/pull/1330) | merged | perf(kimi3): let the MoE tail join its reductions without a lane | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-09-01 | [#1340](https://github.com/lightseekorg/tokenspeed/pull/1340) | merged | docs: fix kimi_k2.5 agentic bench README cd paths | `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md`, `test/agentic_benchmark/kimi_k2.5/trtllm/README.md` |
| 2026-09-01 | [#1358](https://github.com/lightseekorg/tokenspeed/pull/1358) | merged | perf(kimi-k3): project the router, routed latent and shared gate/up together | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-09-03 | [#1375](https://github.com/lightseekorg/tokenspeed/pull/1375) | merged | perf(k3): optimize prefill MoE blocks on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-09-03 | [#1379](https://github.com/lightseekorg/tokenspeed/pull/1379) | merged | ci(kimi-k3): use EAGLE3 for AMD eval and perf gates | `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` |
| 2026-09-03 | [#1394](https://github.com/lightseekorg/tokenspeed/pull/1394) | merged | perf(k3): accelerate TP8/EP1 EAGLE3 verification | `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md` |
| 2026-09-04 | [#1326](https://github.com/lightseekorg/tokenspeed/pull/1326) | merged | test: update k3 agentic bench | `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` |
| 2026-09-08 | [#1383](https://github.com/lightseekorg/tokenspeed/pull/1383) | merged | perf(k3): shard the latent MoE down projection by column | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py` |
| 2026-09-09 | [#1456](https://github.com/lightseekorg/tokenspeed/pull/1456) | merged | test: update k3 agentic bench (disagg part 1) | `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/p_bench.slurm` |
| 2026-09-10 | [#1457](https://github.com/lightseekorg/tokenspeed/pull/1457) | merged | feat(k3): reserve Iris buffers before KV cache sizing | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-10 | [#1458](https://github.com/lightseekorg/tokenspeed/pull/1458) | merged | perf(kimi3): add gfx1250 large-M WMMA projections | `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py` |
| 2026-09-10 | [#1471](https://github.com/lightseekorg/tokenspeed/pull/1471) | merged | perf(kimi-k3): extend Iris all reduce window for moe | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-12 | [#1489](https://github.com/lightseekorg/tokenspeed/pull/1489) | merged | perf(k3): serve the attention reduce from the tokenspeed collective | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_attn_res.py` |
| 2026-09-14 | [#1539](https://github.com/lightseekorg/tokenspeed/pull/1539) | merged | fix(kimi-k3): restore EAGLE3 prefill numerics | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-15 | [#1550](https://github.com/lightseekorg/tokenspeed/pull/1550) | merged | revert(kimi-k3): restore TP8 producer-direct window | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-15 | [#1563](https://github.com/lightseekorg/tokenspeed/pull/1563) | merged | feat(kimi-k3): support MoE all-to-all for attention DP | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-09-17 | [#1541](https://github.com/lightseekorg/tokenspeed/pull/1541) | merged | perf(k3): implement iris barrier free lamport all reduce for small M | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-17 | [#1545](https://github.com/lightseekorg/tokenspeed/pull/1545) | merged | perf(kimi-k3): select Iris fused push AR+attnres+rmsnorm through M=16 | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py` |
| 2026-09-18 | [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634) | merged | feat(kimi-k3): support Hopper PD with DeepEP and DSpark | `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py` |
| 2026-09-18 | [#1635](https://github.com/lightseekorg/tokenspeed/pull/1635) | merged | feat(kimi-k3): add NVFP4 MegaMoE and opt-in autotuning | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-09-18 | [#1638](https://github.com/lightseekorg/tokenspeed/pull/1638) | merged | feat(kimi-k3): fuse sharded latent down proj with NVFP4 quantize | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-09-21 | [#1684](https://github.com/lightseekorg/tokenspeed/pull/1684) | merged | fix(ci): extend Kimi EAGLE3 AIME25 token budget | `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` |
| 2026-09-22 | [#1726](https://github.com/lightseekorg/tokenspeed/pull/1726) | merged | ci: move GB300 Kimi K3 TP8 evaluations to nightly | `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` |
| 2026-09-24 | [#1740](https://github.com/lightseekorg/tokenspeed/pull/1740) | merged | ci: benchmark Kimi-K3 EAGLE3 with TP8 EP1 at 50K/500 C16 | `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` |
| 2026-09-25 | [#1725](https://github.com/lightseekorg/tokenspeed/pull/1725) | merged | ci(amd-kernel): Add Kimi K3 MoE Kernel Benchmarks | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` |
| 2026-09-26 | [#1807](https://github.com/lightseekorg/tokenspeed/pull/1807) | merged | ci(amd-kernel): Add Kimi K3 MLA Kernel Benchmarks | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` |
| 2026-09-27 | [#1795](https://github.com/lightseekorg/tokenspeed/pull/1795) | merged | perf(kimi3): split-K gfx1250 decode GEMMs and widen AttnRes | `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/mm.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` |
| 2026-09-28 | [#1768](https://github.com/lightseekorg/tokenspeed/pull/1768) | merged | refactor(kimi3): select packed sigmoid top-k from the registry | `test/runtime/layers/test_kimi_moe_topk_gfx950.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py`, `tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py` |
| 2026-09-28 | [#1828](https://github.com/lightseekorg/tokenspeed/pull/1828) | merged | ci(amd-kernel): Add Kimi K3 a16w16 GEMM benchmark cases | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` |
| 2026-09-29 | [#1796](https://github.com/lightseekorg/tokenspeed/pull/1796) | merged | perf(kimi3): skip the C16 MoE cat on gfx1250 | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py` |
| 2026-09-29 | [#1855](https://github.com/lightseekorg/tokenspeed/pull/1855) | merged | feat(amd): Add K3 support in Gluon MegaMoE | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-09-30 | [#1771](https://github.com/lightseekorg/tokenspeed/pull/1771) | merged | perf(kimi-k3): split post moe all reduce in prefill and shard the moe tail | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-09-30 | [#1845](https://github.com/lightseekorg/tokenspeed/pull/1845) | merged | refactor(kimi-k3): refactor and optimize latent MoE tail | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-09-30 | [#1884](https://github.com/lightseekorg/tokenspeed/pull/1884) | merged | ci(amd-kernel): Add Kimi K3 KDA prefill benchmark cases | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` |
| 2026-10-01 | [#1790](https://github.com/lightseekorg/tokenspeed/pull/1790) | merged | perf(kimi-k3): shard prefill attention reduction and attnres | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py` |
| 2026-10-01 | [#1853](https://github.com/lightseekorg/tokenspeed/pull/1853) | merged | feat(DCP): Add Kimi K3 DCP support to the CuTe MLA backend | `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh`, `test/runtime/test_kimi_k3_mla.py`, `test/runtime/test_kimi_k3_cudagraph.py` |
| 2026-10-01 | [#1898](https://github.com/lightseekorg/tokenspeed/pull/1898) | merged | feat(amd): serve AMD Quark MXFP4 Kimi K3 with per-layer FP8 attention | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py` |
| 2026-10-01 | [#1912](https://github.com/lightseekorg/tokenspeed/pull/1912) | merged | Fix KimiLinearMoE native layer state for attention DP | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-10-01 | [#1913](https://github.com/lightseekorg/tokenspeed/pull/1913) | merged | feat(gemm): add Gluon gfx950 decode GEMM for Kimi K3 | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` |
| 2026-10-02 | [#1896](https://github.com/lightseekorg/tokenspeed/pull/1896) | merged | ci(amd-kernel): Benchmark Kimi K3 fused KDA decode, verify and replay | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` |
| 2026-10-02 | [#1923](https://github.com/lightseekorg/tokenspeed/pull/1923) | merged | perf(amd): unify k3 attention all reduce selection | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-10-02 | [#1937](https://github.com/lightseekorg/tokenspeed/pull/1937) | merged | ci(amd-kernel): Benchmark Kimi K3 MLA verify on the query axis | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` |
| 2026-10-03 | [#1943](https://github.com/lightseekorg/tokenspeed/pull/1943) | merged | ci(amd-kernel): Update Kimi K3 decode GEMM cases | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` |
| 2026-10-03 | [#1944](https://github.com/lightseekorg/tokenspeed/pull/1944) | merged | ci(amd-kernel): Benchmark Kimi K3 MLA cached extend | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` |
| 2026-10-03 | [#1946](https://github.com/lightseekorg/tokenspeed/pull/1946) | merged | perf(amd): route Kimi K3 prefill projections to Gluon large-M GEMM | `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` |
| 2026-10-03 | [#1947](https://github.com/lightseekorg/tokenspeed/pull/1947) | merged | ci(amd-kernel): Benchmark Kimi K3 AttnRes prefill mixing | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json` |
| 2026-10-03 | [#1948](https://github.com/lightseekorg/tokenspeed/pull/1948) | merged | ci(amd): Raise Kimi K3 EAGLE3 50K/500 perf reference | `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` |
| 2026-10-04 | [#1966](https://github.com/lightseekorg/tokenspeed/pull/1966) | merged | perf(amd): Fuse K3 latent up-projection add3 for decode batches | `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` |
| 2026-10-04 | [#1992](https://github.com/lightseekorg/tokenspeed/pull/1992) | merged | fix(ci): drop expert-placement flags from Kimi-K3 AMD job | `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` |
| 2026-10-09 | [#2022](https://github.com/lightseekorg/tokenspeed/pull/2022) | merged | perf(kimi-k3): streamline gfx950 AttnRes blending | `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/attn_res.py` |
| 2026-10-09 | [#2115](https://github.com/lightseekorg/tokenspeed/pull/2115) | merged | feat(kimi-k3): [3/3] support QKV and output projection TP in DEP mode | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_projection.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py` |
| 2026-10-12 | [#2029](https://github.com/lightseekorg/tokenspeed/pull/2029) | merged | perf(amd): speed up Kimi K3 EAGLE3 decode on gfx1250 | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-10-13 | [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) | merged | test: improve Kimi-K3 P/D benchmarks and decode measurements | `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` |
| 2026-10-15 | [#2349](https://github.com/lightseekorg/tokenspeed/pull/2349) | merged | perf(kimi-k3): fuse attention output processing with FP8 quantization | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/distributed/test_kimi_k3_projection_tp.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` |
| 2026-10-21 | [#2337](https://github.com/lightseekorg/tokenspeed/pull/2337) | merged | perf(moe): write K3 NVFP4 inputs directly into the MegaMoE workspace | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-10-23 | [#2626](https://github.com/lightseekorg/tokenspeed/pull/2626) | merged | perf(kimi3): drop the KDA q\|k\|v copy and retile two FP8 quantizers in prefill | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_kimi_k3_config.py` |
| 2026-10-23 | [#2282](https://github.com/lightseekorg/tokenspeed/pull/2282) | merged | test: add Kimi K3 AgentX benchmarks with native InferenceX | `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm` |
| 2026-10-29 | [#2800](https://github.com/lightseekorg/tokenspeed/pull/2800) | merged | perf(kimi-k3): accelerate Kimi-K3 routing with a vendored CUDA kernel | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu`, `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py` |
| 2026-11-02 | [#2915](https://github.com/lightseekorg/tokenspeed/pull/2915) | merged | perf(kimi-k3): run the TP8 decode MoE as one mailbox chain | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-11-03 | [#2949](https://github.com/lightseekorg/tokenspeed/pull/2949) | merged | perf(kimi-k3): run TP8 decode layers through the mailbox chain | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_dspark_capture.py` |
| 2026-11-05 | [#3015](https://github.com/lightseekorg/tokenspeed/pull/3015) | merged | feat(kimi-k31): support Kimi-K3.1 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/configs/kimi_k3_config.py` |
| 2026-11-06 | [#3083](https://github.com/lightseekorg/tokenspeed/pull/3083) | merged | perf(kimi-k31): trim four launches from each DSA layer's decode prologue | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py` |
| 2026-11-07 | [#3111](https://github.com/lightseekorg/tokenspeed/pull/3111) | merged | feat(kimi-k31): replay prefill CUDA graphs on the aggregated role by default | `test/runtime/test_kimi_k31.py`, `python/tokenspeed/runtime/layers/attention/configs/dsa.py` |
| 2026-11-07 | [#3130](https://github.com/lightseekorg/tokenspeed/pull/3130) | merged | fix(kimi-k25): derive the absorbed MLA weights under dummy loading | `python/tokenspeed/runtime/models/kimi_k25.py` |
| 2026-11-09 | [#3199](https://github.com/lightseekorg/tokenspeed/pull/3199) | merged | perf(kimi-k3): release the B5-8 decode experts early and prefetch the next weights into L2 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k3_decode_chain.py` |
| 2026-11-09 | [#3206](https://github.com/lightseekorg/tokenspeed/pull/3206) | merged | perf(dsa): fuse the Kimi-K3.1 decode indexer tail and its index query quantization | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-11-10 | [#3239](https://github.com/lightseekorg/tokenspeed/pull/3239) | merged | refactor(models): build the K3 DSpark draft layer on DFlashDecoderLayer's construction hooks | `python/tokenspeed/runtime/models/kimi_k3_dspark.py` |
| 2026-11-10 | [#3238](https://github.com/lightseekorg/tokenspeed/pull/3238) | merged | perf(kimi-k31): project the indexer keys in the decode chain's input projection | `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k31.py` |
| 2026-11-10 | [#3269](https://github.com/lightseekorg/tokenspeed/pull/3269) | merged | perf(kimi-k31): run the DSA decode front in one cluster launch | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py` |
| 2026-11-10 | [#3276](https://github.com/lightseekorg/tokenspeed/pull/3276) | merged | perf(dspark): shard the K3 draft's context projection and fuse its KV writes | `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_dspark_context_projection.py`, `test/runtime/test_kimi_k3_dspark_model.py` |
| 2026-11-11 | [#3196](https://github.com/lightseekorg/tokenspeed/pull/3196) | merged | ci(amd): add Kimi-K3.1 Pro workflows | `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` |
| 2026-11-12 | [#3327](https://github.com/lightseekorg/tokenspeed/pull/3327) | merged | perf(kimi-k31): select a DSA decode round's top-k beside the query absorption | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-11-13 | [#3378](https://github.com/lightseekorg/tokenspeed/pull/3378) | merged | fix(kimi): answer stores_capture_taps from the multimodal wrappers | `python/tokenspeed/runtime/models/kimi_k25.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-11-13 | [#3207](https://github.com/lightseekorg/tokenspeed/pull/3207) | merged | perf(kimi-k3): fuse large attention-DP input projections with vendored front programs | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_kernel.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_b36cca5dfbea2e45cbac_kernel.cu` |
| 2026-11-14 | [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082) | merged | feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` |
| 2026-11-15 | [#3419](https://github.com/lightseekorg/tokenspeed/pull/3419) | merged | perf(k3): sum a wide o-projection in the multimem staging buffer | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-11-15 | [#3184](https://github.com/lightseekorg/tokenspeed/pull/3184) | merged | feat(k3.1): mxfp4 DSA index keys and a faster top-k on gfx950 | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-11-15 | [#3270](https://github.com/lightseekorg/tokenspeed/pull/3270) | merged | perf(k3.1): support prefill graphs and mixed batches for KVP8 | `test/runtime/test_kimi_k31.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py`, `python/tokenspeed/runtime/layers/attention/configs/dsa.py` |
| 2026-11-15 | [#3274](https://github.com/lightseekorg/tokenspeed/pull/3274) | merged | perf(k3.1): faster decode at speculative verify widths | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py` |
| 2026-11-15 | [#3297](https://github.com/lightseekorg/tokenspeed/pull/3297) | merged | feat(k3.1): support DSpark drafts on gfx950 | `python/tokenspeed/runtime/models/kimi_k3_dspark.py` |
| 2026-11-15 | [#3298](https://github.com/lightseekorg/tokenspeed/pull/3298) | merged | perf(k3.1): fuse MoE routing with the expert sort | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py`, `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` |
| 2026-11-16 | [#3483](https://github.com/lightseekorg/tokenspeed/pull/3483) | merged | perf(k3): generalize shared-expert collectives and fused TP projections | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` |
| 2026-11-16 | [#3491](https://github.com/lightseekorg/tokenspeed/pull/3491) | merged | perf(kimi-k3): add the residual to the shared partial beside the routed experts | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-11-18 | [#3545](https://github.com/lightseekorg/tokenspeed/pull/3545) | merged | feat(k3.1): serve the released DSpark GQA draft at KVP1 and KVP8 | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py` |
| 2026-11-18 | [#3493](https://github.com/lightseekorg/tokenspeed/pull/3493) | merged | perf(k3.1): fuse decode AttnRes mixes into the collectives on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` |
| 2026-11-18 | [#3494](https://github.com/lightseekorg/tokenspeed/pull/3494) | merged | perf(k3.1): Iris argmax exchange and fused DSpark/DSA GEMMs on gfx950 | `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-11-18 | [#3495](https://github.com/lightseekorg/tokenspeed/pull/3495) | merged | perf(k3.1): fuse the KDA verify preparation and o-projection reduce on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` |
| 2026-11-18 | [#3496](https://github.com/lightseekorg/tokenspeed/pull/3496) | merged | perf(k3.1): route the decode MoE rows in the latent gather on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_route.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` |
| 2026-11-19 | [#3613](https://github.com/lightseekorg/tokenspeed/pull/3613) | merged | feat(Kimi-K3): run each MoE layer's post-attention work as one gfx950 launch in single-request decode | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` |
| 2026-11-19 | [#3524](https://github.com/lightseekorg/tokenspeed/pull/3524) | merged | feat(kimi-k3): serve EP sizes that do not divide the experts | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_expert_placement.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-11-20 | [#3588](https://github.com/lightseekorg/tokenspeed/pull/3588) | merged | perf(moe): run Kimi-K3 NVFP4 SiTU experts on FlashInfer's CuTe DSL MoE | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-11-20 | [#3645](https://github.com/lightseekorg/tokenspeed/pull/3645) | merged | perf(dcp): merge and project K3.1's KVP decode partials in one CuTe DSL launch | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py` |
| 2026-11-21 | [#3691](https://github.com/lightseekorg/tokenspeed/pull/3691) | merged | perf(kimi-k3): share target cache planes with sliding drafts | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_pool.py` |
| 2026-11-21 | [#3615](https://github.com/lightseekorg/tokenspeed/pull/3615) | merged | ci(kimi-k3.1): gate AMD on the documented DSpark KVP8 recipe with an agentic replay | `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`, `test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml` |
| 2026-11-22 | [#3676](https://github.com/lightseekorg/tokenspeed/pull/3676) | merged | perf(dsa): run Kimi-K3.1's fused decode front under a KVP placement | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-11-22 | [#3719](https://github.com/lightseekorg/tokenspeed/pull/3719) | merged | perf(dspark): fuse the K3 draft's all-reduce into its boundary norms | `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_dspark_model.py` |
| 2026-11-23 | [#3527](https://github.com/lightseekorg/tokenspeed/pull/3527) | merged | feat: enable projection TP for Kimi-K3.1 DSA | `python/tokenspeed/runtime/models/kimi_k3_projection.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py` |
| 2026-11-24 | [#3755](https://github.com/lightseekorg/tokenspeed/pull/3755) | merged | perf(k3.1): fuse and speed up the c1 decode's small DSA and KDA kernels on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py` |
| 2026-11-27 | [#3860](https://github.com/lightseekorg/tokenspeed/pull/3860) | merged | test(agentic): add the Kimi K3 AgentX DWDP16 + DEP16 disaggregated recipe | `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh` |
| 2026-11-28 | [#3905](https://github.com/lightseekorg/tokenspeed/pull/3905) | merged | ci(amd-kernel): Retune Kimi K3 gfx950 benchmarks to K3.1 Pro AgentX shapes | `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` |
| 2026-12-01 | [#4035](https://github.com/lightseekorg/tokenspeed/pull/4035) | merged | perf(kernel): run Kimi K3.1's MXFP4 MoE, KDA and all-reduce fusion kernels on SM107 | `test/runtime/test_kimi_k3_kda.py`, `python/tokenspeed/runtime/layers/attention/backends/state/kda.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/allreduce_fusion.py` |
| 2026-12-01 | [#4036](https://github.com/lightseekorg/tokenspeed/pull/4036) | merged | feat(moe): add CuTe DSL MXFP4 prefill for Kimi K3 | `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-12-01 | [#3976](https://github.com/lightseekorg/tokenspeed/pull/3976) | merged | perf(k3.1): merge the KVP decode top-k across ranks and speed up DCP records on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/topk_gather_merge_bench.py` |
| 2026-12-01 | [#3977](https://github.com/lightseekorg/tokenspeed/pull/3977) | merged | perf(k3.1): gather the KVP8 decode query and fuse the value tail on gfx950 | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-12-01 | [#4062](https://github.com/lightseekorg/tokenspeed/pull/4062) | merged | ci(k3.1): stabilize agentic perf and trim redundant coverage | `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` |
| 2026-12-01 | [#4065](https://github.com/lightseekorg/tokenspeed/pull/4065) | merged | fix(k3.1): size the KVP top-k merge without Iris off gfx950 | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-12-01 | [#4066](https://github.com/lightseekorg/tokenspeed/pull/4066) | merged | fix(k3): keep the prepared K3 communication state across a forward reload | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-01 | [#3978](https://github.com/lightseekorg/tokenspeed/pull/3978) | merged | perf(k3.1): fuse the KDA prefill conv and speed up the retained verify on gfx950 | `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_kimi_k3_kda_eager_commit.py`, `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` |
| 2026-12-02 | [#3979](https://github.com/lightseekorg/tokenspeed/pull/3979) | merged | perf(k3.1): faster decode MoE, dense GEMMs and AttnRes collectives on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` |
| 2026-12-02 | [#3980](https://github.com/lightseekorg/tokenspeed/pull/3980) | merged | perf(k3.1): faster DSA prefill top-k and MXFP4 MoE prefill stage 1 on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_sharded_residual.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` |
| 2026-12-02 | [#4077](https://github.com/lightseekorg/tokenspeed/pull/4077) | merged | perf(k3): skip two Multimem staging copies per K3 prefill layer | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-03 | [#4004](https://github.com/lightseekorg/tokenspeed/pull/4004) | merged | feat(kimi-k3): route attention-TP slices under attention DP | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-12-04 | [#4205](https://github.com/lightseekorg/tokenspeed/pull/4205) | merged | perf(attention): fuse K3.1 prefill value gating | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py` |
| 2026-12-04 | [#4192](https://github.com/lightseekorg/tokenspeed/pull/4192) | merged | perf(gemm): one packed K3 MLA QKV-a/gate GEMM through the decode-verify rows on every GPU | `tokenspeed-kernel/test/test_kimi_prefill_ops.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` |
| 2026-12-04 | [#4203](https://github.com/lightseekorg/tokenspeed/pull/4203) | merged | feat(spec): serve Kimi-K3.1's v1 and v2 DFlash2 drafts on gfx950 | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_pool.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` |
| 2026-12-04 | [#4214](https://github.com/lightseekorg/tokenspeed/pull/4214) | merged | fix(kimi-k3): rewrite post-load derived weights in place on a live update | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_latent_front.py` |
| 2026-12-05 | [#4239](https://github.com/lightseekorg/tokenspeed/pull/4239) | merged | perf(gemm): fuse K3 projection and residual adds with CuTe DSL | `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3_kernel.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3.py` |
| 2026-12-05 | [#4230](https://github.com/lightseekorg/tokenspeed/pull/4230) | merged | perf(kimi-k3): one launch per decode all-reduce + AttnRes junction past the chain | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-05 | [#4232](https://github.com/lightseekorg/tokenspeed/pull/4232) | merged | perf(kimi-k3): one MoE front placement for every forward | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-12-05 | [#4254](https://github.com/lightseekorg/tokenspeed/pull/4254) | merged | test(kimi-k3): set up the AttnRes junction inputs in the NextN iris test | `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-05 | [#4235](https://github.com/lightseekorg/tokenspeed/pull/4235) | merged | perf(kimi-k3): prefill junctions keep the residual row-owned in one launch | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_sharded_residual.py` |
| 2026-12-06 | [#4286](https://github.com/lightseekorg/tokenspeed/pull/4286) | merged | fix(kimi-k3): keep row-owned residuals off EP MoE layers | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_sharded_residual.py` |
| 2026-12-06 | [#4258](https://github.com/lightseekorg/tokenspeed/pull/4258) | merged | perf(kimi-k3): one AttnRes junction for the block-write layers too | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-07 | [#4314](https://github.com/lightseekorg/tokenspeed/pull/4314) | merged | fix(attention): use direct FP8 query projection in K3.1 decode | `test/runtime/test_kimi_k31.py`, `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-07 | [#3826](https://github.com/lightseekorg/tokenspeed/pull/3826) | merged | fix(runtime): manage breakable graph storage across memory release | `python/tokenspeed/runtime/layers/attention/backends/state/prefill_capacity.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `test/runtime/execution/prefill_graph_memory.py` |
| 2026-12-08 | [#4390](https://github.com/lightseekorg/tokenspeed/pull/4390) | merged | ci(k3.1): raise the MI350 agentic perf reference | `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` |
| 2026-12-08 | [#4343](https://github.com/lightseekorg/tokenspeed/pull/4343) | merged | perf(k3.1): pad eager prefill to whole Iris row tiles and raise the row caps to 16384 on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_sharded_residual.py` |
| 2026-12-08 | [#4347](https://github.com/lightseekorg/tokenspeed/pull/4347) | merged | perf(kimi-k3): no experts for padded rows, chain at every row count, shared down rows on spare SMs | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `test/runtime/test_kimi_k3_decode_chain.py` |
| 2026-12-08 | [#4400](https://github.com/lightseekorg/tokenspeed/pull/4400) | merged | docs(kimi-k3.1): capture a decode graph per request count up to 16 on Vera Rubin | `docs/recipes/kimi-k3-1-pro.md` |
| 2026-12-09 | [#4427](https://github.com/lightseekorg/tokenspeed/pull/4427) | merged | docs(kimi-k3.1): offer 16k prefill chunks on Vera Rubin | `docs/recipes/kimi-k3-1-pro.md` |
| 2026-12-10 | [#4415](https://github.com/lightseekorg/tokenspeed/pull/4415) | merged | perf(dsa): optimize Kimi-K3.1 MXFP4 DSA decode front, query packing, and prefill gather | `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-12-10 | [#4439](https://github.com/lightseekorg/tokenspeed/pull/4439) | merged | perf(kimi-k3): column-split MoE router on wide prefill chunks | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-12-11 | [#4495](https://github.com/lightseekorg/tokenspeed/pull/4495) | merged | perf(kimi-k3): overlap the prefill row junction with its projection GEMM in row windows | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_row_windows.py` |
| 2026-12-12 | [#4584](https://github.com/lightseekorg/tokenspeed/pull/4584) | merged | test(agentx): consolidate Kimi K3 benchmarks and add K3.1 configs | `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/agg_dcp8.sh` |
| 2026-12-13 | [#4558](https://github.com/lightseekorg/tokenspeed/pull/4558) | merged | perf(k3.1): cut prefill indexer launches and hide the shared expert's gather on gfx950 | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` |
| 2026-12-14 | [#4655](https://github.com/lightseekorg/tokenspeed/pull/4655) | merged | feat(moe): support uneven DWDP weight shards and static expert placement for Kimi K3.1 | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py` |
| 2026-12-14 | [#4670](https://github.com/lightseekorg/tokenspeed/pull/4670) | merged | perf(kimi): optimize attention-DP MoE communication and fix residual buffer reuse | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-12-14 | [#4681](https://github.com/lightseekorg/tokenspeed/pull/4681) | merged | perf(moe): tune Kimi MXFP4 MegaMoE for small batches | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py` |
| 2026-12-14 | [#4672](https://github.com/lightseekorg/tokenspeed/pull/4672) | merged | fix(kimi): tune the split up projection and keep serial graphs fused | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-12-14 | [#4679](https://github.com/lightseekorg/tokenspeed/pull/4679) | merged | perf(dsa): optimize DCP indexer communication and fuse Kimi K3.1 input projections | `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_projection.py` |
| 2026-12-16 | [#4756](https://github.com/lightseekorg/tokenspeed/pull/4756) | merged | feat(kimi): support static expert placement with attention TP groups | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_expert_placement.py` |
| 2026-12-16 | [#4760](https://github.com/lightseekorg/tokenspeed/pull/4760) | merged | perf(kimi): overlap MegaMoE input preparation with shared expert computation | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-12-16 | [#4744](https://github.com/lightseekorg/tokenspeed/pull/4744) | merged | perf(k3.1): opt-in prefill graphs on a layerwise PD prefill server | `test/runtime/test_kimi_k31.py`, `docs/recipes/kimi-k3-1-pro.md`, `python/tokenspeed/runtime/layers/attention/configs/dsa.py` |
| 2026-12-16 | [#4385](https://github.com/lightseekorg/tokenspeed/pull/4385) | merged | perf(k3.1): faster routing and down projection in the gfx950 MoE-tail launch | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/mix.py` |
| 2026-12-16 | [#4386](https://github.com/lightseekorg/tokenspeed/pull/4386) | merged | perf(k3.1): run two requests' decode steps in the gfx950 MoE-tail launch | `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py` |
| 2026-12-17 | [#4771](https://github.com/lightseekorg/tokenspeed/pull/4771) | merged | perf(kimi): eliminate RSAG staging copies and fuse Add3 with all-gather | `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py` |
| 2026-12-18 | [#4830](https://github.com/lightseekorg/tokenspeed/pull/4830) | merged | docs(recipes): use DeepSeek V4.1-Flash-1214, drop GLM5/5.2, share one Kimi K2 config | `docs/recipes/kimi-k2-5-k2-6.md` |
| 2026-12-18 | [#4891](https://github.com/lightseekorg/tokenspeed/pull/4891) | merged | test(agentx): update Kimi K3.1 AgentX recipes for FP32 KDA and optimized PD serving | `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2_services.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh` |
| 2026-12-18 | [#4892](https://github.com/lightseekorg/tokenspeed/pull/4892) | merged | docs(agentx): link Kimi K3.1 recipes and concurrency settings on InferenceX | `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md` |
| 2026-12-24 | [#5103](https://github.com/lightseekorg/tokenspeed/pull/5103) | merged | perf(kimi-k3): keep the residual row-owned at wide decode through owner-mix AttnRes junctions | `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py` |
| 2026-12-25 | [#5169](https://github.com/lightseekorg/tokenspeed/pull/5169) | merged | perf(kimi-k3): dispatch the experts' MXFP8 input and FP32 routing weights | `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_expert_placement.py` |

## 逐 PR diff 审计卡

### PR #29 - Add Kimi K2.5 agentic perf CI task

- 链接: https://github.com/lightseekorg/tokenspeed/pull/29
- 状态/时间: merged / 2026-05-08
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 5 个文件，+387/-3，本地 patch 650 行。
- 动机: 把 `nvidia/Kimi-K2.5-NVFP4` 的 agentic workload 变成 perf CI，而不是只靠手工压测。
- 实现要点: 新增 Kimi K2.5 agentic perf YAML，服务端使用 `python3 -m tokenspeed.api_server`，配套 `tokenspeed_mla`、NVFP4、speculative draft 和 EvalScope agentic workload。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--model nvidia/Kimi-K2.5-NVFP4
+--attention-backend tokenspeed_mla
+--quantization nvfp4
```

- 已读文件: `.github/workflows/pr-test.yml`, `test/ci/perf/kimi-k2.5-nvfp4-evalscope-agentic.yaml`, CI pipeline helper
- 验证与风险: SOTA loop 里要把 agentic perf lane 和公共 synthetic workload 分开记录；TokenSpeed 的领先可能来自 workload/state 管理，而不是单个 kernel。

### PR #126 - perf(K2.5): Optimize lm_head

- 链接: https://github.com/lightseekorg/tokenspeed/pull/126
- 状态/时间: merged / 2026-05-13
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 6 个文件，+1173/-3，本地 patch 1,246 行。
- 动机: Kimi K2.5 decode 末端 `lm_head` 大 GEMM 显著影响 TPOT；PR 用专用 CUDA kernel 替换一般 `torch.matmul` 路径。
- 实现要点: `LogitsProcessor` 里按 `model_type == "kimi_k2"` gate fused path；新增 `lm_head_gemm.cu`、binding 和 Python wrapper，并保留 shape 不匹配时 fallback。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+self._use_fused_lm_head = getattr(self.config, "model_type", None) == "kimi_k2"
+logits = _lm_head_matmul(hidden_states, lm_head.weight)
```

- 已读文件: `logits_processor.py`, `lm_head_gemm.cu`, `lm_head_gemm_binding.cu`, `lm_head_gemm.py`, setup files
- 验证与风险: 对 SGLang Kimi/Qwen 类模型，`lm_head` 需要单独进 profiler 表；不能只优化 attention/MoE 后就宣布收敛。

### PR #184 - perf(K2.5): optimize top_k_renorm_prob + top_p_renorm_prob

- 链接: https://github.com/lightseekorg/tokenspeed/pull/184
- 状态/时间: merged / 2026-05-20
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 8 个文件，+3104/-12，本地 patch 3,580 行。
- 动机: sampling backend 连续调用 `top_k_renorm_prob` 与 deterministic `top_p_renorm_prob`，在高并发 decode 尾部形成重复扫描和多 launch。
- 实现要点: 新增 fused TopK+TopP renorm CUDA 路径，按 `top_k` sentinel 切分分支，接入 `flashinfer_full.py` 和 `server_args.py` 的参数限制。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
-probs = top_k_renorm_prob(probs, top_ks)
-probs = top_p_renorm_prob(probs, top_ps, is_deterministic=True)
+probs = fused_topk_topp_renorm(probs, top_ks, top_ps)
```

- 已读文件: `fused_topk_topp/*`, `flashinfer_full.py`, `server_args.py`, sampling tests
- 验证与风险: 对 SGLang profiler 的采样阶段，若 top-k/top-p 占比高，应把 sampling kernel 当成主优化面；同时检查 `top_k < 128` 这类 kernel contract。

### PR #253 - ci(eval): add Kimi-K2.5-NVFP4 ocr_bench task

- 链接: https://github.com/lightseekorg/tokenspeed/pull/253
- 状态/时间: merged / 2026-05-28
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+48/-0，本地 patch 72 行。
- 动机: Kimi K2.5 是强多模态模型，OCR benchmark 需要进入常规 eval lane。
- 实现要点: 新增 `kimi-k2.5-nvfp4-evalscope-ocr-bench.yaml`，复用 Kimi NVFP4 server config，只把 EvalScope dataset 切到 `ocr_bench`。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--model nvidia/Kimi-K2.5-NVFP4
+--datasets ocr_bench
```

- 已读文件: `test/ci/eval/kimi-k2.5-nvfp4-evalscope-ocr-bench.yaml`
- 验证与风险: 多模态 SOTA loop 要保留 OCR lane；text-only benchmark 不能代表 Kimi K2.5 全部优化收益。

### PR #444 - feat(moe): add trtllm mxint4 MoE path for Kimi-K2.x

- 链接: https://github.com/lightseekorg/tokenspeed/pull/444
- 状态/时间: merged / 2026-06-14
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 8 个文件，+469/-6，本地 patch 581 行。
- 动机: Kimi K2.x 需要 INT4 W4A16 group-32 MoE path，现有 NVFP4/MXFP4 path 不能覆盖 MXINT4 checkpoint。
- 实现要点: 新增 `create_mxint4_weight_pair`、quant config 识别和 `flashinfer_trtllm_mxint4` MoE process/apply op。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+from tokenspeed.runtime.layers.moe.weights.mxint4 import create_mxint4_weight_pair
+name="flashinfer_trtllm_mxint4_moe_apply"
```

- 已读文件: `expert.py`, `weights/mxint4.py`, quantization configs, `trtllm_mxint4.py`
- 验证与风险: SGLang 做 Kimi K2.x 量化路径对比时，要把 weight dtype、group size、activation dtype 和 FlashInfer TRT-LLM op 名称全部记录进结果表。

### PR #418 - Add InstantTensor weight loader

- 链接: https://github.com/lightseekorg/tokenspeed/pull/418
- 状态/时间: merged / 2026-06-15
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 25 个文件，+468/-60，本地 patch 1,373 行。
- 动机: Kimi K2.5 大模型启动和权重加载成本高，需要 `--load-format instanttensor` 这样的专用 loader。
- 实现要点: 新增 loader/weight utils 分支，接入 server args、Kimi model 权重路径和 CI eval 文档。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--load-format instanttensor
+        elif self.load_config.load_format == LoadFormat.INSTANTTENSOR:
+            weights_iterator = instanttensor_weights_iterator(hf_weights_files)
```

- 已读文件: `runtime/model_loader/loader.py`, `weight_utils.py`, `runtime/models/kimi_k25.py`, `runtime/utils/server_args.py`, docs and eval configs
- 验证与风险: 公平 benchmark 要记录冷启动/热启动边界；如果比较 steady-state TPOT，InstantTensor 不应混入吞吐结论。

### PR #454 - [AMD] Support Kimi K2.5 MXFP4 serving

- 链接: https://github.com/lightseekorg/tokenspeed/pull/454
- 状态/时间: merged / 2026-06-16
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 33 个文件，+1924/-142，本地 patch 3,856 行。
- 动机: AMD 平台需要 Kimi K2.5 MXFP4 serving，包括 attention、dense、MoE、quantization 和模型加载路径。
- 实现要点: 新增 MXFP4 quantization/layer/dense 支持，调整 MLA backend、Kimi model 和 AMD 相关测试。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--quantization mxfp4
+model_type == "kimi_k25"
```

- 已读文件: MXFP4 layers/quantization, dense kernels, attention backends, `runtime/models/kimi_k25.py`, tests
- 验证与风险: 这是跨硬件路径，不应把 AMD MXFP4 结论直接外推到 NVIDIA NVFP4；SOTA loop 应按 GPU/backend 分 lane。

### PR #477 - perf(kernel): Optimize Kimi Vision FA4 QKV + RoPE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/477
- 状态/时间: merged / 2026-06-19
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 3 个文件，+195/-7，本地 patch 304 行。
- 动机: Kimi vision FA4 path 的 complex RoPE 和 packed QKV 拆分存在额外 layout 搬运。
- 实现要点: 新增 `packed_qkv_complex_rotary` Triton kernel，在 multimodal encoder attention 中走 packed complex-RoPE fast path。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+        if use_packed_qkv_complex_rotary:
+            q, k, v = packed_qkv_complex_rotary(
+def packed_qkv_complex_rotary(
```

- 已读文件: `mm_encoder_attention.py`, `runtime/models/kimi_k25.py`, `qkv_rotary.py`
- 验证与风险: SGLang Kimi/OCR VLM 优化需要关注 FA4 attention 前的 QKV/RoPE layout，而不是只看 FA4 主 kernel。

### PR #482 - ci: use FA4 mm attention for Kimi OCR eval

- 链接: https://github.com/lightseekorg/tokenspeed/pull/482
- 状态/时间: merged / 2026-06-19
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 1 个文件，+1/-0，本地 patch 22 行。
- 动机: OCR eval 应覆盖新的 FA4 multimodal attention path，否则 #477 的 kernel 优化没有固定回归 lane。
- 实现要点: 在 Kimi OCR eval YAML 增加 `--mm-attention-backend fa4`。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--mm-attention-backend fa4
```

- 已读文件: `test/ci/eval/kimi-k2.5-nvfp4-evalscope-ocr-bench.yaml`
- 验证与风险: 多模态 benchmark 需要显式记录 `mm-attention-backend`，否则同一个 Kimi checkpoint 会跑出不同 kernel 形态。

### PR #354 - feat(video) Generalize multimodal runtime support and add Qwen3.5 video

- 链接: https://github.com/lightseekorg/tokenspeed/pull/354
- 状态/时间: merged / 2026-06-23
- 反查来源: 保留自原 history/skill 显式引用
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+982/-266，可读 patch 1880 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/multimodal/encoder_cudagraph.py` modified +425/-195 (620 lines); hunks: -18,54 +18,123; -74,7 +143,7 @@ def num_items(self) -> int:; symbols: BudgetGraphMetadata, EncoderCudaGraphBatch, input_tensors, encoder_output_tokens，涉及 `BudgetGraphMetadata, EncoderCudaGraphBatch, input_tensors`；`python/tokenspeed/runtime/execution/model_executor.py` modified +197/-9 (206 lines); hunks: -72,6 +72,7; -407,27 +408,60 @@ def __init__(; symbols: _draft_idle_global_num_tokens_for_step, __init__, _make_mrope_decode_deltas_cpu, capturable_grammar，涉及 `_draft_idle_global_num_tokens_for_step, __init__, _make_mrope_decode_deltas_cpu`；`python/tokenspeed/runtime/multimodal/embedder.py` modified +141/-12 (153 lines); hunks: -52,6 +52,8; -65,9 +67,14; symbols: EncoderSpec, pad_input_tokens, EncodePlan, __bool__，涉及 `EncoderSpec, pad_input_tokens, EncodePlan`；`python/tokenspeed/runtime/models/qwen3_5.py` modified +70/-13 (83 lines); hunks: -95,7 +95,10; -106,6 +109,8; symbols: __init__, get_image_feature, get_video_feature, pre_encode，涉及 `__init__, get_image_feature, get_video_feature`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/multimodal/encoder_cudagraph.py` modified +425/-195 (620 lines); hunks: -18,54 +18,123; -74,7 +143,7 @@ def num_items(self) -> int:; symbols: BudgetGraphMetadata, EncoderCudaGraphBatch, input_tensors, encoder_output_tokens
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +197/-9 (206 lines); hunks: -72,6 +72,7; -407,27 +408,60 @@ def __init__(; symbols: _draft_idle_global_num_tokens_for_step, __init__, _make_mrope_decode_deltas_cpu, capturable_grammar
  - `python/tokenspeed/runtime/multimodal/embedder.py` modified +141/-12 (153 lines); hunks: -52,6 +52,8; -65,9 +67,14; symbols: EncoderSpec, pad_input_tokens, EncodePlan, __bool__
  - `python/tokenspeed/runtime/models/qwen3_5.py` modified +70/-13 (83 lines); hunks: -95,7 +95,10; -106,6 +109,8; symbols: __init__, get_image_feature, get_video_feature, pre_encode
  - `python/tokenspeed/runtime/multimodal/shm_transport.py` modified +60/-15 (75 lines); hunks: -20,19 +20,28; -77,6 +86,7 @@ def consume(self) -> torch.Tensor:; symbols: ShmTensorHandle, consume, release, sync_shm_features
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/multimodal/encoder_cudagraph.py
@@ -18,54 +18,123 @@
-"""Budget-bucketed CUDA graph capture/replay for vision encoders.
-Vision-encoder analogue of the LM :class:`CudaGraphWrapper`. Capture-safety invariants
-(violating any of these is silent numerical corruption):
-  * each budget graph gets its own private pool -- a shared pool collides the
-    vision-TP custom-AR IPC buffer registrations across budgets;
-  * ``max_seqlen`` is baked at the per-budget worst case (single image filling
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -72,6 +72,7 @@
+LOG_MM_TIMING = envs.TOKENSPEED_LOG_MM_TIMING.get()
@@ -407,27 +408,60 @@ def __init__(
-        # Encoder CUDA graph: install the model-built wrapper by overriding
-        # ``image_encoder``. Vision-encoder analogue of ``forward_step``'s
-        # ``CudaGraphWrapper``.
-        self.encoder_graph_wrapper = None
diff -- python/tokenspeed/runtime/multimodal/embedder.py
@@ -52,6 +52,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/multimodal/encoder_cudagraph.py` modified +425/-195; `python/tokenspeed/runtime/execution/model_executor.py` modified +197/-9; `python/tokenspeed/runtime/multimodal/embedder.py` modified +141/-12; `python/tokenspeed/runtime/models/qwen3_5.py` modified +70/-13; `python/tokenspeed/runtime/multimodal/shm_transport.py` modified +60/-15; `python/tokenspeed/runtime/models/kimi_k25.py` modified +25/-16
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/engine/generation_output_processor.py`, `python/tokenspeed/runtime/engine/input_processor.py`, `python/tokenspeed/runtime/execution/model_executor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #476 - Add AMD Kimi MXFP4 CI job

- 链接: https://github.com/lightseekorg/tokenspeed/pull/476
- 状态/时间: merged / 2026-06-26
- 反查来源: `git log --name-only -- <model-files>` 与 GitHub Pull Request files API。
- 代码 diff 已读范围: 3 个文件，+138/-4，本地 patch 181 行。
- 动机: #454 接入 AMD MXFP4 后，需要持续验证 AIME25 eval 和 MLA metadata 兼容性。
- 实现要点: 新增 `kimi-k2.5-mxfp4-evalscope-aime25-amd.yaml`，并增加 `MLAAttnBackend` metadata unit test。
- 代码 diff 细节: 见上方已读范围和下方摘录，保留本卡审计到的文件级变化。
- 关键代码摘录:

```diff
+--model amd/Kimi-K2.5-MXFP4
+--quantization mxfp4
```

- 已读文件: `mla.py`, `kimi-k2.5-mxfp4-evalscope-aime25-amd.yaml`, `test_mla_verify_metadata.py`
- 验证与风险: 这条 lane 是 AMD 特化；SGLang 竞品比较时要在结果里标出硬件和 quantization，不要把它当成通用 Kimi lane。

### PR #596 - 修复 Kimi DP EAGLE3 mixed-step hang

- 链接: https://github.com/lightseekorg/tokenspeed/pull/596
- 状态/时间: merged / 2026-07-07
- 反查来源: `git log --name-only -- <model-files>`，并结合最终上游提交和 PR 正文。
- 代码 diff 已读范围: 完整 184 行 diff，6 个文件，+27/-30。
- 动机: 同一 scheduler step 中 DP rank 混合 EXTEND 与 DECODE 时，active 与 idle rank 可能为 EAGLE3 首次 catch-up collective 计算出不同 row 数，最终 hang。
- 实现要点: 把首步激活缩减定义为 active EAGLE 与 idle replay 共享的 draft-model capability，为 Kimi/DeepSeek、Llama、Qwen3.5 draft model 标记该能力，并禁止 fused `lm_head_gemm` 对 zero-token 发起 kernel。
- 代码 diff 细节: 用 `draft_first_step_reduce_for_catchup` 替换硬编码 class check，让 collective sizing 跟随模型行为而不是模型列表。
- 关键代码摘录:

```diff
+def draft_model_reduces_first_step_catchup(draft_model) -> bool:
+    return bool(getattr(draft_model, "draft_first_step_reduce_for_catchup", False))
+draft_first_step_reduce = step_idx == 0 and (
+    all_decode_or_idle or draft_reduces_first_step_catchup)
```

- 已读文件: runtime：`execution/drafter/eagle.py`、`execution/model_executor.py`、`models/{deepseek_v3,llama_eagle3,qwen3_5_nextn}.py`、`lm_head_gemm.py`；没有新增独立测试文件。
- 验证与风险: mixed forward mode 下所有 rank 必须得到相同 collective row count；PR 报告修复后 DP8 + EAGLE3 AIME25 以 28/30 完成，zero-row fused lm-head routing 必须保持 no-op。

### PR #795 - 为 Kimi-K2.7 Code 支持 EAGLE3.1

- 链接: https://github.com/lightseekorg/tokenspeed/pull/795
- 状态/时间: merged / 2026-07-25
- 反查来源: `git log --name-only -- <model-files>`，并结合最终上游提交和 PR 正文。
- 代码 diff 已读范围: 完整 49 行 diff，1 个文件，+24/-0。
- 动机: Kimi-K2.7 EAGLE3.1 MLA speculator 定义了逐 FC 输入的归一化与可选 normalized auxiliary output，而共享 DeepSeek-style drafter 尚未实现。
- 实现要点: `fc_norm` 开启时为每个拼接 FC 输入 chunk 建立 RMSNorm，在 projection 前分别归一化，并用 `norm_output` 控制 auxiliary hidden-state 输出。
- 代码 diff 细节: 所有变化都在 `Eagle3MlaModel` 内受 config gate 控制，不改变旧 EAGLE checkpoint。
- 关键代码摘录:

```diff
+if self.fc_norm is not None:
+    chunks = hidden_states.chunk(self.num_fc_input_dim, dim=-1)
+    hidden_states = torch.cat(
+        [norm(chunk) for norm, chunk in zip(self.fc_norm, chunks, strict=True)], dim=-1)
```

- 已读文件: runtime：`python/tokenspeed/runtime/models/deepseek_v3.py`；验证证据：`nvidia/Kimi-K2.7-Code-NVFP4` 的 PR benchmark 与 launch recipe。
- 验证与风险: `fc_norm`/`norm_output` 必须与 checkpoint config 绑定；PR 报告 4xGB200 1-3-4 配置各类别 1.36x-1.91x，但不能外推到不同 acceptance length 或 serving shape。

### PR #806 - fix(ci): extend Kimi engine startup timeout

- 链接: https://github.com/lightseekorg/tokenspeed/pull/806
- 状态/时间: merged / 2026-07-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-mmlu.yaml` 等 7 个文件；关联提交 `ebdee770fd2f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+14/-0，可读 patch 112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -32,6 +33,7 @@ server:；`test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +2/-0 (2 lines); hunks: -13,6 +13,7 @@ env:; -30,6 +31,7 @@ server:；`test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -29,6 +30,7 @@ server:；`test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -29,6 +30,7 @@ server:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -32,6 +33,7 @@ server:
  - `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +2/-0 (2 lines); hunks: -13,6 +13,7 @@ env:; -30,6 +31,7 @@ server:
  - `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -29,6 +30,7 @@ server:
  - `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -29,6 +30,7 @@ server:
  - `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-mmlu.yaml` modified +2/-0 (2 lines); hunks: -12,6 +12,7 @@ env:; -29,6 +30,7 @@ server:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml
@@ -12,6 +12,7 @@ env:
+  # Temporary NFS cold-load headroom; revert after the startup bottleneck is fixed.
@@ -32,6 +33,7 @@ server:
+    --engine-startup-timeout 2400
diff -- test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml
@@ -13,6 +13,7 @@ env:
+  # Temporary NFS cold-load headroom; revert after the startup bottleneck is fixed.
@@ -30,6 +31,7 @@ server:
+    --engine-startup-timeout 2400
diff -- test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml
@@ -12,6 +12,7 @@ env:
+  # Temporary NFS cold-load headroom; revert after the startup bottleneck is fixed.
@@ -29,6 +30,7 @@ server:
+    --engine-startup-timeout 2400
diff -- test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml
@@ -12,6 +12,7 @@ env:
+  # Temporary NFS cold-load headroom; revert after the startup bottleneck is fixed.
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml` modified +2/-0; `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +2/-0; `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml` modified +2/-0; `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml` modified +2/-0; `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-mmlu.yaml` modified +2/-0; `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-ocr-bench.yaml` modified +2/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k2.5-nvfp4-dflash-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gpqa-diamond.yaml`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-gsm8k.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #797 - 支持 Kimi incremental DFlash capture

- 链接: https://github.com/lightseekorg/tokenspeed/pull/797
- 状态/时间: merged / 2026-07-26
- 反查来源: `git log --name-only -- <model-files>`，并结合最终上游提交和 PR 正文。
- 代码 diff 已读范围: 完整 166 行 diff，4 个文件，+61/-7。
- 动机: Kimi 把 DFlash capture 委托给 DeepSeek-style language model 时丢失了 executor 所需的 incremental projection callback 与 slot buffer，导致开启 incremental projection 后无法启动。
- 实现要点: 让 `KimiK25ForConditionalGeneration.set_dflash_layers_to_capture` 透传 callback 与 slot buffer，保存 layer-to-slot map，每层完成时把 hidden state 拷入相应 slot 并立即调用 incremental projection callback。
- 代码 diff 细节: 模型用 `_dflash_incr_active` 控制生命周期；CI 还让 Slurm server startup timeout 与 readiness 对齐，避免长时间 Kimi 启动被另一套超时提前终止。
- 关键代码摘录:

```diff
+self.model._dflash_capture_idx_map = {
+    layer_idx: i for i, layer_idx in enumerate(sorted(self.model.layers_to_capture))
+}
+self.model._dflash_incremental_callback(capture_idx, num_tokens)
```

- 已读文件: runtime：`models/deepseek_v3.py`、`models/kimi_k25.py`；测试/CI：`test/ci_system/{pipeline,test_pipeline}.py`。
- 验证与风险: callback 顺序、slot 容量、CUDA stream 生命周期和 `_dflash_incr_active` reset 必须与 executor 一致；PR 记录了 syntax/pre-commit 检查和 live B200 验证 lane。

### PR #822 - feat(kimi-k3): integrate Kimi K3 support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/822
- 状态/时间: merged / 2026-07-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/kimi_k3_config.py`, `python/tokenspeed/runtime/models/kimi_k25.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `python/tokenspeed/runtime/models/moonvit.py` 等 14 个文件；关联提交 `0f6867606914`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 216 个文件，+33902/-1318，可读 patch 39415 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` added +2109/-0 (2109 lines); hunks: -0,0 +1,2109; symbols: KimiK3Vision, load_weight, KimiLinearMLP, __init__，涉及 `KimiK3Vision, load_weight, KimiLinearMLP`；`python/tokenspeed/runtime/models/moonvit.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ModelSlimConfig, MoonViTConfig, from_config, MLP2，涉及 `ModelSlimConfig, MoonViTConfig, from_config`；`python/tokenspeed/runtime/models/kimi_k25.py` modified +55/-803 (858 lines); hunks: -22,719 +22,43; -743,27 +67,13 @@ def __init__(; symbols: ModelSlimConfig, QuarkConfig, MLP2, __init__，涉及 `ModelSlimConfig, QuarkConfig, MLP2`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: KimiK3DraftAttentionMLA, forward, KimiK3DraftDecoderLayer, __init__，涉及 `KimiK3DraftAttentionMLA, forward, KimiK3DraftDecoderLayer`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` added +2109/-0 (2109 lines); hunks: -0,0 +1,2109; symbols: KimiK3Vision, load_weight, KimiLinearMLP, __init__
  - `python/tokenspeed/runtime/models/moonvit.py` added +978/-0 (978 lines); hunks: -0,0 +1,978; symbols: ModelSlimConfig, MoonViTConfig, from_config, MLP2
  - `python/tokenspeed/runtime/models/kimi_k25.py` modified +55/-803 (858 lines); hunks: -22,719 +22,43; -743,27 +67,13 @@ def __init__(; symbols: ModelSlimConfig, QuarkConfig, MLP2, __init__
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` added +498/-0 (498 lines); hunks: -0,0 +1,498; symbols: KimiK3DraftAttentionMLA, forward, KimiK3DraftDecoderLayer, __init__
  - `python/tokenspeed/runtime/configs/kimi_k3_config.py` added +421/-0 (421 lines); hunks: -0,0 +1,421; symbols: KimiK3VisionConfig, __init__, KimiLinearConfig, is_kda_layer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -0,0 +1,2109 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/moonvit.py
@@ -0,0 +1,978 @@
+# SPDX-License-Identifier: MIT AND Apache-2.0
+# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
+# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
+#
+# Copyright (c) 2026 LightSeek Foundation
+#
diff -- python/tokenspeed/runtime/models/kimi_k25.py
@@ -22,719 +22,43 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` added +2109/-0; `python/tokenspeed/runtime/models/moonvit.py` added +978/-0; `python/tokenspeed/runtime/models/kimi_k25.py` modified +55/-803; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` added +498/-0; `python/tokenspeed/runtime/configs/kimi_k3_config.py` added +421/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` added +824/-0
  - tests: `test/runtime/models/test_kimi_k3_vlm.py` added +258/-0; `test/runtime/layers/test_kimi_moe_topk_gfx950.py` added +195/-0
- 验证与风险: diff 自带测试面 `test/cli/test_serve_smg_unit.py`, `test/runtime/cache/test_mla_kv_buffer.py`, `test/runtime/conftest.py`, `test/runtime/distributed/test_auto_backend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #821 - 新增 Kimi K3 部署 recipe

- 链接: https://github.com/lightseekorg/tokenspeed/pull/821
- 状态/时间: merged / 2026-07-27
- 反查来源: 最终上游提交
  `55a8390007e5ace17919d76e5cfaef0c68c79e25`；已读完 2-commit 增量和
  recipe 完整 diff。
- 代码 diff 已读范围: 1 file，+117/-0。
- 动机: 明确 Kimi K3 的 runtime/packaging 约束，避免把 K2.5 flags 当成可互换配置。
- 实现要点: 要求 FlatKV，记录 vendor-neutral KDA dispatch 与 NVIDIA FLA-derived /
  AMD native state layout、MLA backend 选择，以及 NVIDIA B300、AMD gfx950 分离命令。
- 代码 diff 细节: recipe 新增 FlatKV build/preflight、flattened checkpoint、
  writable module cache、NVIDIA `tokenspeed-situ` + Triton fallback 和 AMD Gluon 路径。
- 关键代码摘录:

```diff
+- K3 is FlatKV-only. Build the `tokenspeed_scheduler` extension with
+  `-DTOKENSPEED_FLAT_KVCACHE=ON`
+tokenspeed serve moonshotai/Kimi-K3 \
+  --kv-cache-dtype fp8 \
+  --tensor-parallel-size 8
```

- 已读文件: `docs/recipes/models.md`；后续 README commit 只链接 K3 公告。
- 验证与风险: NVIDIA 依赖 B300/CUDA 13 `tokenspeed-situ` sidecar，其他平台回退
  Triton；checkpoint 需 flattened、remote-code cache 需可写，默认 FP8 KV scale
  可能影响精度。这不是跨框架性能实测。

### PR #843 - ci(kimi-k3): add 8-GPU TP8/EP8 AIME26 eval and 4k/1k perf tasks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/843
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `b866d96816f4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+248/-12，可读 patch 307 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` added +94/-0 (94 lines); hunks: -0,0 +1,94；`test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` added +94/-0 (94 lines); hunks: -0,0 +1,94
  - `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -0,0 +1,94 @@
+api_version: ci.tokenspeed.io/v1
+name: perf-kimi-k3-mxfp4-tp8ep8-random-4k-1k-mi35x
+type: perf
+triggers:
+  - per-commit
+  - manual
diff -- test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -0,0 +1,62 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-kimi-k3-mxfp4-tp8ep8-aime26-amd
+type: eval
+triggers:
+  - per-commit
+  - manual
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` added +94/-0; `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` added +62/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci_system/test_random_benchmark_perf_csv.py`, `test/random_benchmark/tokenspeed/collect_outputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #847 - fix(kimi3): correct AMD KDA safe gate

- 链接: https://github.com/lightseekorg/tokenspeed/pull/847
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/kimi3_reference.py`；关联提交 `478fdf559f10`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+146/-6，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/kimi3_reference.py` modified +68/-0 (68 lines); hunks: -37,6 +37,74 @@ def situ_and_mul(; symbols: situ_and_mul, kda_gate, kda_recurrent，涉及 `situ_and_mul, kda_gate, kda_recurrent`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/kda.py` modified +11/-6 (17 lines); hunks: -64,11 +64,12 @@ def _kda_prepare_gate_beta_kernel(; -411,10 +412,14 @@ def _kda_recurrent_decode_kernel(; symbols: _kda_prepare_gate_beta_kernel, _kda_recurrent_decode_kernel，涉及 `_kda_prepare_gate_beta_kernel, _kda_recurrent_decode_kernel`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/kimi3_reference.py` modified +68/-0 (68 lines); hunks: -37,6 +37,74 @@ def situ_and_mul(; symbols: situ_and_mul, kda_gate, kda_recurrent
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/kda.py` modified +11/-6 (17 lines); hunks: -64,11 +64,12 @@ def _kda_prepare_gate_beta_kernel(; -411,10 +412,14 @@ def _kda_recurrent_decode_kernel(; symbols: _kda_prepare_gate_beta_kernel, _kda_recurrent_decode_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/kimi3_reference.py
@@ -37,6 +37,74 @@ def situ_and_mul(
+def kda_gate(
+    raw_g: torch.Tensor,
+    a_log: torch.Tensor,
+    dt_bias: torch.Tensor,
+    *,
+    lower_bound: float | None = -5.0,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/kda.py
@@ -64,11 +64,12 @@ def _kda_prepare_gate_beta_kernel(
-    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
-    g = -tl.exp(a) * softplus
-        g = tl.maximum(g, LOWER_BOUND)
+        g = LOWER_BOUND * tl.sigmoid(tl.exp(a) * x)
+    else:
+        softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/kimi3_reference.py` modified +68/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/kda.py` modified +11/-6
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/kimi3_reference.py`, `tokenspeed-kernel/test/ops/test_kda_recurrent.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #852 - refactor(kimi-k3): replace tokenspeed-situ sidecar with flashinfer native SiTU MoE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/852
- 状态/时间: merged / 2026-07-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `a8a6843ab287`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1264/-193，可读 patch 1854 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-43 (73 lines); hunks: -31,7 +31,7; -82,6 +82,10; symbols: _apply_attn_res, _situ_sidecar_unavailable_reason, _situ_betas, KimiLinearMoE，涉及 `_apply_attn_res, _situ_sidecar_unavailable_reason, _situ_betas`；`test/runtime/test_kimi_k3_config.py` modified +1/-1 (2 lines); hunks: -338,7 +338,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-43 (73 lines); hunks: -31,7 +31,7; -82,6 +82,10; symbols: _apply_attn_res, _situ_sidecar_unavailable_reason, _situ_betas, KimiLinearMoE
  - `test/runtime/test_kimi_k3_config.py` modified +1/-1 (2 lines); hunks: -338,7 +338,7 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -31,7 +31,7 @@
-* ``KimiLinearMoE`` — sigmoid/noaux_tc router + Latent MoE + sidecar-backed
+* ``KimiLinearMoE`` — sigmoid/noaux_tc router + Latent MoE + flashinfer's
@@ -82,6 +82,10 @@
+from tokenspeed_kernel.ops.moe.flashinfer.trtllm_mxfp4 import (
+    situ_moe_unavailable_reason,
+)
diff -- test/runtime/test_kimi_k3_config.py
@@ -338,7 +338,7 @@ def __init__(self, **kwargs):
-                    use_sidecar=False,
+                    use_trtllm=False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-43
  - tests: `test/runtime/test_kimi_k3_config.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci_system/flashinfer_jit_cache_installer.py`, `test/ci_system/install_deps.sh`, `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #876 - chore(kimi-k3): serve on GB200 -- LCM packing, layer derivation, kda la…

- 链接: https://github.com/lightseekorg/tokenspeed/pull/876
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_config.py`；关联提交 `ffa91254ec54`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+195/-23，可读 patch 344 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_config.py` modified +80/-0 (80 lines); hunks: -478,3 +478,83 @@ def load_weights(self, weights):; symbols: load_weights, KimiK3LcmPlanTests, _plan, test_linear_packing_scales_with_attn_tp，涉及 `load_weights, KimiK3LcmPlanTests, _plan`；`python/tokenspeed/runtime/multimodal/shm_transport.py` modified +68/-2 (70 lines); hunks: -59,6 +59,9 @@ class ShmTensorHandle(msgspec.Struct, eq=False, dict=True):; -82,10 +85,38 @@ def attach(self) -> None:; symbols: ShmTensorHandle, publish, attach, try_attach，涉及 `ShmTensorHandle, publish, attach`；`python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +38/-17 (55 lines); hunks: -64,49 +64,64 @@ def _one_based_layers(value: object, name: str, num_layers:...; -215,8 +230,14 @@ def plan_kimi_k3_lcm_cache(; symbols: _one_based_layers, kimi_k3_layer_group_ids, plan_kimi_k3_lcm_cache，涉及 `_one_based_layers, kimi_k3_layer_group_ids, plan_kimi_k3_lcm_cache`；`python/tokenspeed/runtime/distributed/process_group_manager.py` modified +6/-1 (7 lines); hunks: -46,6 +46,7 @@ def _make_all_groups(group: Group) -> list[Group]:; -55,18 +56,22 @@ def init_distributed(; symbols: _make_all_groups, ProcessGroupManager, __init__, init_distributed，涉及 `_make_all_groups, ProcessGroupManager, __init__`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_config.py` modified +80/-0 (80 lines); hunks: -478,3 +478,83 @@ def load_weights(self, weights):; symbols: load_weights, KimiK3LcmPlanTests, _plan, test_linear_packing_scales_with_attn_tp
  - `python/tokenspeed/runtime/multimodal/shm_transport.py` modified +68/-2 (70 lines); hunks: -59,6 +59,9 @@ class ShmTensorHandle(msgspec.Struct, eq=False, dict=True):; -82,10 +85,38 @@ def attach(self) -> None:; symbols: ShmTensorHandle, publish, attach, try_attach
  - `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +38/-17 (55 lines); hunks: -64,49 +64,64 @@ def _one_based_layers(value: object, name: str, num_layers:...; -215,8 +230,14 @@ def plan_kimi_k3_lcm_cache(; symbols: _one_based_layers, kimi_k3_layer_group_ids, plan_kimi_k3_lcm_cache
  - `python/tokenspeed/runtime/distributed/process_group_manager.py` modified +6/-1 (7 lines); hunks: -46,6 +46,7 @@ def _make_all_groups(group: Group) -> list[Group]:; -55,18 +56,22 @@ def init_distributed(; symbols: _make_all_groups, ProcessGroupManager, __init__, init_distributed
  - `python/tokenspeed/runtime/utils/server_args.py` modified +1/-3 (4 lines); hunks: -606,9 +606,7 @@ def resolve_parallelism(self):; symbols: resolve_parallelism
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_config.py
@@ -478,3 +478,83 @@ def load_weights(self, weights):
+class KimiK3LcmPlanTests(unittest.TestCase):
+    """LCM planning across attention-TP widths and reduced-layer variants."""
+    @staticmethod
+    def _plan(cfg, tp):
+        from tokenspeed.runtime.configs.kimi_k3_cache_spec import (
+            plan_kimi_k3_lcm_cache,
diff -- python/tokenspeed/runtime/multimodal/shm_transport.py
@@ -59,6 +59,9 @@ class ShmTensorHandle(msgspec.Struct, eq=False, dict=True):
+    # Payload received over the CPU group when the producer's POSIX segment
+    # lives on another host; also non-wire.
+    _remote = None
@@ -82,10 +85,38 @@ def attach(self) -> None:
+    def try_attach(self) -> bool:
+        """Attach if the segment exists on this host; False when the
diff -- python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py
@@ -64,49 +64,64 @@ def _one_based_layers(value: object, name: str, num_layers: int) -> tuple[int, .
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_config.py` modified +80/-0
  - runtime: `python/tokenspeed/runtime/multimodal/shm_transport.py` modified +68/-2; `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +38/-17; `python/tokenspeed/runtime/distributed/process_group_manager.py` modified +6/-1; `python/tokenspeed/runtime/utils/server_args.py` modified +1/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/__init__.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #906 - Kimi K3 support dummy weight

- 链接: https://github.com/lightseekorg/tokenspeed/pull/906
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `418ec9d26dc3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 12 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0 (5 lines); hunks: -2046,6 +2046,11 @@ def forward(; symbols: forward, post_load_weights, load_weights，涉及 `forward, post_load_weights, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0 (5 lines); hunks: -2046,6 +2046,11 @@ def forward(; symbols: forward, post_load_weights, load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2046,6 +2046,11 @@ def forward(
+    def post_load_weights(self) -> None:
+        """Prepare text-model derived weights for loaders that skip checkpoints."""
+        if self.language_model is not None:
+            self.language_model.post_load_weights()
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #909 - fix(k3): derive Kimi-K3 KDA page packing from the MLA plane size

- 链接: https://github.com/lightseekorg/tokenspeed/pull/909
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_cache_spec.py`；关联提交 `5b3e90e54776`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+45/-8，可读 patch 87 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_cache_spec.py` modified +24/-0 (24 lines); hunks: -58,6 +58,30 @@ def test_lcm_reference_geometry_is_exact() -> None:; symbols: test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_parent_demand_uses_per_group_packing，涉及 `test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_parent_demand_uses_per_group_packing`；`python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +21/-8 (29 lines); hunks: -41,6 +41,7; -179,27 +180,39 @@ def plan_kimi_k3_lcm_cache(; symbols: _require_non_negative_int, plan_kimi_k3_lcm_cache，涉及 `_require_non_negative_int, plan_kimi_k3_lcm_cache`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +24/-0 (24 lines); hunks: -58,6 +58,30 @@ def test_lcm_reference_geometry_is_exact() -> None:; symbols: test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_parent_demand_uses_per_group_packing
  - `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +21/-8 (29 lines); hunks: -41,6 +41,7; -179,27 +180,39 @@ def plan_kimi_k3_lcm_cache(; symbols: _require_non_negative_int, plan_kimi_k3_lcm_cache
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_cache_spec.py
@@ -58,6 +58,30 @@ def test_lcm_reference_geometry_is_exact() -> None:
+def test_lcm_geometry_packs_two_kda_pages_at_tp16() -> None:
+    """KDA state halves at TP16; two pages pack per MLA-sized plane."""
+    plan = plan_kimi_k3_lcm_cache(
+        KimiLinearConfig(),
+        flat_kvcache_enabled=True,
+        tp_size=16,
diff -- python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py
@@ -41,6 +41,7 @@
+_KIMI_K3_MLA_PACKING = 12
@@ -179,27 +180,39 @@ def plan_kimi_k3_lcm_cache(
+    # The MLA latent history is TP-invariant while the KDA state shards by
+    # TP, so pack as many KDA pages per MLA-sized plane as fit to keep the
+    # planner's padding fraction bounded at any TP.
+    mla_plane_bytes = _KIMI_K3_MLA_PACKING * next(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_cache_spec.py` modified +24/-0
  - runtime: `python/tokenspeed/runtime/configs/kimi_k3_cache_spec.py` modified +21/-8
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_cache_spec.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #921 - perf(kimi-k3): warm up the 4k benchmark shape

- 链接: https://github.com/lightseekorg/tokenspeed/pull/921
- 状态/时间: merged / 2026-08-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `7b1cd098d939`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1 (2 lines); hunks: -71,7 +71,7 @@ perf:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1 (2 lines); hunks: -71,7 +71,7 @@ perf:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -71,7 +71,7 @@ perf:
-    --warmup-num 0
+    --warmup-num 1
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #935 - fix(ci): stabilize Kimi K3 perf metrics

- 链接: https://github.com/lightseekorg/tokenspeed/pull/935
- 状态/时间: merged / 2026-08-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `5ccbf29882cb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+55/-12，可读 patch 95 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-1 (4 lines); hunks: -46,7 +46,9 @@ server:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-1 (4 lines); hunks: -46,7 +46,9 @@ server:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -46,7 +46,9 @@ server:
-    - python3 -m uv venv --seed --clear /tmp/evalscope-perf && python3 -m uv pip install --python /tmp/evalscope-perf/bin/python 'evalscope[perf]'
+    # Keep the load generator aligned with the version used to establish the
+    # perf_reference below; EvalScope 1.10 changed its metric semantics.
+    - python3 -m uv venv --seed --clear /tmp/evalscope-perf && python3 -m uv pip install --python /tmp/evalscope-perf/bin/python 'evalscope[perf]==1.9.1'
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-1
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci_system/test_random_benchmark_perf_csv.py`, `test/random_benchmark/tokenspeed/collect_outputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #926 - perf(kimi-k3): router cublas dispatch, grouped MoE-join reduce

- 链接: https://github.com/lightseekorg/tokenspeed/pull/926
- 状态/时间: merged / 2026-08-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `99de35c34a43`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+248/-28，可读 patch 433 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-9 (14 lines); hunks: -115,7 +115,7; -1184,14 +1184,10 @@ def forward(; symbols: forward，涉及 `forward`；`tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +50/-0 (50 lines); hunks: -58,6 +58,56 @@ def test_kimi3_router_projection_falls_back_for_noncanonical_...; symbols: test_kimi3_router_projection_falls_back_for_noncanonical_shape, test_kimi3_router_projection_auto_splits_on_token_count, solution_for, test_kimi3_router_projection_cublas_requires_out_dtype_support，涉及 `test_kimi3_router_projection_falls_back_for_noncanonical_shape, test_kimi3_router_projection_auto_splits_on_token_count, solution_for`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-3 (49 lines); hunks: -12,6 +12,7; -715,6 +716,25 @@ def kimi3_qkvfab_projection(; symbols: kimi3_qkvfab_projection, _mm_out_dtype_supported, kimi3_router_projection，涉及 `kimi3_qkvfab_projection, _mm_out_dtype_supported, kimi3_router_projection`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-9 (14 lines); hunks: -115,7 +115,7; -1184,14 +1184,10 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +50/-0 (50 lines); hunks: -58,6 +58,56 @@ def test_kimi3_router_projection_falls_back_for_noncanonical_...; symbols: test_kimi3_router_projection_falls_back_for_noncanonical_shape, test_kimi3_router_projection_auto_splits_on_token_count, solution_for, test_kimi3_router_projection_cublas_requires_out_dtype_support
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-3 (49 lines); hunks: -12,6 +12,7; -715,6 +716,25 @@ def kimi3_qkvfab_projection(; symbols: kimi3_qkvfab_projection, _mm_out_dtype_supported, kimi3_router_projection
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -115,7 +115,7 @@
-    kimi3_reduce_fused_moe,
+    kimi3_join_reduce_moe,
@@ -1184,14 +1184,10 @@ def forward(
-            # Post-join: one [T, latent+hidden] all-reduce covers both
-            # partials, element-wise identical to the two separate reduces.
-            if lane is not None and routed_out.data_ptr() == lane.data_ptr():
diff -- tokenspeed-kernel/test/test_kimi_prefill_ops.py
@@ -58,6 +58,56 @@ def test_kimi3_router_projection_falls_back_for_noncanonical_shape() -> None:
+def test_kimi3_router_projection_auto_splits_on_token_count() -> None:
+    """auto keeps the CUDA kernel at small M and switches to cublas above it.
+    The CUDA kernel's per-thread token loop runs on CUDA cores, so its time
+    grows linearly with M while the tensor-core GEMM stays flat; the dispatch
+    threshold is where they cross. Solution selection is observed by mocking
+    the two terminal paths -- no GPU needed.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -12,6 +12,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-3
  - tests: `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +50/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #958 - fix(k3): fix eagle3 for kimi k3

- 链接: https://github.com/lightseekorg/tokenspeed/pull/958
- 状态/时间: merged / 2026-08-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/models/test_kimi_k3_eagle3_e2e.py`, `test/runtime/test_kimi_k3_eagle3.py`；关联提交 `2b504c85740b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+647/-28，可读 patch 828 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/models/test_kimi_k3_eagle3_e2e.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: TestKimiK3Eagle3E2E, _wait_for_ready, test_k3_eagle3_accepts_nonzero_drafts，涉及 `TestKimiK3Eagle3E2E, _wait_for_ready, test_k3_eagle3_accepts_nonzero_drafts`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-2 (41 lines); hunks: -1644,6 +1644,8 @@ def get_layer(idx: int, prefix: str):; -1674,10 +1676,17 @@ def forward(; symbols: get_layer, get_input_embeddings, forward, KimiLinearForCausalLM，涉及 `get_layer, get_input_embeddings, forward`；`test/runtime/test_kimi_k3_eagle3.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: _post_layer_attnres_reference, test_capture_tensor_matches_post_layer_attnres_reference, FakeLayer, __init__，涉及 `_post_layer_attnres_reference, test_capture_tensor_matches_post_layer_attnres_reference, FakeLayer`。
- 代码 diff 细节:
  - `test/runtime/models/test_kimi_k3_eagle3_e2e.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: TestKimiK3Eagle3E2E, _wait_for_ready, test_k3_eagle3_accepts_nonzero_drafts
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-2 (41 lines); hunks: -1644,6 +1644,8 @@ def get_layer(idx: int, prefix: str):; -1674,10 +1676,17 @@ def forward(; symbols: get_layer, get_input_embeddings, forward, KimiLinearForCausalLM
  - `test/runtime/test_kimi_k3_eagle3.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: _post_layer_attnres_reference, test_capture_tensor_matches_post_layer_attnres_reference, FakeLayer, __init__
- 关键代码摘录:

```diff
diff -- test/runtime/models/test_kimi_k3_eagle3_e2e.py
@@ -0,0 +1,183 @@
+"""Opt-in TP16 Kimi-K3 + EAGLE3 acceptance smoke.
+This is intentionally opt-in because it needs the real K3 target and a
+compatible serving-format Eagle3 draft.  It validates the production K3 chat
+path and fails if speculative decoding never accepts a draft token.
+Run on a 16-GPU PP1 node:
+    KIMI_K3_EAGLE3_E2E=1 \
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1644,6 +1644,8 @@ def get_layer(idx: int, prefix: str):
+        # One-based completed-layer ids; see set_eagle3_layers_to_capture.
+        self.eagle3_layers_to_capture: tuple[int, ...] = ()
@@ -1674,10 +1676,17 @@ def forward(
-        for layer in self.layers:
+        aux_hidden_states = [] if self.eagle3_layers_to_capture else None
+        for layer_idx, layer in enumerate(self.layers):
diff -- test/runtime/test_kimi_k3_eagle3.py
@@ -0,0 +1,123 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/models/test_kimi_k3_eagle3_e2e.py` added +183/-0; `test/runtime/test_kimi_k3_eagle3.py` added +123/-0
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-2
- 验证与风险: diff 自带测试面 `test/runtime/models/test_eagle3_mla_draft_config.py`, `test/runtime/models/test_kimi_k3_eagle3_e2e.py`, `test/runtime/test_draft_page_table_units.py`, `test/runtime/test_kimi_k3_eagle3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #919 - perf(kimi3): fuse semantic MLA decode stages

- 链接: https://github.com/lightseekorg/tokenspeed/pull/919
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `3e31dca8034b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+2328/-177，可读 patch 3092 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-10 (49 lines); hunks: -69,6 +69,7; -379,8 +380,15 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, forward，涉及 `_project_q_latent_gated, forward`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +10/-2 (12 lines); hunks: -83,15 +83,23 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_config.py` modified +78/-11 (89 lines); hunks: -148,6 +148,49 @@ def test_mamba2_cache_params_respects_tp(self):; -364,7 +407,7 @@ def __init__(self, **kwargs):; symbols: test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_mla_mixed_batch_slices_decode_gate_to_live_rows, test_shared_projection_preserves_direct_write_output，涉及 `test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_mla_mixed_batch_slices_decode_gate_to_live_rows`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-10 (49 lines); hunks: -69,6 +69,7; -379,8 +380,15 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, forward
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +10/-2 (12 lines); hunks: -83,15 +83,23 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_config.py` modified +78/-11 (89 lines); hunks: -148,6 +148,49 @@ def test_mamba2_cache_params_respects_tp(self):; -364,7 +407,7 @@ def __init__(self, **kwargs):; symbols: test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_mla_mixed_batch_slices_decode_gate_to_live_rows, test_shared_projection_preserves_direct_write_output
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -69,6 +69,7 @@
+from tokenspeed_kernel.ops.attention import mla_normalize_project_query
@@ -379,8 +380,15 @@ def _project_q_latent_gated(
-    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
-        """Project MLA Q, latent KV, and the local output gate in one GEMM."""
+    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
+        """Project MLA Q, latent KV, and the local output gate in one GEMM.
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -83,15 +83,23 @@ def forward(
-            q, latent_cache, gate = self._project_q_latent_gated(
+            q, latent_cache, gate, absorbed_query = self._project_q_latent_gated(
-        attn_output = self._attn(positions, q, latent_cache, ctx, out_cache_loc)
+            absorbed_query = None
+        attn_output = self._attn(
+            positions,
diff -- test/runtime/test_kimi_k3_config.py
@@ -148,6 +148,49 @@ def test_mamba2_cache_params_respects_tp(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-10; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +10/-2
  - tests: `test/runtime/test_kimi_k3_config.py` modified +78/-11
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel-amd/test/ops/gemm/test_fp16.py`, `tokenspeed-kernel/test/ops/test_attention_mla.py`, `tokenspeed-kernel/test/ops/test_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #924 - feat(dspark): complete Kimi K3 draft execution

- 链接: https://github.com/lightseekorg/tokenspeed/pull/924
- 状态/时间: merged / 2026-08-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_cudagraph.py`, `test/runtime/test_kimi_k3_dspark_capture.py` 等 7 个文件；关联提交 `2f06d82f0584`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+3983/-112，可读 patch 4836 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` added +514/-0 (514 lines); hunks: -0,0 +1,514; symbols: K3DSparkAttention, _attn, project_latent_kv, apply_latent_rope，涉及 `K3DSparkAttention, _attn, project_latent_kv`；`python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: KimiK3DSparkConfig, __init__, instead, name，涉及 `KimiK3DSparkConfig, __init__, instead`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +94/-5 (99 lines); hunks: -1647,9 +1647,34 @@ def get_layer(idx: int, prefix: str):; -1675,17 +1700,33 @@ def forward(; symbols: get_layer, get_input_embeddings, _dspark_capture_stream, forward，涉及 `get_layer, get_input_embeddings, _dspark_capture_stream`；`test/runtime/test_kimi_k3_dspark_model.py` added +345/-0 (345 lines); hunks: -0,0 +1,345; symbols: _per_layer_keys, make_config, test_published_checkpoint_config_validates, test_manifest_has_the_published_tensor_count，涉及 `_per_layer_keys, make_config, test_published_checkpoint_config_validates`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` added +514/-0 (514 lines); hunks: -0,0 +1,514; symbols: K3DSparkAttention, _attn, project_latent_kv, apply_latent_rope
  - `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: KimiK3DSparkConfig, __init__, instead, name
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +94/-5 (99 lines); hunks: -1647,9 +1647,34 @@ def get_layer(idx: int, prefix: str):; -1675,17 +1700,33 @@ def forward(; symbols: get_layer, get_input_embeddings, _dspark_capture_stream, forward
  - `test/runtime/test_kimi_k3_dspark_model.py` added +345/-0 (345 lines); hunks: -0,0 +1,345; symbols: _per_layer_keys, make_config, test_published_checkpoint_config_validates, test_manifest_has_the_published_tensor_count
  - `test/runtime/test_kimi_k3_dspark_capture.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _make_model, _CausalLM, __init__, _bind_setter
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -0,0 +1,514 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py
@@ -0,0 +1,289 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1647,9 +1647,34 @@ def get_layer(idx: int, prefix: str):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` added +514/-0; `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` added +289/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +94/-5
  - tests: `test/runtime/test_kimi_k3_dspark_model.py` added +345/-0; `test/runtime/test_kimi_k3_dspark_capture.py` added +131/-0; `test/runtime/test_kimi_k3_cudagraph.py` modified +2/-0; `test/runtime/test_kimi_k3_eagle3.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-dspark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3-dspark-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/runtime/kda_paged_prefill_nan_demo.py`, `test/runtime/test_draft_page_table_units.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #878 - perf: Optimize Kimi K3 MoE input projections and low-token decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/878
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `145d62ddbde2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+2826/-191，可读 patch 3810 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +149/-9 (158 lines); hunks: -83,6 +83,11; -254,18 +259,14 @@ def __init__(; symbols: __init__, forward, pack_input_projection_weights，涉及 `__init__, forward, pack_input_projection_weights`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/kimi3.py` removed +0/-34 (34 lines); hunks: -1,34 +0,0; symbols: kimi3_native_moe_available，涉及 `kimi3_native_moe_available`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +27/-5 (32 lines); hunks: -411,9 +411,10 @@ def kimi3_latent_projection_add3(; -441,7 +442,7 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3，涉及 `kimi3_latent_projection_add3`；`test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -328,16 +328,24 @@ def test_ep_kimi_moe_combines_shared_and_routed_reductions...; symbols: test_ep_kimi_moe_combines_shared_and_routed_reductions, FakeLinear, __init__, FakeExperts，涉及 `test_ep_kimi_moe_combines_shared_and_routed_reductions, FakeLinear, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +149/-9 (158 lines); hunks: -83,6 +83,11; -254,18 +259,14 @@ def __init__(; symbols: __init__, forward, pack_input_projection_weights
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/kimi3.py` removed +0/-34 (34 lines); hunks: -1,34 +0,0; symbols: kimi3_native_moe_available
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +27/-5 (32 lines); hunks: -411,9 +411,10 @@ def kimi3_latent_projection_add3(; -441,7 +442,7 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3
  - `test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -328,16 +328,24 @@ def test_ep_kimi_moe_combines_shared_and_routed_reductions...; symbols: test_ep_kimi_moe_combines_shared_and_routed_reductions, FakeLinear, __init__, FakeExperts
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -83,6 +83,11 @@
+from tokenspeed_kernel.ops.moe import (
+    latent_moe_decode_pipeline_available,
+    latent_moe_expert_shared,
+    latent_moe_input_projections,
+)
@@ -254,18 +259,14 @@ def __init__(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/kimi3.py
@@ -1,34 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
-# of this software and associated documentation files (the "Software"), to deal
-# in the Software without restriction, including without limitation the rights
-# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -411,9 +411,10 @@ def kimi3_latent_projection_add3(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +149/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/kimi3.py` removed +0/-34; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +27/-5
  - tests: `test/runtime/test_kimi_k3_config.py` modified +8/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel-amd/test/ops/moe/test_latent_input.py`, `tokenspeed-kernel/test/ops/moe/test_gluon_mxfp4_situ_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #995 - feat(K3): Support K3 On H200

- 链接: https://github.com/lightseekorg/tokenspeed/pull/995
- 状态/时间: merged / 2026-08-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_cudagraph.py`；关联提交 `88be7a3a70e6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+5975/-181，可读 patch 6586 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-11 (28 lines); hunks: -965,12 +965,14 @@ def __init__(; -989,6 +991,10 @@ def __init__(; symbols: __init__, _routed_experts，涉及 `__init__, _routed_experts`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +13/-2 (15 lines); hunks: -188,8 +188,16 @@ def build_kimi_k3_cache_fields(; -268,11 +276,14 @@ def solve_kimi_k3_cache_layout(; symbols: build_kimi_k3_cache_fields, solve_kimi_k3_cache_layout，涉及 `build_kimi_k3_cache_fields, solve_kimi_k3_cache_layout`；`python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +9/-0 (9 lines); hunks: -51,6 +51,7; -199,6 +200,14 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_cudagraph.py` modified +0/-1 (1 lines); hunks: -138,7 +138,6 @@ def _bare_amd_mla_backend(; symbols: _bare_amd_mla_backend，涉及 `_bare_amd_mla_backend`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-11 (28 lines); hunks: -965,12 +965,14 @@ def __init__(; -989,6 +991,10 @@ def __init__(; symbols: __init__, _routed_experts
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +13/-2 (15 lines); hunks: -188,8 +188,16 @@ def build_kimi_k3_cache_fields(; -268,11 +276,14 @@ def solve_kimi_k3_cache_layout(; symbols: build_kimi_k3_cache_fields, solve_kimi_k3_cache_layout
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +9/-0 (9 lines); hunks: -51,6 +51,7; -199,6 +200,14 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_cudagraph.py` modified +0/-1 (1 lines); hunks: -138,7 +138,6 @@ def _bare_amd_mla_backend(; symbols: _bare_amd_mla_backend
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -965,12 +965,14 @@ def __init__(
-        if not self.execution_plan.use_native:
+        self.use_marlin_situ_moe = self.execution_plan.use_marlin
+        if not self.execution_plan.use_native and not self.use_marlin_situ_moe:
-                    "Kimi-K3 MXFP4 SiTU MoE requires the native backend or the "
-                    "FlashInfer TRT-LLM backend; no portable SiTU Triton fallback "
-                    f"exists (selected MoE backend: {moe_backend.value!r})."
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -188,8 +188,16 @@ def build_kimi_k3_cache_fields(
-    if mla_cache_dtype != torch.float8_e4m3fn:
-        raise ValueError("Kimi-K3 cache requires mla_cache_dtype=torch.float8_e4m3fn")
+    # fp8_e4m3 is the memory-lean default (matches the Blackwell tokenspeed_mla
+    # kernels). bf16 is the Hopper path: FlashMLA has no SM90 dense-fp8 MLA
+    # kernel, so on SM90 the MLA layers run bf16 (flashinfer ragged prefill +
+    # bf16 FlashMLA decode), mirroring how vLLM/sglang serve K3 on Hopper.
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -51,6 +51,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-11; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +13/-2; `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +9/-0
  - tests: `test/runtime/test_kimi_k3_cudagraph.py` modified +0/-1
- 验证与风险: diff 自带测试面 `test/runtime/test_cudagraph_per_group.py`, `test/runtime/test_kimi_k3_cudagraph.py`, `test/runtime/test_mla_block_decode.py`, `test/runtime/test_trtllm_mla_block_decode.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1012 - fix(k3): restore DSpark cache view on unified arena

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1012
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_cache_pool.py`, `test/runtime/test_kimi_k3_cache_spec.py`；关联提交 `bc6ff9e45967`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+227/-34，可读 patch 394 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_cache_pool.py` modified +148/-0 (148 lines); hunks: -115,3 +115,151 @@ def test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing...; symbols: test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing, test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena，涉及 `test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing, test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena`；`test/runtime/test_kimi_k3_cache_spec.py` modified +23/-15 (38 lines); hunks: -115,8 +115,8 @@ def test_lcm_parent_demand_uses_per_group_packing() -> None:; -126,10 +126,10 @@ def test_k3_merged_solve_with_draft_shares_page_ids():; symbols: test_lcm_parent_demand_uses_per_group_packing, test_k3_merged_solve_with_draft_shares_page_ids, test_k3_binding_utilization_baseline_and_draft_widening，涉及 `test_lcm_parent_demand_uses_per_group_packing, test_k3_merged_solve_with_draft_shares_page_ids, test_k3_binding_utilization_baseline_and_draft_widening`；`python/tokenspeed/runtime/layers/attention/kv_cache/mla.py` modified +20/-8 (28 lines); hunks: -67,6 +67,8 @@ def __init__(; -78,6 +80,8 @@ def __init__(; symbols: __init__, _field_layer_id, _create_buffers，涉及 `__init__, _field_layer_id, _create_buffers`；`python/tokenspeed/runtime/layers/attention/registry.py` modified +14/-5 (19 lines); hunks: -81,11 +81,20 @@ def _resolve_heterogeneous_draft_family(; symbols: _resolve_heterogeneous_draft_family，涉及 `_resolve_heterogeneous_draft_family`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_cache_pool.py` modified +148/-0 (148 lines); hunks: -115,3 +115,151 @@ def test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing...; symbols: test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing, test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +23/-15 (38 lines); hunks: -115,8 +115,8 @@ def test_lcm_parent_demand_uses_per_group_packing() -> None:; -126,10 +126,10 @@ def test_k3_merged_solve_with_draft_shares_page_ids():; symbols: test_lcm_parent_demand_uses_per_group_packing, test_k3_merged_solve_with_draft_shares_page_ids, test_k3_binding_utilization_baseline_and_draft_widening
  - `python/tokenspeed/runtime/layers/attention/kv_cache/mla.py` modified +20/-8 (28 lines); hunks: -67,6 +67,8 @@ def __init__(; -78,6 +80,8 @@ def __init__(; symbols: __init__, _field_layer_id, _create_buffers
  - `python/tokenspeed/runtime/layers/attention/registry.py` modified +14/-5 (19 lines); hunks: -81,11 +81,20 @@ def _resolve_heterogeneous_draft_family(; symbols: _resolve_heterogeneous_draft_family
  - `python/tokenspeed/runtime/layers/attention/kv_cache/factory.py` modified +7/-2 (9 lines); hunks: -26,9 +26,12 @@ def create_cache_pool(; -203,6 +206,8 @@ def create_cache_pool(; symbols: create_cache_pool
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_cache_pool.py
@@ -115,3 +115,151 @@ def test_kimi_k3_pool_binds_mla_and_kda_to_one_lcm_backing() -> None:
+def test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena() -> None:
+    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
+    from tokenspeed.runtime.layers.attention.kv_cache.factory import create_cache_pool
+    from tokenspeed.runtime.layers.attention.kv_cache.mla import MLATokenToKVPool
+    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
+        mla_cache_fields,
diff -- test/runtime/test_kimi_k3_cache_spec.py
@@ -115,8 +115,8 @@ def test_lcm_parent_demand_uses_per_group_packing() -> None:
-    """One big model: a draft MLA layer joins the K3 solve as continuation
-    layer 93 in the full_attention group — same packing, same page-id
+    """One big model: five BF16 draft MLA layers join the K3 solve as
+    continuation layers 93-97 in the full_attention group — same packing/page-id
@@ -126,10 +126,10 @@ def test_k3_merged_solve_with_draft_shares_page_ids():
-        layer_group_ids=("full_attention",),
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/mla.py
@@ -67,6 +67,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_cache_pool.py` modified +148/-0; `test/runtime/test_kimi_k3_cache_spec.py` modified +23/-15
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/mla.py` modified +20/-8; `python/tokenspeed/runtime/layers/attention/registry.py` modified +14/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/factory.py` modified +7/-2; `python/tokenspeed/runtime/layers/attention/configs/mla.py` modified +3/-2
- 验证与风险: diff 自带测试面 `test/runtime/test_cache_setup.py`, `test/runtime/test_kimi_k3_cache_pool.py`, `test/runtime/test_kimi_k3_cache_spec.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1056 - fix(k3): advance attnres launch and join

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1056
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/models/test_kimi_k3_attnres_hoist.py`；关联提交 `4c02a1aaa450`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+115/-16，可读 patch 200 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +43/-16 (59 lines); hunks: -869,6 +869,13 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; -877,8 +884,8 @@ def _attnres_scratch(; symbols: forward, _attnres_mlp_slot, _attnres_scratch, __init__，涉及 `forward, _attnres_mlp_slot, _attnres_scratch`；`test/runtime/models/test_kimi_k3_attnres_hoist.py` added +55/-0 (55 lines); hunks: -0,0 +1,55; symbols: _mlp_blocks, TestAttnResMlpHoist, test_adjacent_layers_use_different_mlp_slots, test_mlp_slots_never_take_the_attn_side_slot，涉及 `_mlp_blocks, TestAttnResMlpHoist, test_adjacent_layers_use_different_mlp_slots`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +43/-16 (59 lines); hunks: -869,6 +869,13 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Ten...; -877,8 +884,8 @@ def _attnres_scratch(; symbols: forward, _attnres_mlp_slot, _attnres_scratch, __init__
  - `test/runtime/models/test_kimi_k3_attnres_hoist.py` added +55/-0 (55 lines); hunks: -0,0 +1,55; symbols: _mlp_blocks, TestAttnResMlpHoist, test_adjacent_layers_use_different_mlp_slots, test_mlp_slots_never_take_the_attn_side_slot
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -869,6 +869,13 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+def _attnres_mlp_slot(layer_id: int) -> int:
+    """Slot (0 or 2) for this layer's mlp-side partial; alternates so a layer
+    never reads the buffer its own aux branch is writing for the next one."""
+    return 2 * (layer_id % 2)
@@ -877,8 +884,8 @@ def _attnres_scratch(
-    slot 0 = the layer's mlp-side mix; slot 1 = the next layer's attn-side mix
diff -- test/runtime/models/test_kimi_k3_attnres_hoist.py
@@ -0,0 +1,55 @@
+"""Slot invariants for the hoisted AttnRes mlp-side partial.
+Layer L's mlp-side partial is computed on layer L-1's aux sweep, so it lands a
+layer before the all-reduce that reads it. That is safe only while a layer's
+own slot differs from the one its aux branch writes for the next layer, and
+only where the previous layer sweeps the same block range.
+Usage:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +43/-16
  - tests: `test/runtime/models/test_kimi_k3_attnres_hoist.py` added +55/-0
- 验证与风险: diff 自带测试面 `test/runtime/models/test_kimi_k3_attnres_hoist.py`, `tokenspeed-kernel/test/ops/activation/test_attnres_split.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #959 - perf(kimi3): fuse AttnRes projection and collectives

- 链接: https://github.com/lightseekorg/tokenspeed/pull/959
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `b30fccee161c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1766/-39，可读 patch 2203 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +195/-23 (218 lines); hunks: -78,6 +78,8; -369,6 +371,7 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, can_fuse_attnres_partials, forward，涉及 `_project_q_latent_gated, can_fuse_attnres_partials, forward`；`test/runtime/test_kimi_k3_attn_res.py` modified +20/-4 (24 lines); hunks: -17,6 +17,7; -155,26 +156,41 @@ def _manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor,...; symbols: _manual_rmsnorm, AttnResOutNormTests, test_torch_fallback_out_norm_matches_separate, test_output_eps_is_ignored_without_output_norm，涉及 `_manual_rmsnorm, AttnResOutNormTests, test_torch_fallback_out_norm_matches_separate`；`test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -497,6 +497,14 @@ def forward(self, value):; symbols: forward, test_ungated_mla_does_not_select_attnres_projection_fusion, test_config_registry_maps_model_type，涉及 `forward, test_ungated_mla_does_not_select_attnres_projection_fusion, test_config_registry_maps_model_type`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +195/-23 (218 lines); hunks: -78,6 +78,8; -369,6 +371,7 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, can_fuse_attnres_partials, forward
  - `test/runtime/test_kimi_k3_attn_res.py` modified +20/-4 (24 lines); hunks: -17,6 +17,7; -155,26 +156,41 @@ def _manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor,...; symbols: _manual_rmsnorm, AttnResOutNormTests, test_torch_fallback_out_norm_matches_separate, test_output_eps_is_ignored_without_output_norm
  - `test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -497,6 +497,14 @@ def forward(self, value):; symbols: forward, test_ungated_mla_does_not_select_attnres_projection_fusion, test_config_registry_maps_model_type
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -78,6 +78,8 @@
+    linear_attnres_partials,
+    linear_attnres_partials_available,
@@ -369,6 +371,7 @@ def _project_q_latent_gated(
+        attnres_partial_args: tuple | None = None,
@@ -382,6 +385,29 @@ def _project_q_latent_gated(
+            if attnres_partial_args is not None:
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -17,6 +17,7 @@
+from tokenspeed_kernel.ops.attn_res import attn_res_fwd  # noqa: E402
@@ -155,26 +156,41 @@ def _manual_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float):
-    def test_torch_fallback_out_norm_matches_separate(self):
+    def test_output_eps_is_ignored_without_output_norm(self):
+        prefix_sum, block_residual, proj, norm = _make_inputs(11, seed=4)
+        kwargs = {
diff -- test/runtime/test_kimi_k3_config.py
@@ -497,6 +497,14 @@ def forward(self, value):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +195/-23
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +20/-4; `test/runtime/test_kimi_k3_config.py` modified +8/-0
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_comm_ops.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/test/ops/test_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1038 - perf(kimi3): fuse MoE norm projection and collectives

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1038
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `9ed75f5aff38`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1723/-622，可读 patch 3313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +10/-26 (36 lines); hunks: -57,7 +57,6; -85,7 +84,6; symbols: __init__, pack_input_projection_weights, _latent_input_projections, _forward_fused_decode_pipeline，涉及 `__init__, pack_input_projection_weights, _latent_input_projections`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +44/-0 (44 lines); hunks: -401,6 +401,8 @@ def kimi3_latent_projection_add3(; -410,6 +412,10 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3，涉及 `kimi3_latent_projection_add3`；`test/runtime/test_kimi_k3_config.py` modified +4/-3 (7 lines); hunks: -411,9 +411,10 @@ def __init__(self, **kwargs):; symbols: __init__, test_mla_gate_projection_uses_api_selected_layout，涉及 `__init__, test_mla_gate_projection_uses_api_selected_layout`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +10/-26 (36 lines); hunks: -57,7 +57,6; -85,7 +84,6; symbols: __init__, pack_input_projection_weights, _latent_input_projections, _forward_fused_decode_pipeline
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +44/-0 (44 lines); hunks: -401,6 +401,8 @@ def kimi3_latent_projection_add3(; -410,6 +412,10 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3
  - `test/runtime/test_kimi_k3_config.py` modified +4/-3 (7 lines); hunks: -411,9 +411,10 @@ def __init__(self, **kwargs):; symbols: __init__, test_mla_gate_projection_uses_api_selected_layout
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -57,7 +57,6 @@
-from functools import partial
@@ -85,7 +84,6 @@
-    latent_moe_expert_shared,
@@ -98,7 +96,6 @@
-    all_reduce_two,
@@ -121,6 +118,7 @@
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -401,6 +401,8 @@ def kimi3_latent_projection_add3(
+    norm_weight: torch.Tensor | None = None,
+    eps: float | None = None,
@@ -410,6 +412,10 @@ def kimi3_latent_projection_add3(
+        norm_weight: Optional contiguous BF16 RMSNorm weight shaped ``[K]``.
+            When provided, RMSNorm is applied to ``hidden_states`` before the
+            projection.
diff -- test/runtime/test_kimi_k3_config.py
@@ -411,9 +411,10 @@ def __init__(self, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +10/-26; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +44/-0
  - tests: `test/runtime/test_kimi_k3_config.py` modified +4/-3
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_auto_backend.py`, `test/runtime/distributed/test_comm_ops.py`, `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1060 - feat(kimi-k3): support cross-DP EP token gather

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1060
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_dspark_model.py`；关联提交 `ae3dd2ebbe59`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+170/-24，可读 patch 307 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +91/-23 (114 lines); hunks: -100,6 +100,7; -1078,15 +1079,20 @@ def __init__(; symbols: __init__, _forward_fused_decode_pipeline, _gather_dp_tokens, forward，涉及 `__init__, _forward_fused_decode_pipeline, _gather_dp_tokens`；`python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +8/-0 (8 lines); hunks: -408,6 +408,14 @@ def forward(; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0 (1 lines); hunks: -214,6 +214,7 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_config.py` modified +50/-1 (51 lines); hunks: -355,6 +355,14 @@ def __init__(self, **kwargs):; -365,7 +373,7 @@ def __init__(self, **kwargs):; symbols: __init__, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset, gather，涉及 `__init__, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset, gather`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +91/-23 (114 lines); hunks: -100,6 +100,7; -1078,15 +1079,20 @@ def __init__(; symbols: __init__, _forward_fused_decode_pipeline, _gather_dp_tokens, forward
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +8/-0 (8 lines); hunks: -408,6 +408,14 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0 (1 lines); hunks: -214,6 +214,7 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_config.py` modified +50/-1 (51 lines); hunks: -355,6 +355,14 @@ def __init__(self, **kwargs):; -365,7 +373,7 @@ def __init__(self, **kwargs):; symbols: __init__, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset, gather
  - `test/runtime/test_kimi_k3_dspark_model.py` modified +19/-0 (19 lines); hunks: -22,6 +22,7; -270,6 +271,24 @@ def test_no_inactive_features_reported_without_a_confidence...; symbols: test_no_inactive_features_reported_without_a_confidence_head, test_idle_forward_with_no_rows_skips_dense_draft_layers, test_final_norm_reduces_the_last_row_parallel_mlp_output
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -100,6 +100,7 @@
+    token_all_gather,
@@ -1078,15 +1079,20 @@ def __init__(
-        if not self.execution_plan.use_native:
-            # Both the TRT-LLM and Marlin SiTU paths currently require a
-            # replicated-token all-reduce topology (attn TP == MoE TP*EP);
-            # Attn-DP/MoE-EP RSAG is not wired for either.
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -408,6 +408,14 @@ def forward(
+        # A DP-idle rank has no draft rows. K3 DSPARK's draft is dense and all
+        # of its collectives are scoped to the local attention TP group, whose
+        # peers are idle together, so there is no cross-DP collective to join.
+        # In particular, FlashInfer's SiLU kernel cannot launch with M=0.
+        if hidden_states.shape[0] == 0:
+            return LogitsProcessorOutput(
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -214,6 +214,7 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +91/-23; `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +8/-0; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0
  - tests: `test/runtime/test_kimi_k3_config.py` modified +50/-1; `test/runtime/test_kimi_k3_dspark_model.py` modified +19/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_dspark_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1084 - perf(kimi-k3): keep small AMD decode batches on one stream

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1084
- 状态/时间: merged / 2026-08-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `4d7886bcf9d7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-1，可读 patch 31 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +9/-1 (10 lines); hunks: -92,6 +92,7; -958,6 +959,9 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, _attnres_mlp_slot，涉及 `forward, _attnres_mlp_slot`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +9/-1 (10 lines); hunks: -92,6 +92,7; -958,6 +959,9 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:; symbols: forward, _attnres_mlp_slot
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -92,6 +92,7 @@
+from tokenspeed_kernel.platform import current_platform
@@ -958,6 +959,9 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+# Paired MI350 measurements show that stream scheduling costs more than the
+# available attention/AttnRes overlap through M=16. Preserve NVIDIA's policy.
+ATTNRES_STREAM_FORK_THRESHOLD = 16 if current_platform().is_amd else 0
@@ -1827,7 +1831,11 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +9/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #957 - perf(k3): latent moe multicast tail

- 链接: https://github.com/lightseekorg/tokenspeed/pull/957
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `3c8fb5cb349f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+5684/-63，可读 patch 5968 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +471/-52 (523 lines); hunks: -71,8 +71,14; -104,7 +110,10; symbols: _situ_betas, _shard_k3_up_projection, __init__，涉及 `_situ_betas, _shard_k3_up_projection, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +471/-52 (523 lines); hunks: -71,8 +71,14; -104,7 +110,10; symbols: _situ_betas, _shard_k3_up_projection, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -71,8 +71,14 @@
+from tokenspeed_kernel.ops.communication.fabric import fabric_allocation_supported
+from tokenspeed_kernel.ops.communication.multimem import (
+    multimem_all_reduce_staged,
+    multimem_available,
+    multimem_prealloc,
+    multimem_stage,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +471/-52
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_k3_moe_tail_tier.py`, `tokenspeed-kernel/test/ops/communication/test_multimem_distributed.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1086 - perf(kimi3): fuse KDA decode core

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1086
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `3c16d939afdf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+891/-40，可读 patch 1148 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-9 (25 lines); hunks: -918,6 +918,7 @@ def forward(; -943,19 +944,25 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-9 (25 lines); hunks: -918,6 +918,7 @@ def forward(; -943,19 +944,25 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -918,6 +918,7 @@ def forward(
+        fuse_decode_output_norm = ctx.forward_mode.is_decode() and num_tokens == ctx.bs
@@ -943,19 +944,25 @@ def forward(
+            output_gate=out_gate if fuse_decode_output_norm else None,
+            norm_weight=self.o_norm.weight if fuse_decode_output_norm else None,
+            norm_eps=self.o_norm.variance_epsilon if fuse_decode_output_norm else None,
-        # Per-head gated RMSNorm + sigmoid output gate in one kernel.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-9
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_kda_recurrent.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1089 - perf(kimi3): fuse batched AttnRes graph on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1089
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`；关联提交 `41b1e6c6f543`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1187/-113，可读 patch 1605 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +154/-3 (157 lines); hunks: -69,7 +69,7; -539,6 +539,9 @@ def _apply_attn_res(; symbols: _apply_attn_res, _mix_into_attention, _fused_attnres_graph_available, _forward_fused_attnres_graph，涉及 `_apply_attn_res, _mix_into_attention, _fused_attnres_graph_available`；`test/runtime/test_kimi_k3_attn_res.py` modified +330/-1 (331 lines); hunks: -1,3 +1,23; -9,6 +29,8; symbols: test_model_wiring_slices_valid_blocks, test_model_wiring_keeps_full_storage_only_for_snapshot_writes, test_zero_valid_blocks_is_identity, test_delta_update_and_block_write_match_reference，涉及 `test_model_wiring_slices_valid_blocks, test_model_wiring_keeps_full_storage_only_for_snapshot_writes, test_zero_valid_blocks_is_identity`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +154/-3 (157 lines); hunks: -69,7 +69,7; -539,6 +539,9 @@ def _apply_attn_res(; symbols: _apply_attn_res, _mix_into_attention, _fused_attnres_graph_available, _forward_fused_attnres_graph
  - `test/runtime/test_kimi_k3_attn_res.py` modified +330/-1 (331 lines); hunks: -1,3 +1,23; -9,6 +29,8; symbols: test_model_wiring_slices_valid_blocks, test_model_wiring_keeps_full_storage_only_for_snapshot_writes, test_zero_valid_blocks_is_identity, test_delta_update_and_block_write_match_reference
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -69,7 +69,7 @@
-from tokenspeed_kernel.ops.attn_res import attn_res_fwd
+from tokenspeed_kernel.ops.attn_res import attn_res_fwd, attn_res_fwd_available
@@ -539,6 +539,9 @@ def _apply_attn_res(
+    *,
+    delta: torch.Tensor | None = None,
+    block_write_idx: int = -1,
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -1,3 +1,23 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +154/-3
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +330/-1
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_attn_res.py`, `tokenspeed-kernel/test/ops/test_kimi3_prefill_gluon_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1102 - perf(k3): fold the latent-tail projection into the reduction epilogue and pool its symmetric buffers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1102
- 状态/时间: merged / 2026-08-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/layers/test_kimi_k3_addmm_fold.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `e7c76346f385`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+344/-108，可读 patch 694 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +29/-25 (54 lines); hunks: -1062,8 +1062,9 @@ def __init__(; -1286,13 +1287,17 @@ def __init__(; symbols: __init__, _initialize_tail_capabilities, _tail_multimem_ar_sharded，涉及 `__init__, _initialize_tail_capabilities, _tail_multimem_ar_sharded`；`test/runtime/layers/test_kimi_k3_addmm_fold.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: test_narrowed_staging_addmm_matches_unfolded_expression，涉及 `test_narrowed_staging_addmm_matches_unfolded_expression`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +14/-13 (27 lines); hunks: -120,6 +120,7 @@ def __init__(; -146,17 +147,15 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_config.py` modified +2/-1 (3 lines); hunks: -412,8 +412,9 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +29/-25 (54 lines); hunks: -1062,8 +1062,9 @@ def __init__(; -1286,13 +1287,17 @@ def __init__(; symbols: __init__, _initialize_tail_capabilities, _tail_multimem_ar_sharded
  - `test/runtime/layers/test_kimi_k3_addmm_fold.py` added +48/-0 (48 lines); hunks: -0,0 +1,48; symbols: test_narrowed_staging_addmm_matches_unfolded_expression
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +14/-13 (27 lines); hunks: -120,6 +120,7 @@ def __init__(; -146,17 +147,15 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_config.py` modified +2/-1 (3 lines); hunks: -412,8 +412,9 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1062,8 +1062,9 @@ def __init__(
+        layer_index: int,
+        model_scope: str,
-        layer_index: int = -1,
@@ -1286,13 +1287,17 @@ def __init__(
-        self._initialize_tail_capabilities(config, mapping, prefix)
+        self._initialize_tail_capabilities(
diff -- test/runtime/layers/test_kimi_k3_addmm_fold.py
@@ -0,0 +1,48 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -120,6 +120,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +29/-25; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +14/-13
  - tests: `test/runtime/layers/test_kimi_k3_addmm_fold.py` added +48/-0; `test/runtime/test_kimi_k3_config.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_kimi_k3_addmm_fold.py`, `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/test/ops/moe/test_latent_tail_contract.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1109 - ci(kimi-k3): refresh MI35x perf baseline

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1109
- 状态/时间: merged / 2026-08-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `231654727fff`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-2，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-2 (5 lines); hunks: -90,6 +90,7 @@ report:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-2 (5 lines); hunks: -90,6 +90,7 @@ report:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -90,6 +90,7 @@ report:
-# Rounded down from an 8x MI350X concurrency-1 measurement: 43.05 / 5.26.
+# Rounded down from the median of the three most recent passing runs on the 8x
+# MI35x runner (67.48/8.09, 65.66/7.88, 65.15/7.79): 65.66 / 7.88.
-  1: [42, 5.2]
+  1: [65, 7.8]
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +3/-2
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1062 - perf(kimi3): fold the MoE finalize into the multicast latent tail (+ extract the K3 comm layer)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1062
- 状态/时间: merged / 2026-08-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `b99ca12fca76`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+1796/-711，可读 patch 3165 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` added +988/-0 (988 lines); hunks: -0,0 +1,988; symbols: K3MoETailTier, select_k3_moe_tail_tier, K3AttnCommState, get，涉及 `K3MoETailTier, select_k3_moe_tail_tier, K3AttnCommState`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +48/-553 (601 lines); hunks: -61,7 +61,6; -70,14 +69,6; symbols: __init__, _initialize_tail_capabilities, pack_input_projection_weights, _routed_experts，涉及 `__init__, _initialize_tail_capabilities, pack_input_projection_weights`；`test/runtime/test_kimi_k3_config.py` modified +2/-5 (7 lines); hunks: -329,6 +329,7 @@ class FakeLinear(torch.nn.Module):; -386,11 +387,7 @@ def __init__(self, **kwargs):; symbols: FakeLinear, __init__, FakeExperts，涉及 `FakeLinear, __init__, FakeExperts`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` added +988/-0 (988 lines); hunks: -0,0 +1,988; symbols: K3MoETailTier, select_k3_moe_tail_tier, K3AttnCommState, get
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +48/-553 (601 lines); hunks: -61,7 +61,6; -70,14 +69,6; symbols: __init__, _initialize_tail_capabilities, pack_input_projection_weights, _routed_experts
  - `test/runtime/test_kimi_k3_config.py` modified +2/-5 (7 lines); hunks: -329,6 +329,7 @@ class FakeLinear(torch.nn.Module):; -386,11 +387,7 @@ def __init__(self, **kwargs):; symbols: FakeLinear, __init__, FakeExperts
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -0,0 +1,988 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -61,7 +61,6 @@
-    add3,
@@ -70,14 +69,6 @@
-from tokenspeed_kernel.ops.communication import allreduce_fusion_lane
-from tokenspeed_kernel.ops.communication.fabric import fabric_allocation_supported
-from tokenspeed_kernel.ops.communication.multimem import (
-    multimem_all_reduce_staged,
diff -- test/runtime/test_kimi_k3_config.py
@@ -329,6 +329,7 @@ class FakeLinear(torch.nn.Module):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` added +988/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +48/-553
  - tests: `test/runtime/test_kimi_k3_config.py` modified +2/-5
- 验证与风险: diff 自带测试面 `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_k3_moe_tail_tier.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1121 - ci(kimi-k3): exercise DSpark in the AIME26 gate

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1121
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`；关联提交 `4869afc5927c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+61/-38，可读 patch 158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +2/-1 (3 lines); hunks: -1,9 +1,10；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` modified +21/-34 (55 lines); hunks: -1947,23 +1947,31 @@ def all_reduce_can_run(state: TritonCommState, tensor: t...; -2015,18 +2023,7 @@ def acquire_symm_outputs(; symbols: all_reduce_can_run, _get_or_create_iris_state, all_reduce, acquire_symm_outputs，涉及 `all_reduce_can_run, _get_or_create_iris_state, all_reduce`。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +2/-1 (3 lines); hunks: -1,9 +1,10
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` modified +21/-34 (55 lines); hunks: -1947,23 +1947,31 @@ def all_reduce_can_run(state: TritonCommState, tensor: t...; -2015,18 +2023,7 @@ def acquire_symm_outputs(; symbols: all_reduce_can_run, _get_or_create_iris_state, all_reduce, acquire_symm_outputs
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -1,9 +1,10 @@
+# Keep the pure target as a manual control; the matching DSpark configuration
+# is the per-commit Kimi-K3 AIME26 gate.
-  - per-commit
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py
@@ -1947,23 +1947,31 @@ def all_reduce_can_run(state: TritonCommState, tensor: torch.Tensor, op=None) ->
+def _get_or_create_iris_state(state: TritonCommState, dtype: torch.dtype):
+    """Return the Iris state sized for this communication backing buffer."""
+    import tokenspeed_kernel.ops.communication.iris as _iris_mod
+    key = (id(state.group), state.max_bytes, dtype)
+    iris_state = _iris_mod.IRIS_AR_STATES.get(key)
+    if iris_state is None:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +2/-1
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` modified +21/-34
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-dspark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `tokenspeed-kernel/test/ops/test_iris_communication.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1131 - ci: run Kimi K3 on two GB300 Slurm nodes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1131
- 状态/时间: merged / 2026-08-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；关联提交 `9f62e8c8d7c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+650/-48，可读 patch 1027 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +54/-0 (54 lines); hunks: -0,0 +1,54。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +54/-0 (54 lines); hunks: -0,0 +1,54
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -0,0 +1,54 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-kimi-k3-mxfp4-tp8-two-node-aime26-gb300-slurm
+type: eval
+workflow_stage: model-test
+triggers:
+  - per-commit
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +54/-0
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci_system/ci_path_filter.py`, `test/ci_system/pipeline.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1128 - Support nvidia/Kimi-K3-NVFP4: ModelOpt FP8_PB_WO attention + NVFP4 SiTU MoE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1128
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `1e4a7946ca84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+2495/-93，可读 patch 2989 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +506/-31 (537 lines); hunks: -124,6 +124,10; -358,13 +362,69 @@ def __init__(; symbols: __init__, _split_fused_qkv_a, _project_q_latent_gated，涉及 `__init__, _split_fused_qkv_a, _project_q_latent_gated`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +34/-20 (54 lines); hunks: -483,6 +483,25 @@ class TailPlan:; -503,6 +522,7 @@ def __init__(; symbols: TailPlan, _tail_finalize_top_k, K3MoeTailComm, __init__，涉及 `TailPlan, _tail_finalize_top_k, K3MoeTailComm`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +57/-4 (61 lines); hunks: -18,6 +18,10; -710,30 +714,79 @@ def kimi3_qkvfab_projection(; symbols: kimi3_qkvfab_projection，涉及 `kimi3_qkvfab_projection`；`test/runtime/test_kimi_k3_comm_arming.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar，涉及 `test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +506/-31 (537 lines); hunks: -124,6 +124,10; -358,13 +362,69 @@ def __init__(; symbols: __init__, _split_fused_qkv_a, _project_q_latent_gated
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +34/-20 (54 lines); hunks: -483,6 +483,25 @@ class TailPlan:; -503,6 +522,7 @@ def __init__(; symbols: TailPlan, _tail_finalize_top_k, K3MoeTailComm, __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +57/-4 (61 lines); hunks: -18,6 +18,10; -710,30 +714,79 @@ def kimi3_qkvfab_projection(; symbols: kimi3_qkvfab_projection
  - `test/runtime/test_kimi_k3_comm_arming.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar
  - `test/runtime/test_kimi_k3_config.py` modified +3/-0 (3 lines); hunks: -341,6 +341,9 @@ def __init__(self, *args, **kwargs):; symbols: __init__, FakeSharedExperts
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -124,6 +124,10 @@
+from tokenspeed.runtime.layers.quantization.modelopt_mixed import (
+    preprocess_fp8_pb_wo_weights,
+)
+from tokenspeed.runtime.layers.quantization.utils import block_dequant
@@ -358,13 +362,69 @@ def __init__(
+            fused_prefix = add_prefix("fused_qkv_a_proj_with_mqa", prefix)
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -483,6 +483,25 @@ class TailPlan:
+def _tail_finalize_top_k(
+    top_k: int,
+    execution_plan,
+    experts_supports_deferred_finalize: bool,
+) -> int | None:
+    """Deferred-finalize arming decision for the latent tail (rank-uniform).
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -18,6 +18,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +506/-31; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +34/-20; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +57/-4
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` added +51/-0; `test/runtime/test_kimi_k3_config.py` modified +3/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_fp8_pb_wo_loading.py`, `test/runtime/test_kda_fp8_w8a8.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1129 - perf(kimi3): avoid packed KDA QKV copies

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1129
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `94f4d07cf68a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+118/-33，可读 patch 241 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-5 (9 lines); hunks: -982,9 +982,6 @@ def forward(; -1159,8 +1156,6 @@ def _project_qkvfab(; symbols: forward, _project_qkvfab，涉及 `forward, _project_qkvfab`；`test/runtime/test_kimi_k3_config.py` modified +71/-1 (72 lines); hunks: -317,7 +317,77 @@ def test_kda_stacks_qkvfab_projection_weights(self):; symbols: test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, BackendCalled, capture_backend，涉及 `test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, BackendCalled`；`test/runtime/test_kimi_k3_attn_res.py` modified +11/-2 (13 lines); hunks: -668,7 +668,12 @@ def ref(w, rows, rk=rank):; -681,9 +686,13 @@ def test_decode_single_row_slice_is_zero_copy(self):; symbols: ref, test_decode_single_row_slice_is_zero_copy，涉及 `ref, test_decode_single_row_slice_is_zero_copy`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-5 (9 lines); hunks: -982,9 +982,6 @@ def forward(; -1159,8 +1156,6 @@ def _project_qkvfab(; symbols: forward, _project_qkvfab
  - `test/runtime/test_kimi_k3_config.py` modified +71/-1 (72 lines); hunks: -317,7 +317,77 @@ def test_kda_stacks_qkvfab_projection_weights(self):; symbols: test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, BackendCalled, capture_backend
  - `test/runtime/test_kimi_k3_attn_res.py` modified +11/-2 (13 lines); hunks: -668,7 +668,12 @@ def ref(w, rows, rk=rank):; -681,9 +686,13 @@ def test_decode_single_row_slice_is_zero_copy(self):; symbols: ref, test_decode_single_row_slice_is_zero_copy
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -982,9 +982,6 @@ def forward(
-        # No-op at decode (single row); prefill pays a small copy for the conv.
-        if not mixed_qkv.is_contiguous():
-            mixed_qkv = mixed_qkv.contiguous()
@@ -1159,8 +1156,6 @@ def _project_qkvfab(
-        if not mixed_qkv.is_contiguous():
-            mixed_qkv = mixed_qkv.contiguous()
diff -- test/runtime/test_kimi_k3_config.py
@@ -317,7 +317,77 @@ def test_kda_stacks_qkvfab_projection_weights(self):
-        self.assertTrue(mixed_qkv.is_contiguous())
+        self.assertFalse(mixed_qkv.is_contiguous())
+        self.assertEqual(
+            mixed_qkv.untyped_storage().data_ptr(),
+            gate.untyped_storage().data_ptr(),
+        )
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -668,7 +668,12 @@ def ref(w, rows, rk=rank):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-5
  - tests: `test/runtime/test_kimi_k3_config.py` modified +71/-1; `test/runtime/test_kimi_k3_attn_res.py` modified +11/-2
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/test/ops/test_kda_recurrent.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1147 - perf(cache): sparsify and budget Kimi-K3 state cache

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1147
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_spec.py`；关联提交 `978ed2cfdc87`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+417/-86，可读 patch 850 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +19/-4 (23 lines); hunks: -291,6 +291,23 @@ def check_layout(self, layout: CacheLayout) -> None:; -328,9 +345,6 @@ def parents_needed(self, layout: CacheLayout, token_capacity...; symbols: check_layout, workspace_bytes, parents_needed，涉及 `check_layout, workspace_bytes, parents_needed`；`test/runtime/test_kimi_k3_cache_spec.py` modified +62/-6 (68 lines); hunks: -79,17 +79,73 @@ def test_lcm_geometry_packs_two_kda_pages_at_tp16() -> None:; symbols: test_lcm_geometry_packs_two_kda_pages_at_tp16, test_speculative_verify_workspace_is_reserved_outside_the_arena, test_non_speculative_kimi_reserves_no_verify_workspace, test_lcm_parent_demand_uses_per_group_packing，涉及 `test_lcm_geometry_packs_two_kda_pages_at_tp16, test_speculative_verify_workspace_is_reserved_outside_the_arena, test_non_speculative_kimi_reserves_no_verify_workspace`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +19/-4 (23 lines); hunks: -291,6 +291,23 @@ def check_layout(self, layout: CacheLayout) -> None:; -328,9 +345,6 @@ def parents_needed(self, layout: CacheLayout, token_capacity...; symbols: check_layout, workspace_bytes, parents_needed
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-6 (68 lines); hunks: -79,17 +79,73 @@ def test_lcm_geometry_packs_two_kda_pages_at_tp16() -> None:; symbols: test_lcm_geometry_packs_two_kda_pages_at_tp16, test_speculative_verify_workspace_is_reserved_outside_the_arena, test_non_speculative_kimi_reserves_no_verify_workspace, test_lcm_parent_demand_uses_per_group_packing
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -291,6 +291,23 @@ def check_layout(self, layout: CacheLayout) -> None:
+    # ---- extras ----
+    @override
+    def workspace_bytes(self) -> int:
+        """Dense KDA state rows staged by speculative target verification."""
+        if getattr(self.server_args, "speculative_algorithm", None) is None:
+            return 0
diff -- test/runtime/test_kimi_k3_cache_spec.py
@@ -79,17 +79,73 @@ def test_lcm_geometry_packs_two_kda_pages_at_tp16() -> None:
+def test_speculative_verify_workspace_is_reserved_outside_the_arena() -> None:
+    recipe, _, layout = kimi_tp8_layout(
+        draft_layers=5,
+        max_bs=4,
+        speculative_algorithm="DSPARK",
+        speculative_num_draft_tokens=8,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +19/-4
  - tests: `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-6
- 验证与风险: diff 自带测试面 `test/runtime/conftest.py`, `test/runtime/test_gdn_state_paging.py`, `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_unified_kv_slab_pool.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1155 - ci: load GB300 Kimi weights from local RAID

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1155
- 状态/时间: merged / 2026-08-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；关联提交 `0c56b0f3ac0b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+28/-5，可读 patch 99 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ install:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ install:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -17,7 +17,7 @@ install:
-    ts serve moonshotai/Kimi-K3
+    ts serve /models/moonshotai--Kimi-K3/9f62e4e9fffbd0a83ddd60e1c209d828994b3569
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci_system/slurm_submit.py`, `test/ci_system/test_slurm_submit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1157 - perf(k3): route decode GEMV per shape

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1157
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `3d596a856df5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1528/-17，可读 patch 1631 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1 (4 lines); hunks: -2411,7 +2411,9 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +40/-14 (54 lines); hunks: -420,11 +420,12 @@ def kimi3_latent_projection_add3(; -452,7 +453,13 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3, kimi3_qkvfab_projection，涉及 `kimi3_latent_projection_add3, kimi3_qkvfab_projection`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1 (4 lines); hunks: -2411,7 +2411,9 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +40/-14 (54 lines); hunks: -420,11 +420,12 @@ def kimi3_latent_projection_add3(; -452,7 +453,13 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3, kimi3_qkvfab_projection
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2411,7 +2411,9 @@ def __init__(
-        alt_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
+        alt_stream = (
+            torch.cuda.Stream(priority=-1) if torch.cuda.is_available() else None
+        )
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -420,11 +420,12 @@ def kimi3_latent_projection_add3(
-        solution: ``"auto"`` selects the fused row-CTA GEMV for one-token
-            execution, the fused MFMA epilogue for the tuned M=16 tile, and
-            otherwise composes the registered projection and add kernels.
-            ``"rowcta_gemv"``, ``"gluon_mfma_add3"``, and ``"composed"``
-            force an implementation.
+        solution: ``"auto"`` selects the dual-residual skinny epilogue where
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +40/-14
- 验证与风险: diff 自带测试面 `test/gemm_tuning/tune_route.py`, `tokenspeed-kernel/test/ops/gemm/test_routed_gemv.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1159 - ci: add GB300 two-node AIME26 gates for K3-NVFP4 and K3-NVFP4+DSpark

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1159
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；关联提交 `652151d1f69f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+202/-8，可读 patch 267 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +71/-0 (71 lines); hunks: -0,0 +1,71；`test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +71/-0 (71 lines); hunks: -0,0 +1,71
  - `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +62/-0 (62 lines); hunks: -0,0 +1,62
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -0,0 +1,71 @@
+api_version: ci.tokenspeed.io/v1
+# NVFP4 target + DSpark speculative decoding, on the same two-node shape as
+# the speculator-free NVFP4 gate. Speculative flags follow the proven AMD
+# DSpark gate (kimi-k3-dspark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml):
+# --disable-prefill-graph because prefill graphs add ~40 capture buckets on
+# top of the decode ones the speculator rides on, and the draft weights plus
diff -- test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -0,0 +1,62 @@
+api_version: ci.tokenspeed.io/v1
+# NVFP4 sibling of the mxfp4 two-node gate: identical serve shape, but the
+# ModelOpt MIXED_PRECISION checkpoint (NVFP4 SiTU experts + FP8_PB_WO
+# attention kept FP8-resident). The pinned checkpoint is loaded from the
+# node-local RAID mounted at /models; the 7200s readiness timeout also covers
+# first-boot trtllm-gen NVFP4 cubin autotuning (~15 min).
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +71/-0; `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` added +62/-0
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci_system/test_dispatch_workflows.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1179 - perf(k3): ll bf16 router GEMM

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1179
- 状态/时间: merged / 2026-08-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `1d9eb83fa153`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1340/-2，可读 patch 1387 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +19/-2 (21 lines); hunks: -866,6 +866,15 @@ def kimi3_qkvfab_projection(; -896,6 +905,8 @@ def kimi3_router_projection(; symbols: kimi3_qkvfab_projection, _ll_bf16_usable, _mm_out_dtype_supported, kimi3_router_projection，涉及 `kimi3_qkvfab_projection, _ll_bf16_usable, _mm_out_dtype_supported`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +19/-2 (21 lines); hunks: -866,6 +866,15 @@ def kimi3_qkvfab_projection(; -896,6 +905,8 @@ def kimi3_router_projection(; symbols: kimi3_qkvfab_projection, _ll_bf16_usable, _mm_out_dtype_supported, kimi3_router_projection
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -866,6 +866,15 @@ def kimi3_qkvfab_projection(
+def _ll_bf16_usable(hidden_states: torch.Tensor, weight: torch.Tensor, m: int) -> bool:
+    """Whether the vendored CuTe dot-product router GEMM can serve this call."""
+    try:
+        from tokenspeed_kernel.ops.gemm.ll_bf16 import ll_bf16_router_supported
+    except ImportError:
+        return False
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +19/-2
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/gemm/test_ll_bf16_router.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1165 - ci: add manual K3 DSpark vision evals

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1165
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml`；关联提交 `eba3f1b0b1da`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+268/-22，可读 patch 439 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` added +63/-0 (63 lines); hunks: -0,0 +1,63；`test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` added +63/-0 (63 lines); hunks: -0,0 +1,63。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` added +63/-0 (63 lines); hunks: -0,0 +1,63
  - `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` added +63/-0 (63 lines); hunks: -0,0 +1,63
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml
@@ -0,0 +1,63 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-mmmu-pro-vision-gb300-slurm
+type: eval
+workflow_stage: model-test
+triggers:
+  - slurm
diff -- test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml
@@ -0,0 +1,63 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-ocr-bench-gb300-slurm
+type: eval
+workflow_stage: model-test
+triggers:
+  - slurm
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` added +63/-0; `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` added +63/-0
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml`, `test/ci_system/pipeline.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1184 - perf(k3): route a whole verify window through the packed top-k

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1184
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py`；关联提交 `786f8f2038f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+352/-27，可读 patch 581 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +22/-9 (31 lines); hunks: -32,6 +32,11 @@ def _kimi3_sigmoid_bias_topk_kernel(; -52,7 +57,9 @@ def _kimi3_sigmoid_bias_topk_kernel(; symbols: _kimi3_sigmoid_bias_topk_kernel, kimi3_sigmoid_bias_topk，涉及 `_kimi3_sigmoid_bias_topk_kernel, kimi3_sigmoid_bias_topk`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +22/-9 (31 lines); hunks: -32,6 +32,11 @@ def _kimi3_sigmoid_bias_topk_kernel(; -52,7 +57,9 @@ def _kimi3_sigmoid_bias_topk_kernel(; symbols: _kimi3_sigmoid_bias_topk_kernel, kimi3_sigmoid_bias_topk
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py
@@ -32,6 +32,11 @@ def _kimi3_sigmoid_bias_topk_kernel(
+    # One program per row; every reduction below is row-local.
+    row = tl.program_id(0)
+    logits += row * num_experts
+    topk_ids += row * topk
+    topk_weights += row * topk
@@ -52,7 +57,9 @@ def _kimi3_sigmoid_bias_topk_kernel(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +22/-9
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/moe/test_sigmoid_bias_topk_nvidia.py`, `tokenspeed-kernel/test/ops/test_kimi3_sigmoid_topk_multitoken.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1200 - perf(gemm): route the unrouted K3 decode projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1200
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `f4d8ec6e039c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+259/-72，可读 patch 523 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1 (2 lines); hunks: -1857,7 +1857,7 @@ def forward(; symbols: forward，涉及 `forward`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +21/-1 (22 lines); hunks: -26,7 +26,11; -304,6 +308,7 @@ def kimi3_latent_projection(; symbols: kimi3_latent_projection, kimi3_shared_situ_projection, kimi3_shared_down_projection，涉及 `kimi3_latent_projection, kimi3_shared_situ_projection, kimi3_shared_down_projection`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1 (2 lines); hunks: -1857,7 +1857,7 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +21/-1 (22 lines); hunks: -26,7 +26,11; -304,6 +308,7 @@ def kimi3_latent_projection(; symbols: kimi3_latent_projection, kimi3_shared_situ_projection, kimi3_shared_down_projection
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1857,7 +1857,7 @@ def forward(
-            routed_in = decode_gemv(hidden_states, self.routed_expert_down_proj.weight)
+            routed_in, _ = self.routed_expert_down_proj(hidden_states)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -26,7 +26,11 @@
+from tokenspeed_kernel.ops.gemm.routed_gemv import decode_gemv_routed
@@ -304,6 +308,7 @@ def kimi3_latent_projection(
+    routed = solution == "auto"
@@ -352,6 +357,10 @@ def kimi3_latent_projection(
+    if routed and decode_gemv_routed(hidden_states, weight):
+        from tokenspeed_kernel.ops.gemm.triton_gemv import decode_gemv
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +21/-1
- 验证与风险: diff 自带测试面 `test/gemm_tuning/tune_route.py`, `tokenspeed-kernel/test/ops/gemm/test_routed_gemv.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1203 - ci: move Kimi K3 benchmarks to MI350

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1203
- 状态/时间: merged / 2026-08-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `40b25aa07450`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ triggers:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ triggers:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -7,7 +7,7 @@ triggers:
-    - amd-mi35x-8gpu-test
+    - amd-mi350-8gpu-bench
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-dspark-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1031 - feat(kimi-k3): serve DSpark drafts (fc_norm + AttnRes tap)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1031
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`；关联提交 `a2daa17d1a14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+226/-10，可读 patch 368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +62/-9 (71 lines); hunks: -2020,6 +2020,7 @@ def __init__(; -2093,6 +2094,10 @@ def _fused_attnres_graph_available(; symbols: __init__, _fused_attnres_graph_available, get_layer, _refresh_dflash_capture_fallback，涉及 `__init__, _fused_attnres_graph_available, get_layer`；`python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +38/-0 (38 lines); hunks: -56,6 +56,7; -315,6 +316,17 @@ def __init__(; symbols: __init__, project_target_hidden, _finalize_hidden, post_load_weights，涉及 `__init__, project_target_hidden, _finalize_hidden`；`python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` modified +11/-0 (11 lines); hunks: -42,6 +42,8; -73,6 +75,8 @@ def __init__(; symbols: KimiK3DSparkConfig, __init__, validate_k3_dspark_config，涉及 `KimiK3DSparkConfig, __init__, validate_k3_dspark_config`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +62/-9 (71 lines); hunks: -2020,6 +2020,7 @@ def __init__(; -2093,6 +2094,10 @@ def _fused_attnres_graph_available(; symbols: __init__, _fused_attnres_graph_available, get_layer, _refresh_dflash_capture_fallback
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +38/-0 (38 lines); hunks: -56,6 +56,7; -315,6 +316,17 @@ def __init__(; symbols: __init__, project_target_hidden, _finalize_hidden, post_load_weights
  - `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` modified +11/-0 (11 lines); hunks: -42,6 +42,8; -73,6 +75,8 @@ def __init__(; symbols: KimiK3DSparkConfig, __init__, validate_k3_dspark_config
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2020,6 +2020,7 @@ def __init__(
+        self._dflash_attnres_capture_fallback = False
@@ -2093,6 +2094,10 @@ def _fused_attnres_graph_available(
+        if getattr(self, "_dflash_attnres_capture_fallback", False):
+            return False
+        # B1 already fuses the post-attention mix into the all-reduce.
@@ -2478,10 +2483,20 @@ def get_layer(idx: int, prefix: str):
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -56,6 +56,7 @@
+from tokenspeed.runtime.layers.segmented_rmsnorm import segmented_rmsnorm
@@ -315,6 +316,17 @@ def __init__(
+        self.fc_norm = (
+            nn.ModuleList(
+                [
+                    RMSNorm(int(config.target_hidden_size), eps=eps)
diff -- python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py
@@ -42,6 +42,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +62/-9; `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +38/-0; `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` modified +11/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py`, `python/tokenspeed/runtime/execution/drafter/dflash.py`, `python/tokenspeed/runtime/layers/segmented_rmsnorm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1174 - perf(k3): extend latent-tail fusion to M64 with split collectives

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1174
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`；关联提交 `103120bf778e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+320/-35，可读 patch 787 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +39/-3 (42 lines); hunks: -59,13 +59,17; -475,12 +479,15 @@ class TailPlan:; symbols: TailPlan, _tail_finalize_top_k, __init__, plan，涉及 `TailPlan, _tail_finalize_top_k, __init__`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-0 (6 lines); hunks: -1844,6 +1844,7 @@ def forward(; -1857,6 +1858,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +39/-3 (42 lines); hunks: -59,13 +59,17; -475,12 +479,15 @@ class TailPlan:; symbols: TailPlan, _tail_finalize_top_k, __init__, plan
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-0 (6 lines); hunks: -1844,6 +1844,7 @@ def forward(; -1857,6 +1858,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -59,13 +59,17 @@
+from tokenspeed_kernel.platform import current_platform
-from tokenspeed.runtime.execution.cuda_graph_wrapper import get_is_cuda_graph_phase
+from tokenspeed.runtime.execution.cuda_graph_wrapper import (
+    get_is_capture_mode,
+    get_is_cuda_graph_phase,
+)
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1844,6 +1844,7 @@ def forward(
+        prepared_shared_shard = None
@@ -1857,6 +1858,10 @@ def forward(
+                if plan.split_shared_rs and fork._active:
+                    prepared_shared_shard = self.comm.reduce_scatter_shared(
+                        shared_partial
+                    )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +39/-3; `python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_k3_moe_tail_equivalence.py`, `tokenspeed-kernel/test/ops/moe/test_latent_tail_distributed.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1187 - test: kimi-k3 agentic decode-throughput bench

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1187
- 状态/时间: merged / 2026-08-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`；关联提交 `0b61a2de6c20`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+421/-0，可读 patch 427 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +25/-0 (25 lines); hunks: -0,0 +1,25；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +25/-0 (25 lines); hunks: -0,0 +1,25；`test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` added +169/-0 (169 lines); hunks: -0,0 +1,169；`test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: num_gpus_from_config, collect, main，涉及 `num_gpus_from_config, collect, main`。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +25/-0 (25 lines); hunks: -0,0 +1,25
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +25/-0 (25 lines); hunks: -0,0 +1,25
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` added +169/-0 (169 lines); hunks: -0,0 +1,169
  - `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` added +86/-0 (86 lines); hunks: -0,0 +1,86; symbols: num_gpus_from_config, collect, main
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -0,0 +1,25 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/Kimi-K3-NVFP4 \
+    --attn-tp-size 8 \
+    --ep-size 8 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh
@@ -0,0 +1,25 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/Kimi-K3-NVFP4 \
+    --attn-tp-size 8 \
+    --moe-tp-size 8 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh
@@ -0,0 +1,169 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` added +25/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` added +25/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` added +169/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` added +86/-0
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/kimi_k3/tokenspeed/README.md`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_dp8_moe_ep8.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1135 - perf(kimi3): tune small-batch latent projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1135
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`；关联提交 `4b3e51426500`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+58/-7，可读 patch 149 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +38/-6 (44 lines); hunks: -55,6 +55,10 @@ def _use_gluon_mediumm(m: int, k: int, n: int) -> bool:; -280,10 +284,11 @@ def kimi3_latent_projection(; symbols: _use_gluon_mediumm, _use_gluon_smallm, _use_gluon_largem, kimi3_latent_projection，涉及 `_use_gluon_mediumm, _use_gluon_smallm, _use_gluon_largem`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +38/-6 (44 lines); hunks: -55,6 +55,10 @@ def _use_gluon_mediumm(m: int, k: int, n: int) -> bool:; -280,10 +284,11 @@ def kimi3_latent_projection(; symbols: _use_gluon_mediumm, _use_gluon_smallm, _use_gluon_largem, kimi3_latent_projection
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -55,6 +55,10 @@ def _use_gluon_mediumm(m: int, k: int, n: int) -> bool:
+def _use_gluon_smallm(m: int, k: int, n: int) -> bool:
+    return m in (2, 4) and (k, n) == (KIMI3_LATENT_SIZE, KIMI3_HIDDEN_SIZE)
@@ -280,10 +284,11 @@ def kimi3_latent_projection(
+    ``solution='gluon_smallm'`` forces the split-K small-M gfx950 kernel,
-    ``solution='gluon_largem'`` forces the large-M gfx950 kernel. ``auto`` uses
-    their measured gfx950 crossovers for canonical K3 shapes and retains the
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +38/-6
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_kimi3_projection_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1225 - ci(k3): give the Slurm aime26 gates the budget their context window allow

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1225
- 状态/时间: merged / 2026-08-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；关联提交 `06a63156a1d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+6/-6，可读 patch 41 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-3 (6 lines); hunks: -53,10 +53,10 @@ eval:；`test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml` modified +1/-1 (2 lines); hunks: -48,7 +48,7 @@ eval:；`test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -48,7 +48,7 @@ eval:；`test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -61,7 +61,7 @@ eval:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-3 (6 lines); hunks: -53,10 +53,10 @@ eval:
  - `test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml` modified +1/-1 (2 lines); hunks: -48,7 +48,7 @@ eval:
  - `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -48,7 +48,7 @@ eval:
  - `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -61,7 +61,7 @@ eval:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -53,10 +53,10 @@ eval:
-    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":32768,"extra_body":{"reasoning_effort":"high"}}'
+    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":63488,"extra_body":{"reasoning_effort":"high"}}'
-# 65536-token evalscope protocol (tp16, PR #1128); the mxfp4 sibling records
-# 0.9333 on this exact 32768-token CI protocol.
+# 65536-token evalscope protocol (tp16, PR #1128); the mxfp4 sibling recorded
+# 0.9333 under the earlier 32768-token cap this protocol no longer uses.
diff -- test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml
@@ -48,7 +48,7 @@ eval:
-    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":32768,"extra_body":{"reasoning_effort":"high"}}'
+    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":63488,"extra_body":{"reasoning_effort":"high"}}'
diff -- test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -48,7 +48,7 @@ eval:
-    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":32768,"extra_body":{"reasoning_effort":"high"}}'
+    --generation-config '{"do_sample":true,"temperature":1.0,"max_tokens":63488,"extra_body":{"reasoning_effort":"high"}}'
diff -- test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -61,7 +61,7 @@ eval:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-3; `test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml` modified +1/-1; `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1; `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-mxfp4-tp16-four-node-evalscope-aime26-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1242 - chore(kimi-k3): use TokenSpeed MLA for agentic drafter

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1242
- 状态/时间: merged / 2026-08-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`；关联提交 `1d9061892b1b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+3/-3，可读 patch 27 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ exec ts serve \。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ exec ts serve \
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -17,7 +17,7 @@ exec ts serve \
-    --drafter-attention-backend mla \
+    --drafter-attention-backend tokenspeed_mla \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh
@@ -17,7 +17,7 @@ exec ts serve \
-    --drafter-attention-backend mla \
+    --drafter-attention-backend tokenspeed_mla \
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_dp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1140 - perf(kimi-k3): tune small-M MoE decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1140
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `f17b03efc172`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+348/-79，可读 patch 752 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1 (2 lines); hunks: -1853,7 +1853,7 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_config.py` modified +34/-0 (34 lines); hunks: -592,6 +592,40 @@ def __init__(self, **kwargs):; symbols: __init__, test_native_kimi_moe_zero_tokens_bypass_fused_pipeline, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset，涉及 `__init__, test_native_kimi_moe_zero_tokens_bypass_fused_pipeline, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1 (2 lines); hunks: -1853,7 +1853,7 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_config.py` modified +34/-0 (34 lines); hunks: -592,6 +592,40 @@ def __init__(self, **kwargs):; symbols: __init__, test_native_kimi_moe_zero_tokens_bypass_fused_pipeline, test_cross_dp_ep_gather_uses_dp_group_and_returns_local_offset
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1853,7 +1853,7 @@ def forward(
-            if self._use_fused_decode_pipeline and hidden_states.shape[0] == 1:
+            if self._use_fused_decode_pipeline and 0 < hidden_states.shape[0] <= 4:
diff -- test/runtime/test_kimi_k3_config.py
@@ -592,6 +592,40 @@ def __init__(self, **kwargs):
+    def test_native_kimi_moe_zero_tokens_bypass_fused_pipeline(self):
+        from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE
+        hidden_states = torch.empty(0, 64)
+        prefix_sum = torch.empty_like(hidden_states)
+        native_latent_moe = mock.Mock(return_value=prefix_sum)
+        fused_pipeline = mock.Mock(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-1
  - tests: `test/runtime/test_kimi_k3_config.py` modified +34/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/test/ops/moe/test_gluon_mxfp4_amd.py`, `tokenspeed-kernel/test/ops/moe/test_gluon_mxfp4_routing_gfx950.py`, `tokenspeed-kernel/test/ops/test_kimi3_projection_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1152 - fix(cache): support attention-DP for Kimi-K3 by deriving the MLA packing from the KDA state size

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1152
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `f5819a660d21`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+93/-26，可读 patch 196 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +12/-8 (20 lines); hunks: -21,8 +21,9; -57,7 +58,6; symbols: _one_based_layers, fields_for_layer, packing，涉及 `_one_based_layers, fields_for_layer, packing`；`test/runtime/test_kimi_k3_cache_spec.py` modified +62/-8 (70 lines); hunks: -58,27 +58,81 @@ def test_lcm_reference_geometry_is_exact() -> None:; symbols: test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_geometry_shrinks_with_the_kda_state_at_tp16, test_attention_dp_layouts_grow_the_mla_packing，涉及 `test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_geometry_shrinks_with_the_kda_state_at_tp16`；`test/runtime/test_kimi_k3_config.py` modified +17/-9 (26 lines); hunks: -696,21 +696,29 @@ def _plan(cfg, tp):; symbols: _plan, test_linear_packing_scales_with_attn_tp, test_mla_packing_scales_with_attn_tp, test_reduced_layer_variant_plans，涉及 `_plan, test_linear_packing_scales_with_attn_tp, test_mla_packing_scales_with_attn_tp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +12/-8 (20 lines); hunks: -21,8 +21,9; -57,7 +58,6; symbols: _one_based_layers, fields_for_layer, packing
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-8 (70 lines); hunks: -58,27 +58,81 @@ def test_lcm_reference_geometry_is_exact() -> None:; symbols: test_lcm_reference_geometry_is_exact, test_lcm_geometry_packs_two_kda_pages_at_tp16, test_lcm_geometry_shrinks_with_the_kda_state_at_tp16, test_attention_dp_layouts_grow_the_mla_packing
  - `test/runtime/test_kimi_k3_config.py` modified +17/-9 (26 lines); hunks: -696,21 +696,29 @@ def _plan(cfg, tp):; symbols: _plan, test_linear_packing_scales_with_attn_tp, test_mla_packing_scales_with_attn_tp, test_reduced_layer_variant_plans
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -21,8 +21,9 @@
-are dense and pin a 12:1 packing; the state groups pack to match the MLA
-plane's byte width so no parent is wasted.
+are dense and pin the smallest packing whose plane width covers one per-layer
+KDA state (12 at attn tp=8); the state groups pack to match the MLA plane's
+byte width so no parent is wasted.
@@ -57,7 +58,6 @@
diff -- test/runtime/test_kimi_k3_cache_spec.py
@@ -58,27 +58,81 @@ def test_lcm_reference_geometry_is_exact() -> None:
-def test_lcm_geometry_packs_two_kda_pages_at_tp16() -> None:
-    """KDA state halves at TP16; two pages pack per MLA-sized plane."""
+def test_lcm_geometry_shrinks_with_the_kda_state_at_tp16() -> None:
+    """KDA state halves at TP16; the plane and the parent halve with it."""
-        "full_attention": 12,
-        "linear_attention_0": 2,
diff -- test/runtime/test_kimi_k3_config.py
@@ -696,21 +696,29 @@ def _plan(cfg, tp):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +12/-8
  - tests: `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-8; `test/runtime/test_kimi_k3_config.py` modified +17/-9
- 验证与风险: diff 自带测试面 `test/runtime/conftest.py`, `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1263 - perf(kimi-k3): select SiTU routing by forward phase

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1263
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `0cfd6a30da55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+492/-164，可读 patch 1050 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +71/-32 (103 lines); hunks: -1352,7 +1352,8 @@ class KimiLinearMoE(nn.Module):; -1437,24 +1438,9 @@ def __init__(; symbols: KimiLinearMoE, __init__，涉及 `KimiLinearMoE, __init__`；`test/runtime/test_kimi_k3_config.py` modified +33/-0 (33 lines); hunks: -148,6 +148,32 @@ def test_mamba2_cache_params_respects_tp(self):; -391,6 +417,7 @@ def capture_backend(**kwargs):; symbols: test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_hybrid_moe_precomputes_routing_only_for_decode, test_mla_mixed_batch_slices_decode_gate_to_live_rows，涉及 `test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_hybrid_moe_precomputes_routing_only_for_decode`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +71/-32 (103 lines); hunks: -1352,7 +1352,8 @@ class KimiLinearMoE(nn.Module):; -1437,24 +1438,9 @@ def __init__(; symbols: KimiLinearMoE, __init__
  - `test/runtime/test_kimi_k3_config.py` modified +33/-0 (33 lines); hunks: -148,6 +148,32 @@ def test_mamba2_cache_params_respects_tp(self):; -391,6 +417,7 @@ def capture_backend(**kwargs):; symbols: test_mamba2_cache_params_respects_tp, KimiK3RegistrationTests, test_hybrid_moe_precomputes_routing_only_for_decode, test_mla_mixed_batch_slices_decode_gate_to_live_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1352,7 +1352,8 @@ class KimiLinearMoE(nn.Module):
-      platforms use flashinfer's TRTLLM-Gen SiTU MoE.
+      platforms use flashinfer's TRTLLM-Gen SiTU MoE. The selected MoE kernel
+      advertises whether it consumes precomputed TopK or routes from logits.
@@ -1437,24 +1438,9 @@ def __init__(
-        self.topk = TopK(
-            top_k=self.top_k,
diff -- test/runtime/test_kimi_k3_config.py
@@ -148,6 +148,32 @@ def test_mamba2_cache_params_respects_tp(self):
+    def test_hybrid_moe_precomputes_routing_only_for_decode(self):
+        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
+        from tokenspeed.runtime.layers.moe.topk import TopKOutputFormat
+        from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE
+        layer = KimiLinearMoE.__new__(KimiLinearMoE)
+        torch.nn.Module.__init__(layer)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +71/-32
  - tests: `test/runtime/test_kimi_k3_config.py` modified +33/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/layers/test_moe_expert.py`, `test/runtime/layers/test_moe_topk.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1270 - fix(kimi3): warm the MoE auxiliary stream before graph capture

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1270
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `e478127abd94`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+174/-1，可读 patch 190 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-1 (17 lines); hunks: -102,6 +102,7; -1846,7 +1847,21 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` added +158/-0 (158 lines); hunks: -0,0 +1,158; symbols: _SpyFork, __init__, scope, branch，涉及 `_SpyFork, __init__, scope`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-1 (17 lines); hunks: -102,6 +102,7; -1846,7 +1847,21 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` added +158/-0 (158 lines); hunks: -0,0 +1,158; symbols: _SpyFork, __init__, scope, branch
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -102,6 +102,7 @@
+    get_is_cuda_graph_phase,
@@ -1846,7 +1847,21 @@ def forward(
-        with self.stream_fork.scope(enable=get_is_capture_mode()) as fork:
+        # Enable the fork for the whole graph phase, but only overlap during
+        # capture. The pre-capture warmup runs with capture mode off, so gating
+        # ``enable`` on it left the auxiliary stream completely untouched until
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -0,0 +1,158 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-1
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` added +158/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1283 - ci(kimi-k3): cover TP8/EP1 on gfx950 with manual trigger

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1283
- 状态/时间: merged / 2026-08-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `189ea2ce7a85`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+231/-1，可读 patch 261 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: of，涉及 `of`；`test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +80/-0 (80 lines); hunks: -0,0 +1,80；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +21/-1 (22 lines); hunks: -34,18 +34,32; -99,8 +113,14 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _SpyFork, _make_moe，涉及 `_SpyFork, _make_moe`。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml` added +130/-0 (130 lines); hunks: -0,0 +1,130; symbols: of
  - `test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +80/-0 (80 lines); hunks: -0,0 +1,80
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +21/-1 (22 lines); hunks: -34,18 +34,32; -99,8 +113,14 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _SpyFork, _make_moe
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml
@@ -0,0 +1,130 @@
+api_version: ci.tokenspeed.io/v1
+# TP8/EP1 counterpart to the tp8ep8 job. Every other Kimi-K3 AMD job runs
+# EP8, so the tensor-parallel MoE placement -- and with it the gfx950 A8W4
+# SiTU kernel -- had no CI coverage at all.
+#
+# The gap was not theoretical: EP1 deadlocked during HIP graph capture
diff -- test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -0,0 +1,80 @@
+api_version: ci.tokenspeed.io/v1
+# Accuracy coverage for the TP8/EP1 placement, which selects the gfx950 A8W4
+# SiTU MoE kernel instead of the A16W4 EP path every other Kimi-K3 AMD job
+# exercises. That kernel quantizes activations to FP8, so it is the config
+# where a numerics regression would show up first -- and it shipped with one:
+# the MoE combine wrote to a freshly allocated tensor instead of the caller's
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -34,18 +34,32 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml` added +130/-0; `test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +80/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +21/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep1-evalscope-random-4k-1k-mi35x.yaml`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1280 - ci: run Kimi K3 vision evals nightly

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1280
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml`；关联提交 `ef55149fcc1b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+250/-11，可读 patch 335 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-mmmu-pro-vision-gb3...；`test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-ocr-bench-gb300-slurm。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-mmmu-pro-vision-gb3...
  - `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-ocr-bench-gb300-slurm
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml
@@ -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-mmmu-pro-vision-gb300-slurm
-  - slurm
+  - nightly
diff -- test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml
@@ -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-dspark-tp8-two-node-ocr-bench-gb300-slurm
-  - slurm
+  - nightly
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml` modified +1/-1; `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-mmmu-pro-vision-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-mxfp4-dspark-tp8-two-node-kvv-ocr-bench-gb300-slurm.yaml`, `test/ci_system/pipeline.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1289 - ci: fix kimi k3 perf tokenizer cache

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1289
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `3c9418bac124`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+13/-3，可读 patch 65 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +6/-1 (7 lines); hunks: -49,13 +49,17 @@ perf:; -65,7 +69,8 @@ perf:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +6/-1 (7 lines); hunks: -49,13 +49,17 @@ perf:; -65,7 +69,8 @@ perf:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -49,13 +49,17 @@ perf:
+  # EvalScope loads remote tokenizer paths through ModelScope even when the
+  # dataset source is Hugging Face, so materialize the HF tokenizer locally.
+    TOKENIZER_PATH="$OUTPUTS_DIR/tokenizer" &&
+    /tmp/evalscope-perf/bin/python -c 'import sys; from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("moonshotai/Kimi-K3", trust_remote_code=True).save_pretrai
@@ -65,7 +69,8 @@ perf:
-    --tokenizer-path moonshotai/Kimi-K3
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +6/-1
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-dspark-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/random_benchmark/tokenspeed/collect_outputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1300 - perf(k3): end the fused MoE tail at its profit edge, not its capacity

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1300
- 状态/时间: merged / 2026-08-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`；关联提交 `8f0507fa2da8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+44/-4，可读 patch 90 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +8/-2 (10 lines); hunks: -99,6 +99,9 @@ class K3MoETailTier(IntEnum):; -117,7 +120,8 @@ def select_k3_moe_tail_tier(; symbols: K3MoETailTier, select_k3_moe_tail_tier, plan，涉及 `K3MoETailTier, select_k3_moe_tail_tier, plan`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +8/-2 (10 lines); hunks: -99,6 +99,9 @@ class K3MoETailTier(IntEnum):; -117,7 +120,8 @@ def select_k3_moe_tail_tier(; symbols: K3MoETailTier, select_k3_moe_tail_tier, plan
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -99,6 +99,9 @@ class K3MoETailTier(IntEnum):
+# Measured profit edge of the fused tail; the kernel's own capacity is larger.
+TAIL_FUSION_MAX_TOKENS = 32
@@ -117,7 +120,8 @@ def select_k3_moe_tail_tier(
-        tail_fusion_max_tokens: Fused decode kernel capacity, 0 when absent.
+        tail_fusion_max_tokens: Largest token count the fused tail is both
+            able and worth running at, 0 when absent.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +8/-2
- 验证与风险: diff 自带测试面 `test/runtime/test_k3_moe_tail_equivalence.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1306 - ci: add B300 Kimi K3 DeepSWE workflow

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1306
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-deepswe-b300.yaml`；关联提交 `5afee017455c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+597/-0，可读 patch 610 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-deepswe-b300.yaml` added +55/-0 (55 lines); hunks: -0,0 +1,55。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-deepswe-b300.yaml` added +55/-0 (55 lines); hunks: -0,0 +1,55
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-deepswe-b300.yaml
@@ -0,0 +1,55 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-kimi-k3-deepswe-b300
+type: eval
+workflow_stage: model-test
+triggers:
+  - manual
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-deepswe-b300.yaml` added +55/-0
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/deepswe/kimi_code_agent.py`, `test/ci/deepswe/run_deepswe.sh`, `test/ci/deepswe/summarize.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1315 - ci: trust Kimi K3 tokenizer code

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1315
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-deepswe-b300.yaml`；关联提交 `ad9d831e8062`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-deepswe-b300.yaml` modified +1/-0 (1 lines); hunks: -17,6 +17,7 @@ server:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-deepswe-b300.yaml` modified +1/-0 (1 lines); hunks: -17,6 +17,7 @@ server:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-deepswe-b300.yaml
@@ -17,6 +17,7 @@ server:
+    --trust-remote-code
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-deepswe-b300.yaml` modified +1/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-deepswe-b300.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1318 - perf(k3): decode gates, GEMV route QA, and FlashInfer 0.6.18 re-tune

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1318
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `c0ab49a9e888`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+649/-20，可读 patch 833 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +17/-2 (19 lines); hunks: -114,6 +114,7 @@ def select_k3_moe_tail_tier(; -124,6 +125,8 @@ def select_k3_moe_tail_tier(; symbols: select_k3_moe_tail_tier, __init__, plan，涉及 `select_k3_moe_tail_tier, __init__, plan`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-3 (17 lines); hunks: -1874,12 +1874,23 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +2/-1 (3 lines); hunks: -101,7 +101,8 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe，涉及 `_make_moe`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +17/-2 (19 lines); hunks: -114,6 +114,7 @@ def select_k3_moe_tail_tier(; -124,6 +125,8 @@ def select_k3_moe_tail_tier(; symbols: select_k3_moe_tail_tier, __init__, plan
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-3 (17 lines); hunks: -1874,12 +1874,23 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +2/-1 (3 lines); hunks: -101,7 +101,8 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -114,6 +114,7 @@ def select_k3_moe_tail_tier(
+    is_decode: bool = False,
@@ -124,6 +125,8 @@ def select_k3_moe_tail_tier(
+        is_decode: Whether this forward is a decode (spec-verify included);
+            rank-uniform and stable between graph capture and replay.
@@ -134,7 +137,12 @@ def select_k3_moe_tail_tier(
-    if multimem_ok and MULTIMEM_AR_MIN_TOKENS <= num_tokens <= MULTIMEM_AR_MAX_TOKENS:
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1874,12 +1874,23 @@ def forward(
-        # TopK, its single small CTA overlaps down_proj from the aux stream,
-        # followed by the shared chain. Kernel routing bypasses that CTA.
+        # TopK runs on the fork branch beside down_proj; routing bypasses it.
-        plan = self.comm.plan(num_tokens, hidden_states)
+        plan = self.comm.plan(
+            num_tokens,
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -101,7 +101,8 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +17/-2; `python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-3
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +2/-1
- 验证与风险: diff 自带测试面 `test/gemm_tuning/tune_route.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/test/ops/gemm/test_routed_gemv.py`, `tokenspeed-kernel/test/thirdparty/test_kda_gate_precompute.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1330 - perf(kimi3): let the MoE tail join its reductions without a lane

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1330
- 状态/时间: merged / 2026-08-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `405acad13163`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+137/-3，可读 patch 249 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +26/-1 (27 lines); hunks: -115,6 +115,7 @@ def select_k3_moe_tail_tier(; -123,7 +124,12 @@ def select_k3_moe_tail_tier(; symbols: select_k3_moe_tail_tier, plan，涉及 `select_k3_moe_tail_tier, plan`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-0 (1 lines); hunks: -1541,6 +1541,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_config.py` modified +3/-0 (3 lines); hunks: -238,6 +238,7 @@ def __init__(self, *args, **kwargs):; -476,6 +477,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +26/-1 (27 lines); hunks: -115,6 +115,7 @@ def select_k3_moe_tail_tier(; -123,7 +124,12 @@ def select_k3_moe_tail_tier(; symbols: select_k3_moe_tail_tier, plan
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-0 (1 lines); hunks: -1541,6 +1541,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_config.py` modified +3/-0 (3 lines); hunks: -238,6 +238,7 @@ def __init__(self, *args, **kwargs):; -476,6 +477,7 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -115,6 +115,7 @@ def select_k3_moe_tail_tier(
+    join_moe_reduce: bool = False,
@@ -123,7 +124,12 @@ def select_k3_moe_tail_tier(
-        fused_moe_ar: Whether the fused-AR execution plan is armed.
+        fused_moe_ar: Whether the fused-AR execution plan is armed (implies a
+            backend-owned lane, so TRT-LLM only).
+        join_moe_reduce: Whether the routed and shared partials can be reduced
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1541,6 +1541,7 @@ def __init__(
+            shard_up_projection=self._shard_up_projection,
diff -- test/runtime/test_kimi_k3_config.py
@@ -238,6 +238,7 @@ def __init__(self, *args, **kwargs):
+                has_tp_ep=True,
@@ -476,6 +477,7 @@ def __init__(self, **kwargs):
+                has_tp_ep=True,
@@ -544,6 +546,7 @@ def __init__(self, **kwargs):
+                has_tp_ep=True,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +26/-1; `python/tokenspeed/runtime/models/kimi_k3.py` modified +1/-0
  - tests: `test/runtime/test_kimi_k3_config.py` modified +3/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_k3_moe_tail_tier.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1340 - docs: fix kimi_k2.5 agentic bench README cd paths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1340
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md`, `test/agentic_benchmark/kimi_k2.5/trtllm/README.md`；关联提交 `ba1b1c71da93`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ outputs/ / /parallel_ _number_ / # per-run evalscope artifa；`test/agentic_benchmark/kimi_k2.5/trtllm/README.md` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ outputs/ / /parallel_ _number_ / # per-run evalscope artifa。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ outputs/ / /parallel_ _number_ / # per-run evalscope artifa
  - `test/agentic_benchmark/kimi_k2.5/trtllm/README.md` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ outputs/ / /parallel_ _number_ / # per-run evalscope artifa
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md
@@ -18,7 +18,7 @@ outputs/<sweep_ts>/<config>/parallel_<P>_number_<N>/  # per-run evalscope artifa
-cd test/agentic_benchmark/tokenspeed
+cd test/agentic_benchmark/kimi_k2.5/tokenspeed
diff -- test/agentic_benchmark/kimi_k2.5/trtllm/README.md
@@ -18,7 +18,7 @@ outputs/<sweep_ts>/<config>/parallel_<P>_number_<N>/  # per-run evalscope artifa
-cd test/agentic_benchmark/trtllm
+cd test/agentic_benchmark/kimi_k2.5/trtllm
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md` modified +1/-1; `test/agentic_benchmark/kimi_k2.5/trtllm/README.md` modified +1/-1
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/kimi_k2.5/tokenspeed/README.md`, `test/agentic_benchmark/kimi_k2.5/trtllm/README.md`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1358 - perf(kimi-k3): project the router, routed latent and shared gate/up together

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1358
- 状态/时间: merged / 2026-09-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `fe80daf104b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+287/-35，可读 patch 536 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +72/-7 (79 lines); hunks: -62,7 +62,9; -499,6 +501,9 @@ class TailPlan:; symbols: TailPlan, _tail_finalize_top_k, _acquire_symm_join_outputs, K3MoeTailComm，涉及 `TailPlan, _tail_finalize_top_k, _acquire_symm_join_outputs`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +35/-16 (51 lines); hunks: -1873,10 +1873,6 @@ def forward(; -1892,10 +1888,35 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +4/-0 (4 lines); hunks: -96,6 +96,7 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; -122,6 +123,9 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe，涉及 `_make_moe`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +72/-7 (79 lines); hunks: -62,7 +62,9; -499,6 +501,9 @@ class TailPlan:; symbols: TailPlan, _tail_finalize_top_k, _acquire_symm_join_outputs, K3MoeTailComm
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +35/-16 (51 lines); hunks: -1873,10 +1873,6 @@ def forward(; -1892,10 +1888,35 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +4/-0 (4 lines); hunks: -96,6 +96,7 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; -122,6 +123,9 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -62,7 +62,9 @@
+    acquire_all_reduce_outputs,
+    can_acquire_all_reduce_outputs,
@@ -499,6 +501,9 @@ class TailPlan:
+        symm_outputs: Producer-direct (routed, shared) views of symmetric
+            memory, or None. When set the producers write into these and the
+            tail reduces the pair in place; ``lane`` is None in that case.
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1873,10 +1873,6 @@ def forward(
-        # Router runs uncontended on main (3us; on aux it starves to 14us
-        # under concurrent GEMMs). When the selected experts need precomputed
-        # TopK runs on the fork branch beside down_proj; routing bypasses it.
-        router_logits = self.gate(hidden_states)
@@ -1892,10 +1888,35 @@ def forward(
-        if plan.lane is not None:
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -96,6 +96,7 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +72/-7; `python/tokenspeed/runtime/models/kimi_k3.py` modified +35/-16
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +4/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1375 - perf(k3): optimize prefill MoE blocks on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1375
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `f02a74b5f06f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+2440/-754，可读 patch 4662 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1 (4 lines); hunks: -1471,7 +1471,8 @@ def __init__(; -1606,6 +1607,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_config.py` modified +1/-0 (1 lines); hunks: -440,6 +440,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1 (4 lines); hunks: -1471,7 +1471,8 @@ def __init__(; -1606,6 +1607,7 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_config.py` modified +1/-0 (1 lines); hunks: -440,6 +440,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1471,7 +1471,8 @@ def __init__(
-            # Native gfx950 and Hopper Marlin both run A16W4 (bf16 activations).
+            # Native gfx950 accepts bf16 model activations; the selected kernel
+            # may quantize them internally. Hopper Marlin runs A16W4.
@@ -1606,6 +1607,7 @@ def __init__(
+                linear_clamp=self.experts.activation_situ_linear_beta,
diff -- test/runtime/test_kimi_k3_config.py
@@ -440,6 +440,7 @@ def __init__(self, *args, **kwargs):
+                self.activation_situ_linear_beta = kwargs["activation_situ_linear_beta"]
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-1
  - tests: `test/runtime/test_kimi_k3_config.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_config.py`, `tokenspeed-kernel/test/ops/moe/test_gluon_mxfp4_situ_gfx950.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1379 - ci(kimi-k3): use EAGLE3 for AMD eval and perf gates

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1379
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；关联提交 `2903e0d53064`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+84/-59，可读 patch 257 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-4 (7 lines); hunks: -1,9 +1,8；`test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +2/-1 (3 lines); hunks: -1,9 +1,10；`test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -1,5 +1,5。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-4 (7 lines); hunks: -1,9 +1,8
  - `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +2/-1 (3 lines); hunks: -1,9 +1,10
  - `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -1,5 +1,5
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -1,9 +1,8 @@
-# the speculator-free NVFP4 gate. Speculative flags follow the proven AMD
-# DSpark gate (kimi-k3-dspark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml), except
-# the drafter backend: that gate's `mla` is the portable choice, and CuteDSL
-# is faster where it exists.
+# the speculator-free NVFP4 gate. This NVIDIA job intentionally retains DSpark
+# even though the AMD AIME26 gate now uses EAGLE3; CuteDSL remains the faster
diff -- test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml
@@ -1,9 +1,10 @@
+# Keep the pure target as a manual control; the matching EAGLE3 configuration
+# is the per-commit Kimi-K3 performance gate.
-  - per-commit
diff -- test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -1,5 +1,5 @@
-# Keep the pure target as a manual control; the matching DSpark configuration
+# Keep the pure target as a manual control; the matching EAGLE3 configuration
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +3/-4; `test/ci/perf/kimi-k3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml` modified +2/-1; `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/eval/kimi-k3-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/eval/kimi-k3-nvfp4-dspark-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1394 - perf(k3): accelerate TP8/EP1 EAGLE3 verification

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1394
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`；关联提交 `5e19bea72385`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+21/-13，可读 patch 85 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` renamed +5/-4 (9 lines); hunks: -1,7 +1,8; -30,7 +31,7 @@ server:；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py` modified +5/-3 (8 lines); hunks: -1191,9 +1191,11 @@ def _maybe_gluon_package_mxfp4_prefill(; symbols: _maybe_gluon_package_mxfp4_prefill，涉及 `_maybe_gluon_package_mxfp4_prefill`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md` modified +4/-0 (4 lines); hunks: -18,6 +18,10 @@ The fused dispatch policy (`fused/moe.py`) is the top of the...。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` renamed +5/-4 (9 lines); hunks: -1,7 +1,8; -30,7 +31,7 @@ server:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py` modified +5/-3 (8 lines); hunks: -1191,9 +1191,11 @@ def _maybe_gluon_package_mxfp4_prefill(; symbols: _maybe_gluon_package_mxfp4_prefill
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md` modified +4/-0 (4 lines); hunks: -18,6 +18,10 @@ The fused dispatch policy (`fused/moe.py`) is the top of the...
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -1,7 +1,8 @@
-# Kimi-K3 + EAGLE3 is the per-commit AIME26 gate. The matching speculator-free
-# configuration remains available as a manual control for direct comparison.
-name: eval-kimi-k3-eagle3-mxfp4-tp8ep8-aime26-amd
+# Kimi-K3 + EAGLE3 TP8/EP1 is the per-commit AIME26 gate. Its small target-MoE
+# verification batches use the optimized A8W4 SiTU path; the matching
+# speculator-free configuration remains available as a manual control.
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py
@@ -1191,9 +1191,11 @@ def _maybe_gluon_package_mxfp4_prefill(
-        # EP ranks own only a fraction of each token's routes. Combining those
-        # sparse local contributions atomically avoids the full top-k scratch.
-        force_reduce = global_num_experts == n_experts and expert_start == 0
+        # EP ranks own only a fraction of each token's routes. For TP, keep the
+        # faster atomic path within the graph-captured EAGLE3 decode window and
+        # preserve deterministic FP32 reduction for larger batches.
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md
@@ -18,6 +18,10 @@ The fused dispatch policy (`fused/moe.py`) is the top of the funnel: it calls
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` renamed +5/-4
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py` modified +5/-3; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md` modified +4/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci_system/test_eval_configs.py`, `tokenspeed-kernel/test/ops/moe/test_gluon_mxfp4_situ_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1326 - test: update k3 agentic bench

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1326
- 状态/时间: merged / 2026-09-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k2.5/sglang/collect_outputs.py`, `test/agentic_benchmark/kimi_k2.5/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/kimi_k2.5/trtllm/collect_outputs.py`, `test/agentic_benchmark/kimi_k2.5/vllm/collect_outputs.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` 等 9 个文件；关联提交 `7b715917c253`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+509/-184，可读 patch 970 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-5 (15 lines); hunks: -8,18 +8,23 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-5 (15 lines); hunks: -8,18 +8,23 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` added +193/-0 (193 lines); hunks: -0,0 +1,193；`test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +9/-38 (47 lines); hunks: -4,23 +4,12 @@ set -euo pipefail; -31,24 +20,10 @@ python3 -c "import evalscope" 2>/dev/null || \。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-5 (15 lines); hunks: -8,18 +8,23 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-5 (15 lines); hunks: -8,18 +8,23 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` added +193/-0 (193 lines); hunks: -0,0 +1,193
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +9/-38 (47 lines); hunks: -4,23 +4,12 @@ set -euo pipefail; -31,24 +20,10 @@ python3 -c "import evalscope" 2>/dev/null || \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` modified +30/-6 (36 lines); hunks: -5,6 +5,7; -25,6 +26,33 @@ def num_gpus_from_config(config: str) -> int:; symbols: num_gpus_from_config, decoded_tok_per_iter, collect
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -8,18 +8,23 @@ exec ts serve \
-    --gpu-memory-utilization 0.92 \
+    --gpu-memory-utilization 0.9 \
+    --disable-cuda-graph-padding \
-    --speculative-algorithm DSPARK \
-    --speculative-draft-model-path Inferact/Kimi-K3-DSpark \
-    --speculative-num-draft-tokens 8 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh
@@ -8,18 +8,23 @@ exec ts serve \
-    --gpu-memory-utilization 0.92 \
+    --gpu-memory-utilization 0.9 \
+    --disable-cuda-graph-padding \
-    --speculative-algorithm DSPARK \
-    --speculative-draft-model-path Inferact/Kimi-K3-DSpark \
-    --speculative-num-draft-tokens 8 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm
@@ -0,0 +1,193 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-5; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-5; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` added +193/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +9/-38; `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py` modified +30/-6; `test/agentic_benchmark/glm5.2/tokenspeed/collect_outputs.py` modified +29/-1
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/glm5.2/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/glm5.2/trtllm/collect_outputs.py`, `test/agentic_benchmark/inkling/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/kimi_k2.5/sglang/collect_outputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1383 - perf(k3): shard the latent MoE down projection by column

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1383
- 状态/时间: merged / 2026-09-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/test_kimi_k3_config.py`；关联提交 `4a60ccf97c15`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+5514/-97，可读 patch 6298 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +86/-10 (96 lines); hunks: -88,6 +88,7; -116,6 +117,7; symbols: _assemble_fp8_fused_qkv_a, _shard_k3_up_projection, _k3_local_moe_blocks, _shard_k3_latent_projection，涉及 `_assemble_fp8_fused_qkv_a, _shard_k3_up_projection, _k3_local_moe_blocks`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1 (2 lines); hunks: -610,7 +610,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0 (2 lines); hunks: -149,6 +149,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_config.py` modified +542/-1 (543 lines); hunks: -6,13 +6,15; -144,7 +146,464 @@ def test_kda_state_shapes_respect_tp(self):; symbols: test_kda_state_shapes_respect_tp, _linear_calls_by_prefix, _model_dtype, KimiK3RegistrationTests，涉及 `test_kda_state_shapes_respect_tp, _linear_calls_by_prefix, _model_dtype`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +86/-10 (96 lines); hunks: -88,6 +88,7; -116,6 +117,7; symbols: _assemble_fp8_fused_qkv_a, _shard_k3_up_projection, _k3_local_moe_blocks, _shard_k3_latent_projection
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1 (2 lines); hunks: -610,7 +610,7 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0 (2 lines); hunks: -149,6 +149,8 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_config.py` modified +542/-1 (543 lines); hunks: -6,13 +6,15; -144,7 +146,464 @@ def test_kda_state_shapes_respect_tp(self):; symbols: test_kda_state_shapes_respect_tp, _linear_calls_by_prefix, _model_dtype, KimiK3RegistrationTests
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -88,6 +88,7 @@
+from tokenspeed_kernel.ops.moe.latent_down import KimiK3LatentDownOp
@@ -116,6 +117,7 @@
+    DOWN_MAILBOX_MAX_TOKENS,
@@ -779,10 +781,42 @@ def _assemble_fp8_fused_qkv_a(
-def _shard_k3_up_projection(mapping: Mapping, hidden_size: int) -> bool:
-    """Whether to column-shard K3's routed up projection on NVIDIA."""
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -610,7 +610,7 @@ def __init__(
-        # _shard_k3_up_projection held), so comm and module cannot disagree.
+        # _shard_k3_latent_projection held), so comm and module cannot disagree.
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -149,6 +149,8 @@ def __init__(
+            # One block, re-entered every draft step: nothing rotates.
+            moe_block_count=1,
diff -- test/runtime/test_kimi_k3_config.py
@@ -6,13 +6,15 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +86/-10; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0
  - tests: `test/runtime/test_kimi_k3_config.py` modified +542/-1
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_comm_ops.py`, `test/runtime/layers/test_latent_down_op.py`, `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_k3_moe_tail_equivalence.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1456 - test: update k3 agentic bench (disagg part 1)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1456
- 状态/时间: merged / 2026-09-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/README.md`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/collect_outputs.py`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm` 等 8 个文件；关联提交 `de0af866f552`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+736/-602，可读 patch 1516 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh` added +36/-0 (36 lines); hunks: -0,0 +1,36；`test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm` added +208/-0 (208 lines); hunks: -0,0 +1,208；`test/agentic_benchmark/kimi_k3/tokenspeed_disagg/p_bench.slurm` added +204/-0 (204 lines); hunks: -0,0 +1,204；`test/agentic_benchmark/kimi_k3/tokenspeed_disagg/README.md` added +160/-0 (160 lines); hunks: -0,0 +1,160。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh` added +36/-0 (36 lines); hunks: -0,0 +1,36
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm` added +208/-0 (208 lines); hunks: -0,0 +1,208
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/p_bench.slurm` added +204/-0 (204 lines); hunks: -0,0 +1,204
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/README.md` added +160/-0 (160 lines); hunks: -0,0 +1,160
  - `test/agentic_benchmark/kimi_k3/tokenspeed/pd_sim/README.md` removed +0/-154 (154 lines); hunks: -1,154 +0,0
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh
@@ -0,0 +1,36 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model nvidia/Kimi-K3-NVFP4 \
+    --data-parallel-size 16 \
+    --ep-size 16 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm
@@ -0,0 +1,208 @@
+#!/usr/bin/bash
+# Decode-node simulation as a Slurm sweep: dataset prep, the server and
+# pd_client run as job steps (attention-DP 16 spans 4 nodes of 4 GPUs).
+#
+#   sbatch -N 4 --gres=gpu:4 --time=12:00:00 [-A <account> -p <partition>] \
+#       --export=ALL,CONTAINER_IMAGE=<sqsh-or-ref> \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_disagg/p_bench.slurm
@@ -0,0 +1,204 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_dp16_moe_ep16.sh` added +36/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/d_bench.slurm` added +208/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/p_bench.slurm` added +204/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/README.md` added +160/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/pd_sim/README.md` removed +0/-154; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/pd_client.py` renamed +59/-63
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/.gitignore`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/pd_sim/README.md`, `test/agentic_benchmark/kimi_k3/tokenspeed/pd_sim/d_bench.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1457 - feat(k3): reserve Iris buffers before KV cache sizing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1457
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `97541ba647e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+604/-8，可读 patch 881 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-0 (59 lines); hunks: -65,6 +65,7; -79,6 +80,8; symbols: K3MoETailTier, select_k3_moe_tail_tier, prepare_k3_all_reduce_buffers, K3AttnCommState，涉及 `K3MoETailTier, select_k3_moe_tail_tier, prepare_k3_all_reduce_buffers`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +19/-0 (19 lines); hunks: -147,6 +147,7; -2844,6 +2845,19 @@ class KimiLinearForCausalLM(BaseCausalLM):; symbols: KimiLinearForCausalLM, prepare_communication_runtime, set_eagle3_layers_to_capture, get_input_embeddings，涉及 `KimiLinearForCausalLM, prepare_communication_runtime, set_eagle3_layers_to_capture`；`test/runtime/test_kimi_k3_comm_arming.py` modified +115/-0 (115 lines); hunks: -31,6 +31,9; -49,3 +52,115 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group，涉及 `test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_handles_distinct_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-0 (59 lines); hunks: -65,6 +65,7; -79,6 +80,8; symbols: K3MoETailTier, select_k3_moe_tail_tier, prepare_k3_all_reduce_buffers, K3AttnCommState
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +19/-0 (19 lines); hunks: -147,6 +147,7; -2844,6 +2845,19 @@ class KimiLinearForCausalLM(BaseCausalLM):; symbols: KimiLinearForCausalLM, prepare_communication_runtime, set_eagle3_layers_to_capture, get_input_embeddings
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +115/-0 (115 lines); hunks: -31,6 +31,9; -49,3 +52,115 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -65,6 +65,7 @@
+    prepare_all_reduce_buffers,
@@ -79,6 +80,8 @@
+_IRIS_MAX_TOKENS = 8192
@@ -173,6 +176,62 @@ def select_k3_moe_tail_tier(
+def prepare_k3_all_reduce_buffers(
+    *,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -147,6 +147,7 @@
+    prepare_k3_all_reduce_buffers,
@@ -2844,6 +2845,19 @@ class KimiLinearForCausalLM(BaseCausalLM):
+    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
+        routed_hidden_size = (
+            self.config.routed_expert_hidden_size
+            if self.config.routed_expert_hidden_size is not None
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -31,6 +31,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +19/-0
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +115/-0
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_device_handle.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `tokenspeed-kernel/test/ops/test_communcation.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1458 - perf(kimi3): add gfx1250 large-M WMMA projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1458
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `3fd6ade50d14`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1717/-23，可读 patch 1952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +383/-17 (400 lines); hunks: -16,8 +16,19; -26,7 +37,6; symbols: use_gluon_largem_gfx1250, _use_gluon_largem, _try_gluon_largem_gfx1250, _kimi3_projection_gemv_kernel，涉及 `use_gluon_largem_gfx1250, _use_gluon_largem, _try_gluon_largem_gfx1250`；`tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-3 (6 lines); hunks: -70,7 +70,7 @@ def test_kimi3_router_projection_auto_splits_on_token_count()...; -134,7 +134,7 @@ def test_kimi3_mla_projection_owns_schedule_selection() -> N...; symbols: test_kimi3_router_projection_auto_splits_on_token_count, solution_for, test_kimi3_mla_projection_owns_schedule_selection, test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule，涉及 `test_kimi3_router_projection_auto_splits_on_token_count, solution_for, test_kimi3_mla_projection_owns_schedule_selection`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +383/-17 (400 lines); hunks: -16,8 +16,19; -26,7 +37,6; symbols: use_gluon_largem_gfx1250, _use_gluon_largem, _try_gluon_largem_gfx1250, _kimi3_projection_gemv_kernel
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-3 (6 lines); hunks: -70,7 +70,7 @@ def test_kimi3_router_projection_auto_splits_on_token_count()...; -134,7 +134,7 @@ def test_kimi3_mla_projection_owns_schedule_selection() -> N...; symbols: test_kimi3_router_projection_auto_splits_on_token_count, solution_for, test_kimi3_mla_projection_owns_schedule_selection, test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -16,8 +16,19 @@
+from tokenspeed_kernel.ops.gemm.routed_gemv import decode_gemv_routed
+try:
+    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
+        use_gluon_largem_gfx1250,
+    )
+except ImportError:
diff -- tokenspeed-kernel/test/test_kimi_prefill_ops.py
@@ -70,7 +70,7 @@ def test_kimi3_router_projection_auto_splits_on_token_count() -> None:
-    platform = SimpleNamespace(is_cdna4=False, is_hopper_plus=True)
+    platform = SimpleNamespace(is_cdna4=False, is_cdna5=False, is_hopper_plus=True)
@@ -134,7 +134,7 @@ def test_kimi3_mla_projection_owns_schedule_selection() -> None:
-        return_value=SimpleNamespace(is_cdna4=True),
+        return_value=SimpleNamespace(is_cdna4=True, is_cdna5=False),
@@ -152,7 +152,7 @@ def test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule() -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +383/-17
  - tests: `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-3
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_kimi3_projection_gfx1250.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1471 - perf(kimi-k3): extend Iris all reduce window for moe

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1471
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `4ce763928104`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+107/-21，可读 patch 245 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +11/-2 (13 lines); hunks: -81,6 +81,7; -200,13 +201,21 @@ def prepare_k3_all_reduce_buffers(; symbols: K3MoETailTier, prepare_k3_all_reduce_buffers，涉及 `K3MoETailTier, prepare_k3_all_reduce_buffers`；`test/runtime/test_kimi_k3_comm_arming.py` modified +35/-2 (37 lines); hunks: -123,7 +123,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):; -158,7 +158,40 @@ def test_iris_preparation_handles_moe_only_group(monkeypatch):; symbols: test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group, test_iris_preparation_keeps_baseline_window_for_equal_tp4，涉及 `test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group, test_iris_preparation_keeps_baseline_window_for_equal_tp4`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +11/-2 (13 lines); hunks: -81,6 +81,7; -200,13 +201,21 @@ def prepare_k3_all_reduce_buffers(; symbols: K3MoETailTier, prepare_k3_all_reduce_buffers
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +35/-2 (37 lines); hunks: -123,7 +123,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):; -158,7 +158,40 @@ def test_iris_preparation_handles_moe_only_group(monkeypatch):; symbols: test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group, test_iris_preparation_keeps_baseline_window_for_equal_tp4
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -81,6 +81,7 @@
+_IRIS_BASELINE_PRODUCER_DIRECT_MAX_TOKENS = 48
@@ -200,13 +201,21 @@ def prepare_k3_all_reduce_buffers(
+    expand_moe_window = (
+        groups_are_equal and mapping.attn.tp_size == 8 and mapping.moe.tp_ep_size == 8
+    )
+    producer_direct_max_tokens = (
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -123,7 +123,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):
-            producer_direct_max_numel=8192 * (7168 + 3584),
+            producer_direct_max_numel=48 * (7168 + 3584),
@@ -158,7 +158,40 @@ def test_iris_preparation_handles_moe_only_group(monkeypatch):
-        producer_direct_max_numel=8192 * (7168 + 3584),
+        producer_direct_max_numel=48 * (7168 + 3584),
+        attnres_max_numel=0,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +11/-2
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +35/-2
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1489 - perf(k3): serve the attention reduce from the tokenspeed collective

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1489
- 状态/时间: merged / 2026-09-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `92b062a7332b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+975/-71，可读 patch 1331 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +91/-2 (93 lines); hunks: -34,6 +34,8; -57,7 +59,10; symbols: attn_ar_eligible, K3MoETailTier, __init__, K3MoeTailCommState，涉及 `attn_ar_eligible, K3MoETailTier, __init__`；`test/runtime/test_kimi_k3_comm_arming.py` modified +180/-1 (181 lines); hunks: -30,12 +30,30; -54,6 +72,7 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_handles_distinct_groups，涉及 `test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups`；`test/runtime/test_kimi_k3_attn_res.py` modified +2/-0 (2 lines); hunks: -84,6 +84,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; -135,6 +136,7 @@ def test_unsupported_iris_reduce_defers_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine，涉及 `test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +91/-2 (93 lines); hunks: -34,6 +34,8; -57,7 +59,10; symbols: attn_ar_eligible, K3MoETailTier, __init__, K3MoeTailCommState
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +180/-1 (181 lines); hunks: -30,12 +30,30; -54,6 +72,7 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_handles_distinct_groups
  - `test/runtime/test_kimi_k3_attn_res.py` modified +2/-0 (2 lines); hunks: -84,6 +84,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; -135,6 +136,7 @@ def test_unsupported_iris_reduce_defers_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -34,6 +34,8 @@
+attention reduce        ``1 <= M <= ATTN_AR_MAX_TOKENS`` (tokenspeed
+                        CuteDSL collective, attn TP group)
@@ -57,7 +59,10 @@
+    attn_reduce_shape_supported,
+    build_attn_reduce_collective,
+    multicast_backend_available,
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -30,12 +30,30 @@
+import os
+import sys
+from importlib.util import find_spec
+import pytest
-from tokenspeed.runtime.models.kimi_k3_comm import _tail_finalize_top_k
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -84,6 +84,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +91/-2
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +180/-1; `test/runtime/test_kimi_k3_attn_res.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_latent_tail_attn_contract.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_latent_tail_distributed.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1539 - fix(kimi-k3): restore EAGLE3 prefill numerics

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1539
- 状态/时间: merged / 2026-09-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `97090e201bfa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+16/-17，可读 patch 110 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11 (20 lines); hunks: -86,7 +86,7; -221,21 +221,20 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers，涉及 `prepare_k3_all_reduce_buffers`；`test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5 (10 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; -98,7 +98,7 @@ def test_iris_preparation_deduplicates_equal_groups(monkeypatch):; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_caps_producer_direct_for_equal_groups, test_iris_preparation_handles_distinct_groups，涉及 `test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_caps_producer_direct_for_equal_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11 (20 lines); hunks: -86,7 +86,7; -221,21 +221,20 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5 (10 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; -98,7 +98,7 @@ def test_iris_preparation_deduplicates_equal_groups(monkeypatch):; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_deduplicates_equal_groups, test_iris_preparation_caps_producer_direct_for_equal_groups, test_iris_preparation_handles_distinct_groups
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -86,7 +86,7 @@
-_IRIS_BASELINE_PRODUCER_DIRECT_MAX_TOKENS = 48
+_IRIS_PRODUCER_DIRECT_MAX_BYTES = 1024 * 1024
@@ -221,21 +221,20 @@ def prepare_k3_all_reduce_buffers(
-    expand_moe_window = (
-        groups_are_equal and mapping.attn.tp_size == 8 and mapping.moe.tp_ep_size == 8
-    )
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():
-def test_iris_preparation_deduplicates_equal_groups(monkeypatch):
+def test_iris_preparation_caps_producer_direct_for_equal_groups(monkeypatch):
@@ -98,7 +98,7 @@ def test_iris_preparation_deduplicates_equal_groups(monkeypatch):
-        producer_direct_max_numel=8192 * (7168 + 3584),
+        producer_direct_max_numel=512 * 1024,
@@ -143,7 +143,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep8-evalscope-random-4k-1k-mi35x.yaml`, `test/ci_system/test_eval_configs.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1550 - revert(kimi-k3): restore TP8 producer-direct window

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1550
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `87ff3db8781d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+19/-14，可读 patch 96 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +14/-9 (23 lines); hunks: -86,7 +86,7; -221,20 +221,24 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers，涉及 `prepare_k3_all_reduce_buffers`；`test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5 (10 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; -98,7 +98,7 @@ def test_iris_preparation_caps_producer_direct_for_equal_group...; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_caps_producer_direct_for_equal_groups, test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups，涉及 `test_arming_requires_fused_moe_ar, test_iris_preparation_caps_producer_direct_for_equal_groups, test_iris_preparation_uses_full_window_for_equal_tp8_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +14/-9 (23 lines); hunks: -86,7 +86,7; -221,20 +221,24 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5 (10 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; -98,7 +98,7 @@ def test_iris_preparation_caps_producer_direct_for_equal_group...; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_caps_producer_direct_for_equal_groups, test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -86,7 +86,7 @@
-_IRIS_PRODUCER_DIRECT_MAX_BYTES = 1024 * 1024
+_IRIS_BASELINE_PRODUCER_DIRECT_MAX_TOKENS = 48
@@ -221,20 +221,24 @@ def prepare_k3_all_reduce_buffers(
-    # Iris and RCCL sum in different orders. Using Iris for K3 prefill changed
-    # the greedy EAGLE3 trajectory enough to reduce acceptance and end-to-end
-    # output throughput, despite making this collective faster in isolation.
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():
-def test_iris_preparation_caps_producer_direct_for_equal_groups(monkeypatch):
+def test_iris_preparation_uses_full_window_for_equal_tp8_groups(monkeypatch):
@@ -98,7 +98,7 @@ def test_iris_preparation_caps_producer_direct_for_equal_groups(monkeypatch):
-        producer_direct_max_numel=512 * 1024,
+        producer_direct_max_numel=8192 * (7168 + 3584),
@@ -143,7 +143,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +14/-9
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +5/-5
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1563 - feat(kimi-k3): support MoE all-to-all for attention DP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1563
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `5ee35faa6f9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+1646/-441，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +241/-119 (360 lines); hunks: -60,6 +60,7; -68,6 +69,7; symbols: __init__, _project_q_latent_gated, _k3_local_moe_blocks, _shard_k3_latent_projection，涉及 `__init__, _project_q_latent_gated, _k3_local_moe_blocks`；`test/runtime/test_kimi_k3_moe_attn_dp.py` added +487/-0 (487 lines); hunks: -0,0 +1,487; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__，涉及 `test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts`；`test/runtime/test_kimi_k3_config.py` modified +7/-48 (55 lines); hunks: -257,9 +257,6 @@ def __init__(self, **kwargs):; -574,7 +571,10 @@ def test_shard_predicate_requires_a_divisible_multi_rank_nv...; symbols: __init__, test_shard_predicate_requires_a_divisible_multi_rank_nvidia_group, mapping_for, test_hybrid_moe_precomputes_routing_only_for_decode，涉及 `__init__, test_shard_predicate_requires_a_divisible_multi_rank_nvidia_group, mapping_for`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1 (2 lines); hunks: -110,7 +110,7 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe，涉及 `_make_moe`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +241/-119 (360 lines); hunks: -60,6 +60,7; -68,6 +69,7; symbols: __init__, _project_q_latent_gated, _k3_local_moe_blocks, _shard_k3_latent_projection
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` added +487/-0 (487 lines); hunks: -0,0 +1,487; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__
  - `test/runtime/test_kimi_k3_config.py` modified +7/-48 (55 lines); hunks: -257,9 +257,6 @@ def __init__(self, **kwargs):; -574,7 +571,10 @@ def test_shard_predicate_requires_a_divisible_multi_rank_nv...; symbols: __init__, test_shard_predicate_requires_a_divisible_multi_rank_nvidia_group, mapping_for, test_hybrid_moe_precomputes_routing_only_for_decode
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1 (2 lines); hunks: -110,7 +110,7 @@ def _make_moe(fork: _SpyFork) -> SimpleNamespace:; symbols: _make_moe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -60,6 +60,7 @@
+import torch.nn.functional as F
@@ -68,6 +69,7 @@
+from tokenspeed_kernel.ops.communication.flashinfer import get_flashinfer_moe_alltoall
@@ -84,10 +86,8 @@
-from tokenspeed_kernel.ops.moe.flashinfer.trtllm_mxfp4 import (
-    situ_moe_unavailable_reason,
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -0,0 +1,487 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_kimi_k3_config.py
@@ -257,9 +257,6 @@ def __init__(self, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +241/-119
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` added +487/-0; `test/runtime/test_kimi_k3_config.py` modified +7/-48; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/runtime/execution/test_breakable_cuda_graph.py`, `test/runtime/layers/test_latent_moe.py`, `test/runtime/layers/test_moe_expert.py`, `test/runtime/layers/test_moe_loader_ep.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1541 - perf(k3): implement iris barrier free lamport all reduce for small M

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1541
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `b8d84fcf1c7c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+859/-9，可读 patch 1367 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-0 (9 lines); hunks: -221,6 +221,13 @@ def prepare_k3_all_reduce_buffers(; -244,6 +251,7 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers，涉及 `prepare_k3_all_reduce_buffers`；`test/runtime/test_kimi_k3_comm_arming.py` modified +59/-1 (60 lines); hunks: -79,7 +79,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_group...; -101,6 +101,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_gro...; symbols: test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group，涉及 `test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-0 (9 lines); hunks: -221,6 +221,13 @@ def prepare_k3_all_reduce_buffers(; -244,6 +251,7 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +59/-1 (60 lines); hunks: -79,7 +79,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_group...; -101,6 +101,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_gro...; symbols: test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups, test_iris_preparation_handles_moe_only_group
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -221,6 +221,13 @@ def prepare_k3_all_reduce_buffers(
+    # The Lamport crossover was measured with attention TP8 and MoE TP8.
+    enable_lamport = (
+        groups_are_equal
+        and mapping.attn.tp_size == 8
+        and mapping.moe.tp_size == 8
+        and mapping.moe.ep_size == 1
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -79,7 +79,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_groups(monkeypatch):
-        moe=SimpleNamespace(tp_ep_size=8, tp_ep_group=group),
+        moe=SimpleNamespace(tp_size=8, ep_size=1, tp_ep_size=8, tp_ep_group=group),
@@ -101,6 +101,7 @@ def test_iris_preparation_uses_full_window_for_equal_tp8_groups(monkeypatch):
+        enable_lamport=True,
@@ -137,6 +138,7 @@ def test_iris_preparation_handles_distinct_groups(monkeypatch):
+            enable_lamport=False,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-0
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +59/-1
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `tokenspeed-kernel/test/amd/ops/test_iris_communication.py`, `tokenspeed-kernel/test/amd/ops/test_iris_lamport.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1545 - perf(kimi-k3): select Iris fused push AR+attnres+rmsnorm through M=16

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1545
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `102d4c14d1f8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+295/-29，可读 patch 440 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +37/-18 (55 lines); hunks: -534,6 +534,34 @@ def __init__(self, state: K3AttnCommState) -> None:; -621,16 +649,18 @@ def attn_reduce(; symbols: __init__, fused_attnres_reduce_available, attn_reduce，涉及 `__init__, fused_attnres_reduce_available, attn_reduce`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +28/-5 (33 lines); hunks: -2393,6 +2393,29 @@ def _fused_attnres_graph_available(; -2591,11 +2614,11 @@ def forward(; symbols: _fused_attnres_graph_available, forward，涉及 `_fused_attnres_graph_available, forward`；`test/runtime/test_kimi_k3_attn_res.py` modified +218/-3 (221 lines); hunks: -29,6 +29,7; -128,7 +129,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine, test_fused_attention_window_defers_attnres_combine，涉及 `test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine, test_fused_attention_window_defers_attnres_combine`；`test/runtime/test_kimi_k3_comm_arming.py` modified +1/-1 (2 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_caps_attnres_for_equal_tp8_groups，涉及 `test_arming_requires_fused_moe_ar, test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_caps_attnres_for_equal_tp8_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +37/-18 (55 lines); hunks: -534,6 +534,34 @@ def __init__(self, state: K3AttnCommState) -> None:; -621,16 +649,18 @@ def attn_reduce(; symbols: __init__, fused_attnres_reduce_available, attn_reduce
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +28/-5 (33 lines); hunks: -2393,6 +2393,29 @@ def _fused_attnres_graph_available(; -2591,11 +2614,11 @@ def forward(; symbols: _fused_attnres_graph_available, forward
  - `test/runtime/test_kimi_k3_attn_res.py` modified +218/-3 (221 lines); hunks: -29,6 +29,7; -128,7 +129,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_unsupported_iris_reduce_defers_attnres_combine, test_fused_attention_window_defers_attnres_combine
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +1/-1 (2 lines); hunks: -73,7 +73,7 @@ def test_arming_requires_fused_moe_ar():; symbols: test_arming_requires_fused_moe_ar, test_iris_preparation_uses_full_window_for_equal_tp8_groups, test_iris_preparation_caps_attnres_for_equal_tp8_groups
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -534,6 +534,34 @@ def __init__(self, state: K3AttnCommState) -> None:
+    def fused_attnres_reduce_available(
+        self,
+        partial: torch.Tensor,
+        residual: torch.Tensor,
+        combine: tuple,
+        score_weight: torch.Tensor | None,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2393,6 +2393,29 @@ def _fused_attnres_graph_available(
+        num_tokens = hidden_states.shape[0]
+        if (
+            not self.is_block_write_layer
+            and hidden_states.is_cuda
+            and self.prev_valid_blocks > 0
+            and self._mlp_wp is not None
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -29,6 +29,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +37/-18; `python/tokenspeed/runtime/models/kimi_k3.py` modified +28/-5
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +218/-3; `test/runtime/test_kimi_k3_comm_arming.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1634 - feat(kimi-k3): support Hopper PD with DeepEP and DSpark

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1634
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/kimi-k3-hopper-pd.md`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py` 等 12 个文件；关联提交 `f5b45743f06c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 89 个文件，+4254/-712，可读 patch 7073 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_deepep.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: KimiLinearMoEDeepEP, __init__, pack_input_projection_weights, forward，涉及 `KimiLinearMoEDeepEP, __init__, pack_input_projection_weights`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +152/-52 (204 lines); hunks: -227,35 +227,24 @@ class KimiLinearMLP(nn.Module):; -1428,13 +1417,10 @@ def __init__(; symbols: KimiLinearMLP, __init__, _reduce_shared，涉及 `KimiLinearMLP, __init__, _reduce_shared`；`python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +169/-21 (190 lines); hunks: -30,8 +30,9; -50,25 +51,44; symbols: _context_tap_owner_layer, K3DSparkAttention, _norm_with_allreduce, K3DSparkModel，涉及 `_context_tap_owner_layer, K3DSparkAttention, _norm_with_allreduce`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +6/-1 (7 lines); hunks: -319,7 +319,12 @@ def replay_kda(self) -> bool:; symbols: replay_kda, workspace_bytes，涉及 `replay_kda, workspace_bytes`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_deepep.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: KimiLinearMoEDeepEP, __init__, pack_input_projection_weights, forward
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +152/-52 (204 lines); hunks: -227,35 +227,24 @@ class KimiLinearMLP(nn.Module):; -1428,13 +1417,10 @@ def __init__(; symbols: KimiLinearMLP, __init__, _reduce_shared
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +169/-21 (190 lines); hunks: -30,8 +30,9; -50,25 +51,44; symbols: _context_tap_owner_layer, K3DSparkAttention, _norm_with_allreduce, K3DSparkModel
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +6/-1 (7 lines); hunks: -319,7 +319,12 @@ def replay_kda(self) -> bool:; symbols: replay_kda, workspace_bytes
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-2 (4 lines); hunks: -54,7 +54,7; -144,7 +144,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_deepep.py
@@ -0,0 +1,262 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -227,35 +227,24 @@ class KimiLinearMLP(nn.Module):
+    Unsharded callers use tp_size=1 and tp_group=None.
-        mapping: Mapping,
-        quant_config: QuantizationConfig | None = None,
-        prefix: str = "",
-        reduce_results: bool = True,
-        is_shared_expert: bool = False,
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -30,8 +30,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_deepep.py` added +262/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +152/-52; `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +169/-21; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +6/-1; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-2
  - docs: `docs/guides/kimi-k3-hopper-pd.md` added +321/-0
  - tests: `test/runtime/test_kimi_k3_deepep.py` added +173/-0; `test/runtime/test_kimi_k3_dspark_capture.py` modified +102/-0
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_cache_pd_executors.py`, `test/runtime/distributed/test_cache_pd_layerwise.py`, `test/runtime/distributed/test_cache_pd_manifest.py`, `test/runtime/distributed/test_pd_transfer_plan.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1635 - feat(kimi-k3): add NVFP4 MegaMoE and opt-in autotuning

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1635
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `b41ea7d762ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+18232/-98，可读 patch 13184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12 (45 lines); hunks: -1426,6 +1426,7 @@ def __init__(; -1437,6 +1438,18 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +79/-7 (86 lines); hunks: -61,8 +61,9 @@ def test_attn_dp_rejects_partial_world_layout_before_backend_s...; -73,11 +74,14 @@ def __init__(self, **kwargs):; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__，涉及 `test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts`；`test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml` added +72/-0 (72 lines); hunks: -0,0 +1,72；`test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +16/-7 (23 lines); hunks: -24,15 +24,24 @@ server:; -53,7 +62,7 @@ eval:。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12 (45 lines); hunks: -1426,6 +1426,7 @@ def __init__(; -1437,6 +1438,18 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +79/-7 (86 lines); hunks: -61,8 +61,9 @@ def test_attn_dp_rejects_partial_world_layout_before_backend_s...; -73,11 +74,14 @@ def __init__(self, **kwargs):; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__
  - `test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml` added +72/-0 (72 lines); hunks: -0,0 +1,72
  - `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +16/-7 (23 lines); hunks: -24,15 +24,24 @@ server:; -53,7 +62,7 @@ eval:
  - `test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -305,6 +305,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -328,6 +329,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent, test_the_shard_stays_off_the_plan_that_cannot_absorb_it
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1426,6 +1426,7 @@ def __init__(
+        moe_backend = get_moe_backend()
@@ -1437,6 +1438,18 @@ def __init__(
+        self.execution_plan = Kimi3MoEExecutionPlan.build(
+            mapping,
+            moe_backend,
+            alt_stream,
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -61,8 +61,9 @@ def test_attn_dp_rejects_partial_world_layout_before_backend_setup(
+@pytest.mark.parametrize("mega_moe", [False, True])
-    monkeypatch, backend: str, fabric_available: bool
+    monkeypatch, backend: str, fabric_available: bool, mega_moe: bool
@@ -73,11 +74,14 @@ def __init__(self, **kwargs):
-        kimi_k3, "get_moe_backend", lambda: SimpleNamespace(value="flashinfer_trtllm")
+        kimi_k3,
diff -- test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml
@@ -0,0 +1,72 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +79/-7; `test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml` added +72/-0; `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +16/-7; `test/runtime/test_kimi_k3_config.py` modified +8/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-nvfp4-dp16-four-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci_system/test_dispatch_workflows.py`, `test/ci_system/test_eval_configs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1638 - feat(kimi-k3): fuse sharded latent down proj with NVFP4 quantize

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1638
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `ffa16b13fae8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+802/-10，可读 patch 929 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-0 (12 lines); hunks: -1830,6 +1830,18 @@ def _latent_input_projections(; symbols: _latent_input_projections, process_weights_after_loading, _routed_experts，涉及 `_latent_input_projections, process_weights_after_loading, _routed_experts`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +61/-0 (61 lines); hunks: -184,5 +184,66 @@ def test_eager_serving_leaves_the_fork_disabled():; symbols: test_eager_serving_leaves_the_fork_disabled, test_moe_passes_projection_payload_to_experts, test_nvfp4_projection_setup_uses_processed_expert_scale, process_weights，涉及 `test_eager_serving_leaves_the_fork_disabled, test_moe_passes_projection_payload_to_experts, test_nvfp4_projection_setup_uses_processed_expert_scale`；`test/runtime/test_kimi_k3_config.py` modified +2/-2 (4 lines); hunks: -199,7 +199,7 @@ def __init__(self, *args, **kwargs):; -908,7 +908,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__, FakeSharedExperts，涉及 `__init__, FakeSharedExperts`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-0 (12 lines); hunks: -1830,6 +1830,18 @@ def _latent_input_projections(; symbols: _latent_input_projections, process_weights_after_loading, _routed_experts
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +61/-0 (61 lines); hunks: -184,5 +184,66 @@ def test_eager_serving_leaves_the_fork_disabled():; symbols: test_eager_serving_leaves_the_fork_disabled, test_moe_passes_projection_payload_to_experts, test_nvfp4_projection_setup_uses_processed_expert_scale, process_weights
  - `test/runtime/test_kimi_k3_config.py` modified +2/-2 (4 lines); hunks: -199,7 +199,7 @@ def __init__(self, *args, **kwargs):; -908,7 +908,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__, FakeSharedExperts
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1830,6 +1830,18 @@ def _latent_input_projections(
+    def process_weights_after_loading(self, module) -> None:
+        """Configure the latent projection from the processed expert input scale."""
+        if (
+            self.experts.plan["weight_dtype"] == "nvfp4"
+            and self.experts.plan["solution"] == "flashinfer_trtllm"
+        ):
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -184,5 +184,66 @@ def test_eager_serving_leaves_the_fork_disabled():
+@pytest.mark.parametrize("prequantized", [False, True])
+def test_moe_passes_projection_payload_to_experts(prequantized):
+    hidden = torch.zeros(8, 4)
+    payload = (
+        (torch.empty(8, 2, dtype=torch.uint8), torch.empty(8, 1))
+        if prequantized
diff -- test/runtime/test_kimi_k3_config.py
@@ -199,7 +199,7 @@ def __init__(self, *args, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-0
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +61/-0; `test/runtime/test_kimi_k3_config.py` modified +2/-2
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_down_op.py`, `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1684 - fix(ci): extend Kimi EAGLE3 AIME25 token budget

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1684
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml`；关联提交 `3456ff9f370d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+15/-3，可读 patch 52 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +4/-2 (6 lines); hunks: -15,12 +15,13 @@ install:; -44,6 +45,7 @@ eval:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +4/-2 (6 lines); hunks: -15,12 +15,13 @@ install:; -44,6 +45,7 @@ eval:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml
@@ -15,12 +15,13 @@ install:
+  # Leave 6 positions below the model's 262144 limit for EAGLE3 overlap overshoot.
-    --max-model-len 80000
+    --max-model-len 262138
@@ -44,6 +45,7 @@ eval:
+    --work-dir .ci-artifacts/published/evalscope-results
@@ -52,7 +54,7 @@ eval:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml` modified +4/-2
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/eval/kimi-k2.5-nvfp4-eagle3-evalscope-aime25.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1726 - ci: move GB300 Kimi K3 TP8 evaluations to nightly

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1726
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；关联提交 `ae04eca27d85`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-tp8-two-node-aime26-gb300-slurm；`test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -8,7 +8,7 @@ name: eval-kimi-k3-nvfp4-tp8-two-node-aime26-gb300-slurm。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-tp8-two-node-aime26-gb300-slurm
  - `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1 (2 lines); hunks: -8,7 +8,7 @@ name: eval-kimi-k3-nvfp4-tp8-two-node-aime26-gb300-slurm
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -3,7 +3,7 @@ name: eval-kimi-k3-mxfp4-tp8-two-node-aime26-gb300-slurm
-  - per-commit
+  - nightly
diff -- test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml
@@ -8,7 +8,7 @@ name: eval-kimi-k3-nvfp4-tp8-two-node-aime26-gb300-slurm
-  - per-commit
+  - nightly
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1; `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-mxfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`, `test/ci/eval/kimi-k3-nvfp4-tp8-two-node-evalscope-aime26-gb300-slurm.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1740 - ci: benchmark Kimi-K3 EAGLE3 with TP8 EP1 at 50K/500 C16

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1740
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`；关联提交 `fa9b11054dd5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+68/-42，可读 patch 200 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` renamed +36/-28 (64 lines); hunks: -1,8 +1,9; -16,8 +17,8 @@ env:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` renamed +36/-28 (64 lines); hunks: -1,8 +1,9; -16,8 +17,8 @@ env:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml
@@ -1,8 +1,9 @@
-# Kimi-K3 + EAGLE3 speculative decoding. Deliberately a separate job from
-# perf-kimi-k3-mxfp4-tp8ep8-random-4k-1k-mi35x, which tracks pure-target K3
-# performance and must stay speculator-free (Issue #879).
-name: perf-kimi-k3-eagle3-mxfp4-tp8ep8-random-4k-1k-mi35x
+# Kimi-K3 + EAGLE3 long-context throughput at the production-shaped batch.
+# TP8/EP1 reduces prefill latency enough to improve end-to-end latency at
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` renamed +36/-28
- 验证与风险: diff 自带测试面 `test/ci/README.md`, `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`, `test/ci_system/test_eval_configs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1725 - ci(amd-kernel): Add Kimi K3 MoE Kernel Benchmarks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1725
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json`；关联提交 `bf9c64054c8c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1480/-49，可读 patch 1701 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` added +487/-0 (487 lines); hunks: -0,0 +1,487。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` added +487/-0 (487 lines); hunks: -0,0 +1,487
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json
@@ -0,0 +1,487 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "kimi_k3_tp8",
+    "num_experts": 896
+  },
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` added +487/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_harness.py`, `tokenspeed-kernel/test/test_benchmark_moe_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1807 - ci(amd-kernel): Add Kimi K3 MLA Kernel Benchmarks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1807
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json`；关联提交 `8bb4a47a2d66`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+1396/-1，可读 patch 1421 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` added +306/-0 (306 lines); hunks: -0,0 +1,306。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` added +306/-0 (306 lines); hunks: -0,0 +1,306
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json
@@ -0,0 +1,306 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "kimi_k3_tp8",
+    "local_heads": 12,
+    "q_lora_rank": 1536,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` added +306/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_mla_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1795 - perf(kimi3): split-K gfx1250 decode GEMMs and widen AttnRes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1795
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；关联提交 `c7d10753490b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+493/-60，可读 patch 727 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +60/-1 (61 lines); hunks: -24,7 +24,7; -537,3 +537,62 @@ def test_kimi_topk_prefill_ties_choose_smaller_expert_id()...; symbols: test_kimi_topk_prefill_ties_choose_smaller_expert_id, test_attn_res_warmed_launch_variants_reuse_compilation, project，涉及 `test_kimi_topk_prefill_ties_choose_smaller_expert_id, test_attn_res_warmed_launch_variants_reuse_compilation, project`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/mm.py` modified +233/-38 (271 lines); hunks: -52,7 +52,26 @@ def use_gluon_largem_gfx1250(m: int, k: int, n: int) -> bool:; -63,24 +82,28 @@ def _wmma_tdm_dense_m16_kernel(; symbols: use_gluon_largem_gfx1250, _wmma_tdm_dense_m16_launch_metadata, _wmma_tdm_dense_m16_kernel，涉及 `use_gluon_largem_gfx1250, _wmma_tdm_dense_m16_launch_metadata, _wmma_tdm_dense_m16_kernel`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +43/-0 (43 lines); hunks: -138,6 +138,49 @@ one-wave direct path when extra partitions or fusion do not...；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/kda/attn_res.py` modified +23/-15 (38 lines); hunks: -225,8 +225,29 @@ def attn_res_rmsnorm_gfx1250(; -235,20 +256,7 @@ def attn_res_rmsnorm_gfx1250(; symbols: attn_res_rmsnorm_gfx1250，涉及 `attn_res_rmsnorm_gfx1250`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +60/-1 (61 lines); hunks: -24,7 +24,7; -537,3 +537,62 @@ def test_kimi_topk_prefill_ties_choose_smaller_expert_id()...; symbols: test_kimi_topk_prefill_ties_choose_smaller_expert_id, test_attn_res_warmed_launch_variants_reuse_compilation, project
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/mm.py` modified +233/-38 (271 lines); hunks: -52,7 +52,26 @@ def use_gluon_largem_gfx1250(m: int, k: int, n: int) -> bool:; -63,24 +82,28 @@ def _wmma_tdm_dense_m16_kernel(; symbols: use_gluon_largem_gfx1250, _wmma_tdm_dense_m16_launch_metadata, _wmma_tdm_dense_m16_kernel
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +43/-0 (43 lines); hunks: -138,6 +138,49 @@ one-wave direct path when extra partitions or fusion do not...
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/kda/attn_res.py` modified +23/-15 (38 lines); hunks: -225,8 +225,29 @@ def attn_res_rmsnorm_gfx1250(; -235,20 +256,7 @@ def attn_res_rmsnorm_gfx1250(; symbols: attn_res_rmsnorm_gfx1250
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` modified +8/-2 (10 lines); hunks: -497,9 +497,15 @@ def select_for_layout(; symbols: select_for_layout
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py
@@ -24,7 +24,7 @@
-from utils import is_cdna4, is_cdna5
+from utils import assert_no_triton_compile, is_cdna4, is_cdna5
@@ -537,3 +537,62 @@ def test_kimi_topk_prefill_ties_choose_smaller_expert_id() -> None:
+@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 launch variants")
+def test_attn_res_warmed_launch_variants_reuse_compilation():
+    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.attn_res import (
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/mm.py
@@ -52,7 +52,26 @@ def use_gluon_largem_gfx1250(m: int, k: int, n: int) -> bool:
-@gluon.jit
+def _wmma_tdm_dense_m16_launch_metadata(grid, kernel, args):
+    """Report dense WMMA work and BF16 or split-K FP32 partial traffic."""
+    m = args["ACTUAL_M"]
+    n = grid[0] * args["BLOCK_N"]
+    k = args["K"]
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md
@@ -138,6 +138,49 @@ one-wave direct path when extra partitions or fusion do not pay for their
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +60/-1
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/gemm/fp16/mm.py` modified +233/-38; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +43/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/kda/attn_res.py` modified +23/-15; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` modified +8/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton_gemv.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml`, `tokenspeed-kernel/test/amd/ops/test_dense_bf16_gfx1250.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1768 - refactor(kimi3): select packed sigmoid top-k from the registry

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1768
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/layers/test_kimi_moe_topk_gfx950.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py`, `tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py`；关联提交 `066edafac9e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+388/-125，可读 patch 701 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/layers/test_kimi_moe_topk_gfx950.py` modified +30/-11 (41 lines); hunks: -1,17 +1,31; -33,10 +47,11 @@ def _make_topk(correction_bias: torch.Tensor):; symbols: _make_topk, test_generic_topk_uses_k3_decode_or_small_m_gluon_route, test_generic_topk_uses_k3_decode_or_prefill_gluon_route, spy_route，涉及 `_make_topk, test_generic_topk_uses_k3_decode_or_small_m_gluon_route, test_generic_topk_uses_k3_decode_or_prefill_gluon_route`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +218/-1 (219 lines); hunks: -6,7 +6,15; -186,4 +194,213 @@ def kimi3_sigmoid_bias_topk(; symbols: kimi3_sigmoid_bias_topk, _invoke_packed, triton_kimi3_packed_sigmoid_bias_topk_nvidia, triton_kimi3_packed_sigmoid_bias_topk_nvidia_mapped，涉及 `kimi3_sigmoid_bias_topk, _invoke_packed, triton_kimi3_packed_sigmoid_bias_topk_nvidia`；`tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py` modified +108/-7 (115 lines); hunks: -50,6 +50,9; -115,13 +118,13 @@ def test_dispatcher_sends_a_verify_window_to_the_packed_ke...; symbols: test_dispatcher_sends_a_verify_window_to_the_packed_kernel, spy, test_dispatcher_hands_rows_past_the_cap_to_the_grouped_kernel, grouped_spy，涉及 `test_dispatcher_sends_a_verify_window_to_the_packed_kernel, spy, test_dispatcher_hands_rows_past_the_cap_to_the_grouped_kernel`；`tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +0/-49 (49 lines); hunks: -33,55 +33,6 @@ def _sigmoid_topk(; symbols: _sigmoid_topk, test_kimi3_sigmoid_bias_topk_is_exact_and_captures，涉及 `_sigmoid_topk, test_kimi3_sigmoid_bias_topk_is_exact_and_captures`。
- 代码 diff 细节:
  - `test/runtime/layers/test_kimi_moe_topk_gfx950.py` modified +30/-11 (41 lines); hunks: -1,17 +1,31; -33,10 +47,11 @@ def _make_topk(correction_bias: torch.Tensor):; symbols: _make_topk, test_generic_topk_uses_k3_decode_or_small_m_gluon_route, test_generic_topk_uses_k3_decode_or_prefill_gluon_route, spy_route
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +218/-1 (219 lines); hunks: -6,7 +6,15; -186,4 +194,213 @@ def kimi3_sigmoid_bias_topk(; symbols: kimi3_sigmoid_bias_topk, _invoke_packed, triton_kimi3_packed_sigmoid_bias_topk_nvidia, triton_kimi3_packed_sigmoid_bias_topk_nvidia_mapped
  - `tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py` modified +108/-7 (115 lines); hunks: -50,6 +50,9; -115,13 +118,13 @@ def test_dispatcher_sends_a_verify_window_to_the_packed_ke...; symbols: test_dispatcher_sends_a_verify_window_to_the_packed_kernel, spy, test_dispatcher_hands_rows_past_the_cap_to_the_grouped_kernel, grouped_spy
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +0/-49 (49 lines); hunks: -33,55 +33,6 @@ def _sigmoid_topk(; symbols: _sigmoid_topk, test_kimi3_sigmoid_bias_topk_is_exact_and_captures
- 关键代码摘录:

```diff
diff -- test/runtime/layers/test_kimi_moe_topk_gfx950.py
@@ -1,17 +1,31 @@
-"""Generic TopK's gfx950 E896/top-k16 decode routing integration."""
+"""Generic TopK's gfx950 E896/top-k16 decode and batched routing integration."""
+import os
+import sys
-if not current_platform().is_cdna4:
-    pytest.skip("AMD CDNA4 is required for Kimi routing tests", allow_module_level=True)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py
@@ -6,7 +6,15 @@
-from tokenspeed_kernel.platform import Platform, current_platform
+from tokenspeed_kernel.platform import (
+    ArchVersion,
+    CapabilityRequirement,
+    Platform,
+    current_platform,
diff -- tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py
@@ -50,6 +50,9 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/layers/test_kimi_moe_topk_gfx950.py` modified +30/-11; `tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py` modified +108/-7; `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +0/-49
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/kimi3_sigmoid_topk.py` modified +218/-1
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_kimi_moe_topk_gfx950.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py`, `tokenspeed-kernel/test/nvidia/ops/test_kimi3_sigmoid_topk_multitoken.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1828 - ci(amd-kernel): Add Kimi K3 a16w16 GEMM benchmark cases

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1828
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`；关联提交 `94c9aa9907d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+329/-45，可读 patch 485 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` added +34/-0 (34 lines); hunks: -0,0 +1,34。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` added +34/-0 (34 lines); hunks: -0,0 +1,34
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json
@@ -0,0 +1,34 @@
+{
+  "schema_version": 1,
+  "cases": [
+    {
+      "id": "kimi_k3.gemm.mm/gluon_mm_a16w16_prefill_gfx950/tp8-kv_b-n3072-k512-bfloat16",
+      "comparison_epoch": 1,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` added +34/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/amd/ops/gemm/test_gluon_a16w16_gfx950.py`, `tokenspeed-kernel/test/test_benchmark_gemm_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1796 - perf(kimi3): skip the C16 MoE cat on gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1796
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `a6962f516f26`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+302/-8，可读 patch 430 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-0 (54 lines); hunks: -67,6 +67,7; -722,6 +723,50 @@ def _tail_finalize_top_k(; symbols: _tail_finalize_top_k, _packed_moe_join_lane, _acquire_symm_join_outputs, plan，涉及 `_tail_finalize_top_k, _packed_moe_join_lane, _acquire_symm_join_outputs`；`tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py` modified +60/-0 (60 lines); hunks: -2,6 +2,8; -452,3 +454,61 @@ def test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches(...; symbols: test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches, test_kimi3_shared_down_strided_output_contract, test_kimi3_shared_down_strided_inputs_use_torch，涉及 `test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches, test_kimi3_shared_down_strided_output_contract, test_kimi3_shared_down_strided_inputs_use_torch`；`tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +54/-0 (54 lines); hunks: -5,6 +5,7; -162,3 +163,56 @@ def test_kimi3_mla_projection_preserves_non_cdna_prefill_sc...; symbols: test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule, test_kimi3_shared_down_preserves_strided_cpu_output, test_kimi3_shared_down_rejects_unsupported_strided_selector, test_kimi3_shared_down_validates_strided_output，涉及 `test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule, test_kimi3_shared_down_preserves_strided_cpu_output, test_kimi3_shared_down_rejects_unsupported_strided_selector`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-4 (50 lines); hunks: -22,12 +22,16; -980,25 +984,63 @@ def kimi3_shared_down_projection(; symbols: use_gluon_largem_gfx1250, use_gluon_wmma_dense_gfx1250, kimi3_shared_down_projection，涉及 `use_gluon_largem_gfx1250, use_gluon_wmma_dense_gfx1250, kimi3_shared_down_projection`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-0 (54 lines); hunks: -67,6 +67,7; -722,6 +723,50 @@ def _tail_finalize_top_k(; symbols: _tail_finalize_top_k, _packed_moe_join_lane, _acquire_symm_join_outputs, plan
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py` modified +60/-0 (60 lines); hunks: -2,6 +2,8; -452,3 +454,61 @@ def test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches(...; symbols: test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches, test_kimi3_shared_down_strided_output_contract, test_kimi3_shared_down_strided_inputs_use_torch
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +54/-0 (54 lines); hunks: -5,6 +5,7; -162,3 +163,56 @@ def test_kimi3_mla_projection_preserves_non_cdna_prefill_sc...; symbols: test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule, test_kimi3_shared_down_preserves_strided_cpu_output, test_kimi3_shared_down_rejects_unsupported_strided_selector, test_kimi3_shared_down_validates_strided_output
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-4 (50 lines); hunks: -22,12 +22,16; -980,25 +984,63 @@ def kimi3_shared_down_projection(; symbols: use_gluon_largem_gfx1250, use_gluon_wmma_dense_gfx1250, kimi3_shared_down_projection
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -67,6 +67,7 @@
+    COMM_ONESHOT_MAX_BYTES,
@@ -722,6 +723,50 @@ def _tail_finalize_top_k(
+# One buffer per (rows, width, dtype, device). A captured graph holds the
+# pointer, so a later token count must not replace an earlier buffer.
+_PACKED_MOE_JOIN_LANES: dict[tuple, torch.Tensor] = {}
+# Matches the CDNA5 dense WMMA row ceiling. Past this the shared down
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py
@@ -2,6 +2,8 @@
+from unittest import mock
@@ -452,3 +454,61 @@ def test_kimi3_gfx1250_large_m_linear_o_proj_shape_matches() -> None:
+@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
+@pytest.mark.parametrize("solution", ["auto", "torch"])
+@pytest.mark.parametrize("rows,width", [(2, 64), (17, 16)])
+def test_kimi3_shared_down_strided_output_contract(
diff -- tokenspeed-kernel/test/test_kimi_prefill_ops.py
@@ -5,6 +5,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +46/-4
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py` modified +60/-0; `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +54/-0
- 验证与风险: diff 自带测试面 `test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml`, `test/runtime/layers/test_latent_moe.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx1250.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1855 - feat(amd): Add K3 support in Gluon MegaMoE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1855
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py`；关联提交 `67aff9941611`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+355/-63，可读 patch 776 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-5 (22 lines); hunks: -1491,11 +1491,17 @@ def __init__(; -1586,9 +1592,15 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +47/-0 (47 lines); hunks: -33,6 +33,53 @@ def _sigmoid_topk(; symbols: _sigmoid_topk, test_kimi3_sigmoid_bias_topk_matches_torch_and_captures，涉及 `_sigmoid_topk, test_kimi3_sigmoid_bias_topk_matches_torch_and_captures`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +25/-11 (36 lines); hunks: -37,7 +37,7; -66,24 +66,34 @@ def test_attn_dp_rejects_partial_world_layout_before_backend...; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__，涉及 `test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-5 (22 lines); hunks: -1491,11 +1491,17 @@ def __init__(; -1586,9 +1592,15 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +47/-0 (47 lines); hunks: -33,6 +33,53 @@ def _sigmoid_topk(; symbols: _sigmoid_topk, test_kimi3_sigmoid_bias_topk_matches_torch_and_captures
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +25/-11 (36 lines); hunks: -37,7 +37,7; -66,24 +66,34 @@ def test_attn_dp_rejects_partial_world_layout_before_backend...; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, Experts, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1491,11 +1491,17 @@ def __init__(
+        fused_all2all_backend = (
+            All2AllBackend.GLUON_PETIT
+            if moe_backend.is_gluon_petit()
+            else All2AllBackend.NONE
+        )
-            mapping.attn.dp_size <= 1 or all2all_backend is not All2AllBackend.NONE
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py
@@ -33,6 +33,53 @@ def _sigmoid_topk(
+@pytest.mark.skipif(not is_cdna4(), reason="gfx950 decode routing is CDNA4")
+@pytest.mark.parametrize("rows", [1, 8, 16, 32, 64, 128, 256, 512, 1024])
+@pytest.mark.parametrize("normalize", [False, True])
+@pytest.mark.parametrize("scale", [1.0, 2.5])
+def test_kimi3_sigmoid_bias_topk_matches_torch_and_captures(
+    rows: int,
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -37,7 +37,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +17/-5
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_sigmoid_topk_amd.py` modified +47/-0; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +25/-11
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_gluon_petit_backend.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1771 - perf(kimi-k3): split post moe all reduce in prefill and shard the moe tail

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1771
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `f46a87e4ce70`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1248/-65，可读 patch 2053 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +49/-4 (53 lines); hunks: -116,6 +116,7; -1445,6 +1446,7 @@ def _attnres_scratch(; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers，涉及 `_attnres_scratch, prepare_k3_all_reduce_buffers`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +194/-0 (194 lines); hunks: -239,5 +239,199 @@ def process_weights(module):; symbols: process_weights, _make_amd_moe, test_row_sharded_moe_tail_selection_and_fallback, run_tail，涉及 `process_weights, _make_amd_moe, test_row_sharded_moe_tail_selection_and_fallback`；`test/runtime/test_kimi_k3_comm_arming.py` modified +20/-4 (24 lines); hunks: -48,11 +48,19; -68,15 +76,16 @@ def test_iris_preparation_caps_attnres_for_equal_tp8_groups(...; symbols: test_iris_preparation_caps_attnres_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups，涉及 `test_iris_preparation_caps_attnres_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups`；`test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +2/-0 (2 lines); hunks: -15,6 +15,8 @@ env:。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +49/-4 (53 lines); hunks: -116,6 +116,7; -1445,6 +1446,7 @@ def _attnres_scratch(; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +194/-0 (194 lines); hunks: -239,5 +239,199 @@ def process_weights(module):; symbols: process_weights, _make_amd_moe, test_row_sharded_moe_tail_selection_and_fallback, run_tail
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +20/-4 (24 lines); hunks: -48,11 +48,19; -68,15 +76,16 @@ def test_iris_preparation_caps_attnres_for_equal_tp8_groups(...; symbols: test_iris_preparation_caps_attnres_for_equal_tp8_groups, test_iris_preparation_handles_distinct_groups
  - `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +2/-0 (2 lines); hunks: -15,6 +15,8 @@ env:
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -116,6 +116,7 @@
+    _get_process_group,
@@ -1445,6 +1446,7 @@ def _attnres_scratch(
+_IRIS_MOE_ROW_SHARD_MIN_TOKENS = 40
@@ -1472,12 +1474,13 @@ def prepare_k3_all_reduce_buffers(
-    enable_lamport = (
+    tp8_moe = (
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -239,5 +239,199 @@ def process_weights(module):
+def _make_amd_moe(fork, *, routed, shared, projection, norm, mapping):
+    moe = _make_moe(fork, num_tokens=routed.shape[0])
+    moe.mapping = mapping
+    moe.execution_plan = SimpleNamespace(use_native=True)
+    moe.comm = None
+    moe.routed_hidden = routed.shape[1]
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -48,11 +48,19 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +49/-4
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +194/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +20/-4; `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +2/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1845 - refactor(kimi-k3): refactor and optimize latent MoE tail

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1845
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_config.py` 等 7 个文件；关联提交 `2a8dbc6b4c80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+3330/-3474，可读 patch 7810 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +225/-1052 (1277 lines); hunks: -18,76 +18,52; -105,225 +81,52 @@ def attn_ar_eligible(; symbols: attn_ar_eligible, K3MoETailTier, select_k3_moe_tail_tier, prepare_k3_all_reduce_buffers，涉及 `attn_ar_eligible, K3MoETailTier, select_k3_moe_tail_tier`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +254/-114 (368 lines); hunks: -70,6 +70,7; -97,8 +98,12; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers, _amd_moe_join_lane, KimiLinearMoE，涉及 `_attnres_scratch, prepare_k3_all_reduce_buffers, _amd_moe_join_lane`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +82/-88 (170 lines); hunks: -18,35 +18,17; -67,50 +49,69 @@ class _SpyFork:; symbols: _SpyFork, __init__, scope, branch，涉及 `_SpyFork, __init__, scope`；`test/runtime/test_kimi_k3_comm_arming.py` modified +61/-105 (166 lines); hunks: -18,15 +18,7; -51,30 +43,13; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_caps_attnres_for_equal_tp8_groups，涉及 `test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_caps_attnres_for_equal_tp8_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +225/-1052 (1277 lines); hunks: -18,76 +18,52; -105,225 +81,52 @@ def attn_ar_eligible(; symbols: attn_ar_eligible, K3MoETailTier, select_k3_moe_tail_tier, prepare_k3_all_reduce_buffers
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +254/-114 (368 lines); hunks: -70,6 +70,7; -97,8 +98,12; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers, _amd_moe_join_lane, KimiLinearMoE
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +82/-88 (170 lines); hunks: -18,35 +18,17; -67,50 +49,69 @@ class _SpyFork:; symbols: _SpyFork, __init__, scope, branch
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +61/-105 (166 lines); hunks: -18,15 +18,7; -51,30 +43,13; symbols: test_arming_requires_experts_capability_bit, test_arming_requires_fused_moe_ar, test_iris_preparation_caps_attnres_for_equal_tp8_groups
  - `test/runtime/test_kimi_k3_attn_res.py` modified +21/-27 (48 lines); hunks: -83,15 +83,13 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; -135,15 +133,13 @@ def test_fused_attention_window_defers_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_fused_attention_window_defers_attnres_combine, test_fused_attention_reduce_window
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -18,76 +18,52 @@
-"""Kimi-K3 communication layer: capability negotiation and fused-reduction
-routing for the sites where K3's AttnRes/latent-lane semantics bypass the
-generic ``CommManager`` (decision D4).
+"""Kimi-K3 communication routing and collective workspace ownership.
-Layering: this module owns *which backend runs where* (votes, workspace
-lifecycle, M-window routing); the kernels themselves stay behind
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -70,6 +70,7 @@
+from tokenspeed_kernel.ops.communication import allreduce_fusion_lane
@@ -97,8 +98,12 @@
+    COMM_ONESHOT_MAX_BYTES,
+    acquire_all_reduce_outputs,
+    can_acquire_all_reduce_outputs,
+    prepare_all_reduce_buffers,
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -18,35 +18,17 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +225/-1052; `python/tokenspeed/runtime/models/kimi_k3.py` modified +254/-114
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +82/-88; `test/runtime/test_kimi_k3_comm_arming.py` modified +61/-105; `test/runtime/test_kimi_k3_attn_res.py` modified +21/-27; `test/runtime/test_kimi_k3_config.py` modified +5/-7; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-4
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_latent_moe.py`, `test/runtime/test_k3_moe_tail_equivalence.py`, `test/runtime/test_k3_moe_tail_tier.py`, `test/runtime/test_kimi_k3_attn_res.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1884 - ci(amd-kernel): Add Kimi K3 KDA prefill benchmark cases

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1884
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json`；关联提交 `0fbc6fa9e38e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+140/-35，可读 patch 281 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` added +74/-0 (74 lines); hunks: -0,0 +1,74。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` added +74/-0 (74 lines); hunks: -0,0 +1,74
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json
@@ -0,0 +1,74 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "kimi_k3_tp8",
+    "heads": 12,
+    "key_dim": 128,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` added +74/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_kda_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1790 - perf(kimi-k3): shard prefill attention reduction and attnres

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1790
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` 等 11 个文件；关联提交 `9e003aebfaba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+2064/-130，可读 patch 2802 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +105/-0 (105 lines); hunks: -54,7 +54,9; -65,6 +67,10; symbols: __init__, acquire_prefill_projection_output, prefill_reduce_for_attnres, prefill_mix_for_moe，涉及 `__init__, acquire_prefill_projection_output, prefill_reduce_for_attnres`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +88/-16 (104 lines); hunks: -80,6 +80,7; -613,6 +614,8 @@ def forward(; symbols: forward, _forward_amd，涉及 `forward, _forward_amd`；`python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +4/-0 (4 lines); hunks: -190,7 +190,11 @@ def forward(; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0 (1 lines); hunks: -214,6 +214,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +105/-0 (105 lines); hunks: -54,7 +54,9; -65,6 +67,10; symbols: __init__, acquire_prefill_projection_output, prefill_reduce_for_attnres, prefill_mix_for_moe
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +88/-16 (104 lines); hunks: -80,6 +80,7; -613,6 +614,8 @@ def forward(; symbols: forward, _forward_amd
  - `python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +4/-0 (4 lines); hunks: -190,7 +190,11 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0 (1 lines); hunks: -214,6 +214,7 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +133/-2 (135 lines); hunks: -154,6 +154,7 @@ def _run(*, graph_phase: bool, capture_mode: bool, num_token...; -205,6 +206,7 @@ def test_moe_passes_projection_payload_to_experts(prequantiz...; symbols: _run, test_moe_passes_projection_payload_to_experts, reduce_partials, test_row_sharded_moe_tail_skips_iris_import_on_other_platform
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -54,7 +54,9 @@
+    acquire_all_reduce_outputs,
+    can_acquire_all_reduce_outputs,
@@ -65,6 +67,10 @@
+_IRIS_MAX_TOKENS = 8192
+_IRIS_ATTN_PRODUCER_DIRECT_MIN_TOKENS = 16
+_IRIS_ATTN_SHARDED_PREFIX_MIN_TOKENS = 56
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -80,6 +80,7 @@
+    mm,
@@ -613,6 +614,8 @@ def forward(
+        *,
+        projection_out: torch.Tensor | None,
@@ -651,6 +654,9 @@ def forward(
+        if projection_out is not None:
diff -- python/tokenspeed/runtime/models/kimi_k3_deepep.py
@@ -190,7 +190,11 @@ def forward(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +105/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +88/-16; `python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +4/-0; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +1/-0
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +133/-2; `test/runtime/test_kimi_k3_comm_arming.py` modified +131/-0; `test/runtime/test_kimi_k3_attn_res.py` modified +99/-6; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +8/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/runtime/distributed/test_auto_backend.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1853 - feat(DCP): Add Kimi K3 DCP support to the CuTe MLA backend

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1853
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh`, `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_kimi_k3_cudagraph.py` 等 6 个文件；关联提交 `5905f205c30e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+2187/-104，可读 patch 3345 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh` added +33/-0 (33 lines); hunks: -0,0 +1,33；`test/runtime/test_kimi_k3_mla.py` modified +88/-23 (111 lines); hunks: -34,6 +34,9; -222,8 +225,15 @@ def test_pool_write_location_oracle_page_id_times_p_plus_of...; symbols: test_pool_write_location_oracle_page_id_times_p_plus_offset, cache_dtype, cuda_env，涉及 `test_pool_write_location_oracle_page_id_times_p_plus_offset, cache_dtype, cuda_env`；`test/runtime/test_kimi_k3_cudagraph.py` modified +9/-8 (17 lines); hunks: -63,6 +63,8 @@ def _bare_mla_backend(; -342,10 +344,8 @@ def test_block_decode_stays_off_for_target_and_single_token...; symbols: _bare_mla_backend, test_block_decode_stays_off_for_target_and_single_token_drafts, test_block_decode_hands_the_kernel_one_query_per_block_row, test_block_decode_hands_the_kernel_a_noncausal_query_block，涉及 `_bare_mla_backend, test_block_decode_stays_off_for_target_and_single_token_drafts, test_block_decode_hands_the_kernel_one_query_per_block_row`；`test/runtime/test_kimi_k3_cache_spec.py` modified +15/-0 (15 lines); hunks: -134,9 +134,13 @@ def test_bf16_mla_cache_reuses_the_same_packing_rule() -> N...; -148,6 +152,17 @@ def test_speculative_verify_workspace_is_reserved_outside_t...; symbols: test_bf16_mla_cache_reuses_the_same_packing_rule, test_speculative_verify_workspace_is_reserved_outside_the_arena，涉及 `test_bf16_mla_cache_reuses_the_same_packing_rule, test_speculative_verify_workspace_is_reserved_outside_the_arena`。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh` added +33/-0 (33 lines); hunks: -0,0 +1,33
  - `test/runtime/test_kimi_k3_mla.py` modified +88/-23 (111 lines); hunks: -34,6 +34,9; -222,8 +225,15 @@ def test_pool_write_location_oracle_page_id_times_p_plus_of...; symbols: test_pool_write_location_oracle_page_id_times_p_plus_offset, cache_dtype, cuda_env
  - `test/runtime/test_kimi_k3_cudagraph.py` modified +9/-8 (17 lines); hunks: -63,6 +63,8 @@ def _bare_mla_backend(; -342,10 +344,8 @@ def test_block_decode_stays_off_for_target_and_single_token...; symbols: _bare_mla_backend, test_block_decode_stays_off_for_target_and_single_token_drafts, test_block_decode_hands_the_kernel_one_query_per_block_row, test_block_decode_hands_the_kernel_a_noncausal_query_block
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +15/-0 (15 lines); hunks: -134,9 +134,13 @@ def test_bf16_mla_cache_reuses_the_same_packing_rule() -> N...; -148,6 +152,17 @@ def test_speculative_verify_workspace_is_reserved_outside_t...; symbols: test_bf16_mla_cache_reuses_the_same_packing_rule, test_speculative_verify_workspace_is_reserved_outside_the_arena
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +1/-0 (1 lines); hunks: -23,6 +23,7 @@ pip install "evalscope[perf] @ git+https://github.com/modelsco...
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh
@@ -0,0 +1,33 @@
+#!/usr/bin/bash
+set -euo pipefail
+# DCP requires KVStore disabled; disable it in the DCP1 baseline too when
+# comparing DCP overhead.
+exec ts serve \
+    --model nvidia/Kimi-K3-NVFP4 \
diff -- test/runtime/test_kimi_k3_mla.py
@@ -34,6 +34,9 @@
+from test.runtime.conftest import (
+    kimi_tp8_layout,
+)
@@ -222,8 +225,15 @@ def test_pool_write_location_oracle_page_id_times_p_plus_offset() -> None:
+@pytest.fixture(
+    scope="module", params=[torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"]
diff -- test/runtime/test_kimi_k3_cudagraph.py
@@ -63,6 +63,8 @@ def _bare_mla_backend(
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh` added +33/-0; `test/runtime/test_kimi_k3_mla.py` modified +88/-23; `test/runtime/test_kimi_k3_cudagraph.py` modified +9/-8; `test/runtime/test_kimi_k3_cache_spec.py` modified +15/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +1/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/tokenspeed_mla.py` modified +212/-15; `python/tokenspeed/runtime/layers/attention/dcp/metadata.py` modified +54/-0
- 验证与风险: diff 自带测试面 `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_dcp4_moe_tp8.sh`, `test/runtime/distributed/run_cutedsl_mla_dcp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1898 - feat(amd): serve AMD Quark MXFP4 Kimi K3 with per-layer FP8 attention

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1898
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`；关联提交 `22251686ff26`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+709/-46，可读 patch 1104 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +99/-14 (113 lines); hunks: -56,6 +56,7; -114,6 +115,7; symbols: _situ_betas, _dense_mlp_quant_config, KimiKDAMergedProj, __init__，涉及 `_situ_betas, _dense_mlp_quant_config, KimiKDAMergedProj`；`test/runtime/test_kimi_k3_attn_res.py` modified +8/-1 (9 lines); hunks: -1056,6 +1056,7 @@ def test_loader_layout_and_forward_parity(self):; -1088,7 +1089,13 @@ def ref(w, rows, rk=rank):; symbols: test_loader_layout_and_forward_parity, ref, test_decode_single_row_slice_is_zero_copy，涉及 `test_loader_layout_and_forward_parity, ref, test_decode_single_row_slice_is_zero_copy`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +99/-14 (113 lines); hunks: -56,6 +56,7; -114,6 +115,7; symbols: _situ_betas, _dense_mlp_quant_config, KimiKDAMergedProj, __init__
  - `test/runtime/test_kimi_k3_attn_res.py` modified +8/-1 (9 lines); hunks: -1056,6 +1056,7 @@ def test_loader_layout_and_forward_parity(self):; -1088,7 +1089,13 @@ def ref(w, rows, rk=rank):; symbols: test_loader_layout_and_forward_parity, ref, test_decode_single_row_slice_is_zero_copy
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -56,6 +56,7 @@
+import re
@@ -114,6 +115,7 @@
+from tokenspeed.runtime.layers.dense.w8a8_fp8 import w8a8_fp8_per_channel_mm
@@ -151,6 +153,10 @@
+from tokenspeed.runtime.layers.quantization.mxfp4 import (
+    Mxfp4Config,
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -1056,6 +1056,7 @@ def test_loader_layout_and_forward_parity(self):
+                fp8_channel_quant=False,
@@ -1088,7 +1089,13 @@ def ref(w, rows, rk=rank):
-            hidden_size=8, proj=8, num_heads=2, head_dim=4, tp_rank=0, tp_size=1
+            hidden_size=8,
+            proj=8,
+            num_heads=2,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +99/-14
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +8/-1
- 验证与风险: diff 自带测试面 `test/runtime/test_kda_fp8_w8a8.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_mxfp4_config.py`, `tokenspeed-kernel/test/ops/test_gemm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1912 - Fix KimiLinearMoE native layer state for attention DP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1912
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `8bf3ef59b6de`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-1，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-0 (2 lines); hunks: -1606,6 +1606,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-1 (2 lines); hunks: -190,7 +190,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-0 (2 lines); hunks: -1606,6 +1606,8 @@ def __init__(; symbols: __init__
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-1 (2 lines); hunks: -190,7 +190,7 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1606,6 +1606,8 @@ def __init__(
+        # Decoder layers inspect this even when attention DP skips native setup.
+        self.native_latent_moe: LatentMoELayer | None = None
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -190,7 +190,7 @@ def __init__(self, **kwargs):
-    assert not hasattr(layer, "native_latent_moe")
+    assert layer.native_latent_moe is None
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-0
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_moe_attn_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1913 - feat(gemm): add Gluon gfx950 decode GEMM for Kimi K3

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1913
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`；关联提交 `932e1866b160`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+670/-44，可读 patch 997 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +69/-0 (69 lines); hunks: -102,6 +102,75；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +42/-9 (51 lines); hunks: -58,6 +58,16 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> b...; -94,10 +104,6 @@ def _use_gluon_mediumm(m: int, k: int, n: int) -> bool:; symbols: use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, _use_gluon_mediumm, _use_gluon_smallm，涉及 `use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, _use_gluon_mediumm`；`tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +24/-15 (39 lines); hunks: -5,11 +5,8; -89,19 +86,29 @@ def test_kimi3_latent_projection_dispatch_boundaries(; symbols: test_kimi3_latent_projection_dispatch_boundaries, test_kimi3_latent_projection_smallm_dispatch, test_decode_gemm_routes_measured_k3_shapes, test_kimi3_router_projection_dispatches_all_token_counts，涉及 `test_kimi3_latent_projection_dispatch_boundaries, test_kimi3_latent_projection_smallm_dispatch, test_decode_gemm_routes_measured_k3_shapes`。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +69/-0 (69 lines); hunks: -102,6 +102,75
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +42/-9 (51 lines); hunks: -58,6 +58,16 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> b...; -94,10 +104,6 @@ def _use_gluon_mediumm(m: int, k: int, n: int) -> bool:; symbols: use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, _use_gluon_mediumm, _use_gluon_smallm
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +24/-15 (39 lines); hunks: -5,11 +5,8; -89,19 +86,29 @@ def test_kimi3_latent_projection_dispatch_boundaries(; symbols: test_kimi3_latent_projection_dispatch_boundaries, test_kimi3_latent_projection_smallm_dispatch, test_decode_gemm_routes_measured_k3_shapes, test_kimi3_router_projection_dispatches_all_token_counts
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json
@@ -102,6 +102,75 @@
+    },
+    {
+      "id": "kimi_k3.gemm.decode_gemv/gluon_mm_a16w16_decode_gfx950/tp8-o_proj-n7168-k1536-bfloat16",
+      "comparison_epoch": 1,
+      "measurement_blocks": 50,
+      "definition": {
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -58,6 +58,16 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> bool:
+try:
+    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
+        supports_gluon_mm_a16w16_decode_gfx950,
+    )
+except ImportError:
+    def supports_gluon_mm_a16w16_decode_gfx950(m: int, n: int, k: int) -> bool:
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py
@@ -5,11 +5,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +69/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +42/-9
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +24/-15
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/amd/ops/gemm/test_gluon_a16w16_gfx950.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1896 - ci(amd-kernel): Benchmark Kimi K3 fused KDA decode, verify and replay

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1896
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json`；关联提交 `9ec647a468b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+682/-2，可读 patch 736 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +99/-0 (99 lines); hunks: -69,6 +69,105。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +99/-0 (99 lines); hunks: -69,6 +69,105
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json
@@ -69,6 +69,105 @@
+    },
+    {
+      "id": "kimi_k3.attention.kda_fused_paged_decode/decode-bfloat16",
+      "comparison_epoch": 1,
+      "measurement_blocks": 50,
+      "definition": {
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +99/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_kda_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1923 - perf(amd): unify k3 attention all reduce selection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1923
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `b395a8c825f5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+81/-74，可读 patch 382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-15 (45 lines); hunks: -2809,6 +2809,8 @@ def _reduce_attn_accumulate(; -2817,7 +2819,11 @@ def _reduce_attn_accumulate(; symbols: _reduce_attn_accumulate, capture_attnres, _forward_fused_attnres_graph，涉及 `_reduce_attn_accumulate, capture_attnres, _forward_fused_attnres_graph`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11 (20 lines); hunks: -175,21 +175,16 @@ def __init__(self, *, mapping, hidden_size: int) -> None:; -218,7 +213,7 @@ def acquire_prefill_projection_output(; symbols: __init__, acquire_prefill_projection_output, acquire_projection_output, prefill_reduce_for_attnres，涉及 `__init__, acquire_prefill_projection_output, acquire_projection_output`；`test/runtime/test_kimi_k3_comm_arming.py` modified +17/-34 (51 lines); hunks: -309,7 +309,9 @@ def test_the_collective_is_what_serves_an_eligible_reduce():; -322,7 +324,7 @@ def test_the_collective_is_what_serves_an_eligible_reduce():; symbols: test_the_collective_is_what_serves_an_eligible_reduce, test_arming_declines_unsupported_collectives, test_attention_prefill_producer_window, test_attention_producer_window，涉及 `test_the_collective_is_what_serves_an_eligible_reduce, test_arming_declines_unsupported_collectives, test_attention_prefill_producer_window`；`test/runtime/test_kimi_k3_attn_res.py` modified +18/-14 (32 lines); hunks: -116,6 +116,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; -168,6 +169,7 @@ def test_fused_attention_window_defers_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_fused_attention_window_defers_attnres_combine, mlp, test_prefill_mixer_passes_an_explicit_residual_shard_to_moe，涉及 `test_batched_iris_reduce_consumes_attnres_combine, test_fused_attention_window_defers_attnres_combine, mlp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-15 (45 lines); hunks: -2809,6 +2809,8 @@ def _reduce_attn_accumulate(; -2817,7 +2819,11 @@ def _reduce_attn_accumulate(; symbols: _reduce_attn_accumulate, capture_attnres, _forward_fused_attnres_graph
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11 (20 lines); hunks: -175,21 +175,16 @@ def __init__(self, *, mapping, hidden_size: int) -> None:; -218,7 +213,7 @@ def acquire_prefill_projection_output(; symbols: __init__, acquire_prefill_projection_output, acquire_projection_output, prefill_reduce_for_attnres
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +17/-34 (51 lines); hunks: -309,7 +309,9 @@ def test_the_collective_is_what_serves_an_eligible_reduce():; -322,7 +324,7 @@ def test_the_collective_is_what_serves_an_eligible_reduce():; symbols: test_the_collective_is_what_serves_an_eligible_reduce, test_arming_declines_unsupported_collectives, test_attention_prefill_producer_window, test_attention_producer_window
  - `test/runtime/test_kimi_k3_attn_res.py` modified +18/-14 (32 lines); hunks: -116,6 +116,7 @@ def test_batched_iris_reduce_consumes_attnres_combine(self):; -168,6 +169,7 @@ def test_fused_attention_window_defers_attnres_combine(self):; symbols: test_batched_iris_reduce_consumes_attnres_combine, test_fused_attention_window_defers_attnres_combine, mlp, test_prefill_mixer_passes_an_explicit_residual_shard_to_moe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2809,6 +2809,8 @@ def _reduce_attn_accumulate(
+        *,
+        producer_direct: bool,
@@ -2817,7 +2819,11 @@ def _reduce_attn_accumulate(
-            attn_partial, prefix_sum, combine, mlp_wp=self._mlp_wp
+            attn_partial,
+            prefix_sum,
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -175,21 +175,16 @@ def __init__(self, *, mapping, hidden_size: int) -> None:
-    def acquire_prefill_projection_output(
+    def acquire_projection_output(
-        *,
-        is_prefill: bool,
-        sharded_moe_supported: bool,
-            not is_prefill
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -309,7 +309,9 @@ def test_the_collective_is_what_serves_an_eligible_reduce():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +30/-15; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +9/-11
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +17/-34; `test/runtime/test_kimi_k3_attn_res.py` modified +18/-14
- 验证与风险: diff 自带测试面 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1937 - ci(amd-kernel): Benchmark Kimi K3 MLA verify on the query axis

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1937
- 状态/时间: merged / 2026-10-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json`；关联提交 `3616aa0fbcfb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+125/-71，可读 patch 414 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +22/-46 (68 lines); hunks: -109,23 +109,22; -134,75 +133,52。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +22/-46 (68 lines); hunks: -109,23 +109,22; -134,75 +133,52
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json
@@ -109,23 +109,22 @@
-      "id": "kimi_k3.attention.mla_decode_projected_value/verify-50k-float8",
+      "id": "kimi_k3.attention.mla_decode_with_kvcache/decode-50k-float8",
-        "mode": "mla_decode_projected_value",
+        "mode": "mla_decode_with_kvcache",
-          "requests": 1,
-          "rows_per_request": 4,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +22/-46
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_mla_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1943 - ci(amd-kernel): Update Kimi K3 decode GEMM cases

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1943
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`；关联提交 `7bdeb035343b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+115/-0，可读 patch 129 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +115/-0 (115 lines); hunks: -103,6 +103,29; -171,6 +194,98。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +115/-0 (115 lines); hunks: -103,6 +103,29; -171,6 +194,98
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json
@@ -103,6 +103,29 @@
+    {
+      "id": "kimi_k3.gemm.decode_gemv/triton_rowcta_gemv/tp8-lm_head-m1-n20480-k7168-bfloat16",
+      "comparison_epoch": 1,
+      "measurement_blocks": 50,
+      "definition": {
+        "family": "gemm",
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +115/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1944 - ci(amd-kernel): Benchmark Kimi K3 MLA cached extend

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1944
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json`；关联提交 `b2dd427d7308`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+199/-0，可读 patch 248 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +48/-0 (48 lines); hunks: -182,6 +182,54。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +48/-0 (48 lines); hunks: -182,6 +182,54
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json
@@ -182,6 +182,54 @@
+    {
+      "id": "kimi_k3.attention.mla_extend_with_kvcache/cached-8k-float8",
+      "comparison_epoch": 1,
+      "measurement_blocks": 30,
+      "definition": {
+        "family": "attention",
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/mla.json` modified +48/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_mla_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1946 - perf(amd): route Kimi K3 prefill projections to Gluon large-M GEMM

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1946
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `7da7d6c831b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+411/-64，可读 patch 774 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +122/-21 (143 lines); hunks: -24,7 +24,9; -68,6 +70,16 @@ def supports_gluon_mm_a16w16_decode_gfx950(m: int, n: int, k:...; symbols: supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_prefill_gfx950, _use_gluon_mediumm, _use_gluon_largem，涉及 `supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_prefill_gfx950, _use_gluon_mediumm`；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +117/-1 (118 lines); hunks: -9,7 +9,7; -30,6 +30,122；`tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +4/-1 (5 lines); hunks: -54,7 +54,10 @@ def test_kimi3_latent_projection_matches_torch(; symbols: test_kimi3_latent_projection_matches_torch，涉及 `test_kimi3_latent_projection_matches_torch`；`tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-1 (4 lines); hunks: -177,7 +177,9 @@ def test_kimi3_shared_down_preserves_strided_cpu_output(dtyp...; symbols: test_kimi3_shared_down_preserves_strided_cpu_output，涉及 `test_kimi3_shared_down_preserves_strided_cpu_output`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +122/-21 (143 lines); hunks: -24,7 +24,9; -68,6 +70,16 @@ def supports_gluon_mm_a16w16_decode_gfx950(m: int, n: int, k:...; symbols: supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_prefill_gfx950, _use_gluon_mediumm, _use_gluon_largem
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +117/-1 (118 lines); hunks: -9,7 +9,7; -30,6 +30,122
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +4/-1 (5 lines); hunks: -54,7 +54,10 @@ def test_kimi3_latent_projection_matches_torch(; symbols: test_kimi3_latent_projection_matches_torch
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-1 (4 lines); hunks: -177,7 +177,9 @@ def test_kimi3_shared_down_preserves_strided_cpu_output(dtyp...; symbols: test_kimi3_shared_down_preserves_strided_cpu_output
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -24,7 +24,9 @@
-a bandwidth-oriented fused Q/K/V/output-gate projection.
+a bandwidth-oriented fused Q/K/V/output-gate projection. On gfx950 the other
+K3 projections take the Gluon large-M kernel for the prefill token counts where
+it beats hipBLASLt.
@@ -68,6 +70,16 @@ def supports_gluon_mm_a16w16_decode_gfx950(m: int, n: int, k: int) -> bool:
+try:
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json
@@ -9,7 +9,7 @@
-          "M": [2816, 3072, 3328, 3584, 3840, 4096],
+          "M": [4608, 5120],
@@ -30,6 +30,122 @@
+    {
+      "id": "kimi_k3.gemm.mm/gluon_mm_a16w16_prefill_gfx950/tp8-kda_qkvfab-n6288-k7168-bfloat16",
+      "comparison_epoch": 1,
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py
@@ -54,7 +54,10 @@ def test_kimi3_latent_projection_matches_torch(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +122/-21; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +117/-1
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +4/-1; `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-1
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/amd/ops/gemm/test_gluon_a16w16_gfx950.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1947 - ci(amd-kernel): Benchmark Kimi K3 AttnRes prefill mixing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1947
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json`；关联提交 `ab14b32582fe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+294/-4，可读 patch 349 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json` added +78/-0 (78 lines); hunks: -0,0 +1,78。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json` added +78/-0 (78 lines); hunks: -0,0 +1,78
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json
@@ -0,0 +1,78 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "kimi_k3_tp8",
+    "hidden_size": 7168,
+    "block_slots": 8,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json` added +78/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/residual.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1948 - ci(amd): Raise Kimi K3 EAGLE3 50K/500 perf reference

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1948
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`；关联提交 `aeee7be62395`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+7/-5，可读 patch 24 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +6/-4 (10 lines); hunks: -115,8 +115,10 @@ perf:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +6/-4 (10 lines); hunks: -115,8 +115,10 @@ perf:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml
@@ -115,8 +115,10 @@ perf:
-# Values are [Latency (tps/user), Throughput (tps/gpu)]. Rounded down from the
-# median of three consecutive 8x MI350X TP8/EP1 runs. They measured
-# 22.38-24.39 tps/user and 12.33-13.13 tps/GPU at 50K/500, concurrency 16.
+# Values are [Latency (tps/user), Throughput (tps/gpu)]. 8x MI350X runs at
+# #1932, #1923, #1914, #1885, #1944 and #1948 measured (53.79/16.16,
+# 63.86/16.23, 75.53/14.93, 67.11/14.74, 68.21/16.03, 57.01/15.27), with
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +6/-4
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`, `test/ci_system/test_eval_configs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1966 - perf(amd): Fuse K3 latent up-projection add3 for decode batches

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1966
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`；关联提交 `eb0474535862`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+158/-51，可读 patch 341 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +43/-27 (70 lines); hunks: -62,13 +62,17 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) ->...; -813,9 +817,9 @@ def kimi3_latent_projection_add3(; symbols: use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_decode_add3_gfx950, kimi3_latent_projection_add3，涉及 `use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_decode_add3_gfx950`；`tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +2/-2 (4 lines); hunks: -136,7 +136,7 @@ def test_kimi3_latent_projection_writes_out_and_captures(; -164,7 +164,7 @@ def test_kimi3_latent_projection_add3_matches_torch_and_capt...; symbols: test_kimi3_latent_projection_writes_out_and_captures, test_kimi3_latent_projection_add3_matches_torch_and_captures, test_kimi3_rmsnorm_linear_add_matches_composed_and_captures，涉及 `test_kimi3_latent_projection_writes_out_and_captures, test_kimi3_latent_projection_add3_matches_torch_and_captures, test_kimi3_rmsnorm_linear_add_matches_composed_and_captures`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +43/-27 (70 lines); hunks: -62,13 +62,17 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) ->...; -813,9 +817,9 @@ def kimi3_latent_projection_add3(; symbols: use_gluon_wmma_dense_gfx1250, supports_gluon_mm_a16w16_decode_gfx950, supports_gluon_mm_a16w16_decode_add3_gfx950, kimi3_latent_projection_add3
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +2/-2 (4 lines); hunks: -136,7 +136,7 @@ def test_kimi3_latent_projection_writes_out_and_captures(; -164,7 +164,7 @@ def test_kimi3_latent_projection_add3_matches_torch_and_capt...; symbols: test_kimi3_latent_projection_writes_out_and_captures, test_kimi3_latent_projection_add3_matches_torch_and_captures, test_kimi3_rmsnorm_linear_add_matches_composed_and_captures
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py
@@ -62,13 +62,17 @@ def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> bool:
+        supports_gluon_mm_a16w16_decode_add3_gfx950,
+    def supports_gluon_mm_a16w16_decode_add3_gfx950(m: int, n: int, k: int) -> bool:
+        return False
@@ -813,9 +817,9 @@ def kimi3_latent_projection_add3(
-            for other one-token execution, the fused MFMA epilogue for the
-            tuned CDNA4 M=16 tile, and otherwise composes the registered projection
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py
@@ -136,7 +136,7 @@ def test_kimi3_latent_projection_writes_out_and_captures(
-@pytest.mark.parametrize("num_tokens", [1, 2, 4, 16])
+@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 24, 32, 64])
@@ -164,7 +164,7 @@ def test_kimi3_latent_projection_add3_matches_torch_and_captures(
-@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4])
+@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 16, 17, 32, 64])
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/kimi3.py` modified +43/-27
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py` modified +2/-2
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/amd/ops/gemm/test_gluon_a16w16_gfx950.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_projection_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1992 - fix(ci): drop expert-placement flags from Kimi-K3 AMD job

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1992
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`；关联提交 `4cbb277ef738`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+3/-4，可读 patch 21 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +0/-2 (2 lines); hunks: -33,8 +33,6 @@ server:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +0/-2 (2 lines); hunks: -33,8 +33,6 @@ server:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml
@@ -33,8 +33,6 @@ server:
-    --init-expert-location trivial
-    --ep-dispatch-algorithm static
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml` modified +0/-2
- 验证与风险: diff 自带测试面 `test/ci/perf/kimi-k3-eagle3-mxfp4-tp8ep1-evalscope-random-50k-500-mi35x.yaml`, `test/ci_system/test_eval_configs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2022 - perf(kimi-k3): streamline gfx950 AttnRes blending

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2022
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；关联提交 `acdefdf6e014`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+58/-13，可读 patch 103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +43/-0 (43 lines); hunks: -76,6 +76,49 @@ def _bf16_add_rne(lhs: torch.Tensor, rhs: torch.Tensor) -> to...; symbols: _bf16_add_rne, test_attn_res_full_history_score_ranges, test_attn_res_public_block_major_dispatch_matches_reference，涉及 `_bf16_add_rne, test_attn_res_full_history_score_ranges, test_attn_res_public_block_major_dispatch_matches_reference`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/attn_res.py` modified +15/-13 (28 lines); hunks: -40,16 +40,19 @@ def _attn_res_accumulate(; -80,9 +83,12 @@ def _attn_res_mix_gfx950(; symbols: _attn_res_accumulate, _attn_res_mix_gfx950，涉及 `_attn_res_accumulate, _attn_res_mix_gfx950`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +43/-0 (43 lines); hunks: -76,6 +76,49 @@ def _bf16_add_rne(lhs: torch.Tensor, rhs: torch.Tensor) -> to...; symbols: _bf16_add_rne, test_attn_res_full_history_score_ranges, test_attn_res_public_block_major_dispatch_matches_reference
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/attn_res.py` modified +15/-13 (28 lines); hunks: -40,16 +40,19 @@ def _attn_res_accumulate(; -80,9 +83,12 @@ def _attn_res_mix_gfx950(; symbols: _attn_res_accumulate, _attn_res_mix_gfx950
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py
@@ -76,6 +76,49 @@ def _bf16_add_rne(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
+@pytest.mark.parametrize("tokens", [2, 256])
+@pytest.mark.parametrize("score_scale", [0.0, 0.01, 1.0])
+def test_attn_res_full_history_score_ranges(tokens: int, score_scale: float) -> None:
+    """Exercise uniform, blended, and concentrated weights across all snapshots."""
+    hidden, valid_blocks = 7168, 11
+    generator = torch.Generator(device="cuda").manual_seed(901 + tokens)
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/attn_res.py
@@ -40,16 +40,19 @@ def _attn_res_accumulate(
-    """Fold one candidate into the online softmax over candidate scores."""
+    """Fold one candidate into a normalized online softmax mixture."""
-    next_max = gl.maximum(max_logit, score)
-    old_scale = gl.exp(max_logit - next_max)
-    candidate_scale = gl.exp(score - next_max)
+    score_delta = score - max_logit
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +43/-0
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/attn_res.py` modified +15/-13
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2115 - feat(kimi-k3): [3/3] support QKV and output projection TP in DEP mode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2115
- 状态/时间: merged / 2026-10-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `python/tokenspeed/runtime/models/kimi_k3_projection.py`, `test/runtime/distributed/test_kimi_k3_projection_tp.py`, `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` 等 7 个文件；关联提交 `9b206e8017eb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1321/-321，可读 patch 2085 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +277/-127 (404 lines); hunks: -82,9 +82,6; -121,6 +118,7; symbols: __init__, _make_qkv_a_projection, _make_output_projection，涉及 `__init__, _make_qkv_a_projection, _make_output_projection`；`python/tokenspeed/runtime/models/kimi_k3_projection.py` added +327/-0 (327 lines); hunks: -0,0 +1,327; symbols: validate_projection_settings, projection_storage_rows, projection_fp8_config, validate_projection_quantization，涉及 `validate_projection_settings, projection_storage_rows, projection_fp8_config`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0 (2 lines); hunks: -145,6 +145,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/distributed/test_kimi_k3_projection_tp.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: test_projection_settings_reject_invalid_configuration, test_checkpoint_shards, _model_worker, sparse_weight，涉及 `test_projection_settings_reject_invalid_configuration, test_checkpoint_shards, _model_worker`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +277/-127 (404 lines); hunks: -82,9 +82,6; -121,6 +118,7; symbols: __init__, _make_qkv_a_projection, _make_output_projection
  - `python/tokenspeed/runtime/models/kimi_k3_projection.py` added +327/-0 (327 lines); hunks: -0,0 +1,327; symbols: validate_projection_settings, projection_storage_rows, projection_fp8_config, validate_projection_quantization
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0 (2 lines); hunks: -145,6 +145,8 @@ def __init__(; symbols: __init__
  - `test/runtime/distributed/test_kimi_k3_projection_tp.py` added +476/-0 (476 lines); hunks: -0,0 +1,476; symbols: test_projection_settings_reject_invalid_configuration, test_checkpoint_shards, _model_worker, sparse_weight
  - `test/runtime/test_kimi_k3_config.py` modified +64/-5 (69 lines); hunks: -473,6 +473,8 @@ def test_the_base_model_states_the_blocks_its_stage_runs(self):; -506,6 +508,8 @@ def test_the_base_model_states_the_blocks_its_stage_runs(self):; symbols: test_the_base_model_states_the_blocks_its_stage_runs, test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -82,9 +82,6 @@
-from tokenspeed_kernel.ops.gemm.triton_gemv import (
-    decode_gemv,
-)
@@ -121,6 +118,7 @@
+    DPRowParallelLinear,
@@ -172,14 +170,20 @@
diff -- python/tokenspeed/runtime/models/kimi_k3_projection.py
@@ -0,0 +1,327 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -145,6 +145,8 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +277/-127; `python/tokenspeed/runtime/models/kimi_k3_projection.py` added +327/-0; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +2/-0
  - tests: `test/runtime/distributed/test_kimi_k3_projection_tp.py` added +476/-0; `test/runtime/test_kimi_k3_config.py` modified +64/-5; `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` modified +12/-15; `test/runtime/test_kimi_k3_attn_res.py` modified +6/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_kimi_k3_projection_tp.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py`, `test/runtime/test_kimi_k3_attn_res.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2029 - perf(amd): speed up Kimi K3 EAGLE3 decode on gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2029
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `2217e03ffbd9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1263/-262，可读 patch 2239 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-2 (4 lines); hunks: -1749,14 +1749,14 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers, _amd_moe_join_lane，涉及 `prepare_k3_all_reduce_buffers, _amd_moe_join_lane`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-2 (4 lines); hunks: -1749,14 +1749,14 @@ def prepare_k3_all_reduce_buffers(; symbols: prepare_k3_all_reduce_buffers, _amd_moe_join_lane
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1749,14 +1749,14 @@ def prepare_k3_all_reduce_buffers(
-    """Reuse a single-row lane or a CDNA5 strided-output buffer through M32."""
+    """Reuse a single-row lane or a CDNA5 strided-output buffer through M64."""
-        or not 1 < rows <= 32
+        or not 1 < rows <= 64
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2284 - test: improve Kimi-K3 P/D benchmarks and decode measurements

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2284
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` 等 6 个文件；关联提交 `2f489ce0555c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+962/-647，可读 patch 2184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh` added +40/-0 (40 lines); hunks: -0,0 +1,40；`python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0 (3 lines); hunks: -3483,6 +3483,9 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ exec ts serve \。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh` added +40/-0 (40 lines); hunks: -0,0 +1,40
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0 (3 lines); hunks: -3483,6 +3483,9 @@ def __init__(; symbols: __init__
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/agentic_bench.slurm` added +260/-0 (260 lines); hunks: -0,0 +1,260
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh
@@ -0,0 +1,40 @@
+#!/usr/bin/bash
+set -euo pipefail
+# --grpc runs the engine behind a separately launched P/D gateway.
+if [[ "${1:-}" == "--grpc" ]]; then
+    shift
+    SERVER_CMD=(python3 -m smg_grpc_servicer.tokenspeed)
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3483,6 +3483,9 @@ def __init__(
+            logger.info(
+                f"K3 shared-expert TP enabled: tp_size={shared_parallel.tp_size}, num_groups={shared_parallel.dp_size}"
+            )
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -7,7 +7,7 @@ exec ts serve \
-    --max-num-seqs 16 \
+    --max-num-seqs 64 \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh` added +40/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +1/-1; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +1/-1; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/agentic_bench.slurm` added +260/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/collect_outputs.py` modified +47/-79; `test/agentic_benchmark/kimi_k3/tokenspeed/agentic_bench.sh` modified +13/-12
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_disagg/agentic_bench.slurm`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2349 - perf(kimi-k3): fuse attention output processing with FP8 quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2349
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/distributed/test_kimi_k3_projection_tp.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json`；关联提交 `87339890b21b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+389/-467，可读 patch 1686 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +26/-15 (41 lines); hunks: -90,6 +90,7; -748,6 +749,7 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/distributed/test_kimi_k3_projection_tp.py` modified +0/-11 (11 lines); hunks: -201,7 +201,6 @@ def test_checkpoint_shards():; -270,16 +269,6 @@ def sparse_weight(rows, cols):; symbols: test_checkpoint_shards, _model_worker, sparse_weight, local_kda，涉及 `test_checkpoint_shards, _model_worker, sparse_weight`；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +4/-6 (10 lines); hunks: -69,7 +69,7; -79,8 +79,7。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +26/-15 (41 lines); hunks: -90,6 +90,7; -748,6 +749,7 @@ def forward(; symbols: forward
  - `test/runtime/distributed/test_kimi_k3_projection_tp.py` modified +0/-11 (11 lines); hunks: -201,7 +201,6 @@ def test_checkpoint_shards():; -270,16 +269,6 @@ def sparse_weight(rows, cols):; symbols: test_checkpoint_shards, _model_worker, sparse_weight, local_kda
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +4/-6 (10 lines); hunks: -69,7 +69,7; -79,8 +79,7
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -90,6 +90,7 @@
+from tokenspeed_kernel.ops.quantization import quantize_fp8_with_gate
@@ -748,6 +749,7 @@ def forward(
+            and not self.o_proj.supports_fp8_group128_input
@@ -760,8 +762,15 @@ def forward(
-            # Fused in-place fp32 sigmoid+mul; the gate shard matches the
-            # head-sharded attn_output.
diff -- test/runtime/distributed/test_kimi_k3_projection_tp.py
@@ -201,7 +201,6 @@ def test_checkpoint_shards():
-    from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
@@ -270,16 +269,6 @@ def sparse_weight(rows, cols):
-        if kwargs["output_gate"] is not None:
-            value = rmsnorm_gated_sigmoid(
-                value,
-                kwargs["output_gate"],
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json
@@ -69,7 +69,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +26/-15; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +4/-6
  - tests: `test/runtime/distributed/test_kimi_k3_projection_tp.py` modified +0/-11
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_kimi_k3_projection_tp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2337 - perf(moe): write K3 NVFP4 inputs directly into the MegaMoE workspace

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2337
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py`；关联提交 `90747cd76809`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+401/-118，可读 patch 1099 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +53/-25 (78 lines); hunks: -1938,7 +1938,7 @@ def __init__(; -1965,7 +1965,11 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +15/-12 (27 lines); hunks: -118,6 +118,7 @@ def kimi3_sigmoid_bias_topk(; -135,10 +136,13 @@ def kimi3_sigmoid_bias_topk(; symbols: kimi3_sigmoid_bias_topk，涉及 `kimi3_sigmoid_bias_topk`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +7/-5 (12 lines); hunks: -96,7 +96,8 @@ def __init__(self, **kwargs):; -311,8 +312,9 @@ def shared_reduce(value, local_rows):; symbols: __init__, shared_reduce, quantize, up，涉及 `__init__, shared_reduce, quantize`；`test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -297,6 +297,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -322,6 +323,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent, test_the_shard_stays_off_the_plan_that_cannot_absorb_it，涉及 `test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +53/-25 (78 lines); hunks: -1938,7 +1938,7 @@ def __init__(; -1965,7 +1965,11 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +15/-12 (27 lines); hunks: -118,6 +118,7 @@ def kimi3_sigmoid_bias_topk(; -135,10 +136,13 @@ def kimi3_sigmoid_bias_topk(; symbols: kimi3_sigmoid_bias_topk
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +7/-5 (12 lines); hunks: -96,7 +96,8 @@ def __init__(self, **kwargs):; -311,8 +312,9 @@ def shared_reduce(value, local_rows):; symbols: __init__, shared_reduce, quantize, up
  - `test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -297,6 +297,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -322,6 +323,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent, test_the_shard_stays_off_the_plan_that_cannot_absorb_it
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1938,7 +1938,7 @@ def __init__(
-        if self.execution_plan.use_mega_moe and (
+        if self.execution_plan.owns_ep_communication and (
@@ -1965,7 +1965,11 @@ def __init__(
-        if not plan.use_mega_moe and not plan.use_native and not plan.use_marlin:
+        if (
+            not plan.owns_ep_communication
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py
@@ -118,6 +118,7 @@ def kimi3_sigmoid_bias_topk(
+    out: tuple[torch.Tensor, torch.Tensor] | None = None,
@@ -135,10 +136,13 @@ def kimi3_sigmoid_bias_topk(
+        out: Optional contiguous weight and expert-ID output buffers. Weights
+            use the supplied buffer's precision. Omission allocates weights in
+            ``weights_dtype`` and IDs in INT32.
-        ``(topk_weights, topk_ids)`` shaped ``[tokens, 16]`` with ``weights_dtype``
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -96,7 +96,8 @@ def __init__(self, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +53/-25; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +15/-12
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +7/-5; `test/runtime/test_kimi_k3_config.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2626 - perf(kimi3): drop the KDA q|k|v copy and retile two FP8 quantizers in prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2626
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_kda.py`；关联提交 `1ed2de178da5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+711/-182，可读 patch 1292 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-4 (6 lines); hunks: -1561,10 +1561,8 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_kda.py` modified +131/-56 (187 lines); hunks: -536,18 +536,19 @@ def _delivered(self, tables):; -571,30 +572,55 @@ def decode_metadata(self, tables, seq_lens):; symbols: _delivered, extend_metadata, decode_metadata, extend，涉及 `_delivered, extend_metadata, decode_metadata`；`test/runtime/test_kimi_k3_config.py` modified +34/-27 (61 lines); hunks: -830,7 +830,7 @@ def test_kda_stacks_qkvfab_projection_weights(self):; -856,27 +856,19 @@ def test_kda_compacts_prefill_qkv_before_backend_break(sel...; symbols: test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, test_kda_hands_the_backend_projection_rows_without_a_copy, BackendCalled，涉及 `test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, test_kda_hands_the_backend_projection_rows_without_a_copy`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-4 (6 lines); hunks: -1561,10 +1561,8 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_kda.py` modified +131/-56 (187 lines); hunks: -536,18 +536,19 @@ def _delivered(self, tables):; -571,30 +572,55 @@ def decode_metadata(self, tables, seq_lens):; symbols: _delivered, extend_metadata, decode_metadata, extend
  - `test/runtime/test_kimi_k3_config.py` modified +34/-27 (61 lines); hunks: -830,7 +830,7 @@ def test_kda_stacks_qkvfab_projection_weights(self):; -856,27 +856,19 @@ def test_kda_compacts_prefill_qkv_before_backend_break(sel...; symbols: test_kda_stacks_qkvfab_projection_weights, test_kda_compacts_prefill_qkv_before_backend_break, test_kda_hands_the_backend_projection_rows_without_a_copy, BackendCalled
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1561,10 +1561,8 @@ def forward(
-        # Prefill consumes compact QKV; perform this copy in the captured
-        # projection segment rather than inside the eager attention break.
-        if not ctx.forward_mode.is_decode():
-            mixed_qkv = mixed_qkv.contiguous()
+        # Pass the projection's q|k|v view directly; the backend handles its
+        # layout.
diff -- test/runtime/test_kimi_k3_kda.py
@@ -536,18 +536,19 @@ def _delivered(self, tables):
-    def extend_metadata(self, tables, seq_lens, extend_prefix_lens):
-        """An EXTEND batch: every row extends, the executor's host mirrors
-        carry each row's new-token and prefix lengths."""
+    def extend_metadata(self, tables, seq_lens, extend_prefix_lens, num_extends):
+        """An EXTEND batch, or a MIXED one whose rows past ``num_extends``
+        decode one token each; the executor's host mirrors carry each row's
diff -- test/runtime/test_kimi_k3_config.py
@@ -830,7 +830,7 @@ def test_kda_stacks_qkvfab_projection_weights(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +2/-4
  - tests: `test/runtime/test_kimi_k3_kda.py` modified +131/-56; `test/runtime/test_kimi_k3_config.py` modified +34/-27
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_kimi_k3_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2282 - test: add Kimi K3 AgentX benchmarks with native InferenceX

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2282
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.md`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/inferencex-tokenspeed-metrics.patch`；关联提交 `25a6f9ab6366`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+408/-4，可读 patch 457 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-2 (12 lines); hunks: -6,22 +6,30 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-2 (12 lines); hunks: -6,22 +6,30 @@ exec ts serve \；`test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm` added +188/-0 (188 lines); hunks: -0,0 +1,188；`test/agentic_benchmark/kimi_k3/tokenspeed/agentx.md` added +113/-0 (113 lines); hunks: -0,0 +1,113。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-2 (12 lines); hunks: -6,22 +6,30 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-2 (12 lines); hunks: -6,22 +6,30 @@ exec ts serve \
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm` added +188/-0 (188 lines); hunks: -0,0 +1,188
  - `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.md` added +113/-0 (113 lines); hunks: -0,0 +1,113
  - `test/agentic_benchmark/kimi_k3/tokenspeed/inferencex-tokenspeed-metrics.patch` added +87/-0 (87 lines); hunks: -0,0 +1,87; symbols: _counter, TokenSpeedBackend, matches, populate
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh
@@ -6,22 +6,30 @@ exec ts serve \
-    --max-model-len 80000 \
+    --max-model-len 1048576 \
+    --cudagraph-capture-sizes {1..64} \
+    --dense-gemm-backend trtllm_cutedsl \
-    --mm-encoder-tp-mode data \
+    --sampling-backend greedy \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh
@@ -6,22 +6,30 @@ exec ts serve \
-    --max-model-len 80000 \
+    --max-model-len 1048576 \
+    --cudagraph-capture-sizes {1..64} \
+    --dense-gemm-backend trtllm_cutedsl \
-    --mm-encoder-tp-mode data \
+    --sampling-backend greedy \
diff -- test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm
@@ -0,0 +1,188 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh` modified +10/-2; `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh` modified +10/-2; `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm` added +188/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.md` added +113/-0; `test/agentic_benchmark/kimi_k3/tokenspeed/inferencex-tokenspeed-metrics.patch` added +87/-0
- 验证与风险: 选中的变更文件包含测试 `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_ep8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/configs/attn_tp8_moe_tp8.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.slurm`, `test/agentic_benchmark/kimi_k3/tokenspeed/agentx.md`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2800 - perf(kimi-k3): accelerate Kimi-K3 routing with a vendored CUDA kernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2800
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py`；关联提交 `620c2a92e046`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+620/-7，可读 patch 696 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu` added +372/-0 (372 lines); hunks: -0,0 +1,372；`tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: check_routes, test_router_output_buffers_and_graph, run，涉及 `check_routes, test_router_output_buffers_and_graph, run`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: _module, sigmoid_bias_topk，涉及 `_module, sigmoid_bias_topk`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu` added +372/-0 (372 lines); hunks: -0,0 +1,372
  - `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: check_routes, test_router_output_buffers_and_graph, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: _module, sigmoid_bias_topk
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu
@@ -0,0 +1,372 @@
+/*
+ * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
+ *
+ * Licensed under the Apache License, Version 2.0 (the "License");
+ * you may not use this file except in compliance with the License.
+ * You may obtain a copy of the License at
diff -- tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py
@@ -0,0 +1,89 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py
@@ -0,0 +1,71 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_router.cu` added +372/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_router.py` added +71/-0
  - tests: `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py` added +89/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_router_cuda.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2915 - perf(kimi-k3): run the TP8 decode MoE as one mailbox chain

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2915
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `3af26c21079c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+7883/-16，可读 patch 8115 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +141/-0 (141 lines); hunks: -90,6 +90,7; -109,6 +110,8; symbols: _apply_attn_res, _decode_verify_width, _decode_graph_rows, _situ_betas，涉及 `_apply_attn_res, _decode_verify_width, _decode_graph_rows`；`test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -302,6 +302,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -328,6 +329,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent, test_the_shard_stays_off_the_plan_that_cannot_absorb_it，涉及 `test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent`；`test/runtime/test_kimi_k3_comm_arming.py` modified +2/-0 (2 lines); hunks: -108,6 +108,8 @@ def moe():; symbols: moe，涉及 `moe`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0 (1 lines); hunks: -102,6 +102,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +141/-0 (141 lines); hunks: -90,6 +90,7; -109,6 +110,8; symbols: _apply_attn_res, _decode_verify_width, _decode_graph_rows, _situ_betas
  - `test/runtime/test_kimi_k3_config.py` modified +8/-0 (8 lines); hunks: -302,6 +302,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -328,6 +329,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_shard_is_wired_on_the_plan_that_absorbs_it, test_the_column_group_needs_a_divisible_latent, test_the_shard_stays_off_the_plan_that_cannot_absorb_it
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +2/-0 (2 lines); hunks: -108,6 +108,8 @@ def moe():; symbols: moe
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0 (1 lines); hunks: -102,6 +102,7 @@ def __init__(self, **kwargs):; symbols: __init__
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0 (1 lines); hunks: -113,6 +113,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefix_...; symbols: up_proj_inject_ar
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -90,6 +90,7 @@
+from tokenspeed_kernel.ops.moe._cute_dsl.latent_tail import multicast_backend_available
@@ -109,6 +110,8 @@
+    DecodeLadderArgs,
+    get_batch_sizes_to_capture,
@@ -200,6 +203,7 @@
+    from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import KimiK3DecodeMoELayer
diff -- test/runtime/test_kimi_k3_config.py
@@ -302,6 +302,7 @@ def test_the_packed_input_projection_declines_a_narrowed_weight(self):
+                decode_chain=False,
@@ -328,6 +329,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):
+                decode_chain=False,
@@ -372,6 +374,7 @@ def test_the_column_group_needs_a_divisible_latent(self):
+                decode_chain=False,
@@ -392,6 +395,7 @@ def test_the_shard_stays_off_the_plan_that_cannot_absorb_it(self):
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -108,6 +108,8 @@ def moe():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +141/-0
  - tests: `test/runtime/test_kimi_k3_config.py` modified +8/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +2/-0; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2949 - perf(kimi-k3): run TP8 decode layers through the mailbox chain

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2949
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_eagle3.py`；关联提交 `8e1697167b32`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+2689/-93，可读 patch 3153 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +356/-61 (417 lines); hunks: -203,7 +203,13; -653,6 +659,17 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, _project_query, forward, o_proj_input，涉及 `_project_q_latent_gated, _project_query, forward`；`test/runtime/test_kimi_k3_decode_chain.py` renamed +394/-12 (406 lines); hunks: -18,7 +18,8; -42,11 +43,17; symbols: _FellThrough, layer, _Attention, __init__，涉及 `_FellThrough, layer, _Attention`；`test/runtime/test_kimi_k3_dspark_capture.py` modified +3/-3 (6 lines); hunks: -197,10 +197,10 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):; symbols: mix, no_decode_window，涉及 `mix, no_decode_window`；`test/runtime/test_kimi_k3_eagle3.py` modified +1/-0 (1 lines); hunks: -62,6 +62,7 @@ def __call__(self, positions, prefix_sum, ctx, block_residual):; symbols: __call__，涉及 `__call__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +356/-61 (417 lines); hunks: -203,7 +203,13; -653,6 +659,17 @@ def _project_q_latent_gated(; symbols: _project_q_latent_gated, _project_query, forward, o_proj_input
  - `test/runtime/test_kimi_k3_decode_chain.py` renamed +394/-12 (406 lines); hunks: -18,7 +18,8; -42,11 +43,17; symbols: _FellThrough, layer, _Attention, __init__
  - `test/runtime/test_kimi_k3_dspark_capture.py` modified +3/-3 (6 lines); hunks: -197,10 +197,10 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):; symbols: mix, no_decode_window
  - `test/runtime/test_kimi_k3_eagle3.py` modified +1/-0 (1 lines); hunks: -62,6 +62,7 @@ def __call__(self, positions, prefix_sum, ctx, block_residual):; symbols: __call__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -203,7 +203,13 @@
-    from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import KimiK3DecodeMoELayer
+    from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import (
+        KimiK3DecodeAttentionLayer,
+        KimiK3DecodeMoELayer,
+    )
+    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.attn_res.prepared import (
diff -- test/runtime/test_kimi_k3_decode_chain.py
@@ -18,7 +18,8 @@
-"""Which K3 MoE calls take the TP8 decode chain, and which models bind it.
+"""Which K3 forwards take the TP8 decode chain, how it runs the layers, and which
+models bind it.
@@ -42,11 +43,17 @@
-from tokenspeed.runtime.models.kimi_k3 import KimiLinearForCausalLM, KimiLinearMoE
+from tokenspeed.runtime.models.kimi_k3 import (
diff -- test/runtime/test_kimi_k3_dspark_capture.py
@@ -197,10 +197,10 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +356/-61
  - tests: `test/runtime/test_kimi_k3_decode_chain.py` renamed +394/-12; `test/runtime/test_kimi_k3_dspark_capture.py` modified +3/-3; `test/runtime/test_kimi_k3_eagle3.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_eagle3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3015 - feat(kimi-k31): support Kimi-K3.1

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3015
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/kimi_k3_config.py`, `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py` 等 24 个文件；关联提交 `23791cea04c4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 164 个文件，+34840/-2080，可读 patch 35728 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +633/-84 (717 lines); hunks: -58,6 +58,7; -83,7 +84,6; symbols: _split_fused_qkv_a, _project_q_latent_gated, _project_qkv_gate_a，涉及 `_split_fused_qkv_a, _project_q_latent_gated, _project_qkv_gate_a`；`python/tokenspeed/runtime/models/kimi_k31.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: KimiK31Indexer, __init__, fuse_key_weight_projections, forward，涉及 `KimiK31Indexer, __init__, fuse_key_weight_projections`；`python/tokenspeed/runtime/configs/kimi_k3_config.py` modified +128/-0 (128 lines); hunks: -127,6 +127,9 @@ class KimiLinearConfig(PretrainedConfig):; -179,6 +182,7 @@ def __init__(; symbols: KimiLinearConfig, __init__, is_dsa_layer，涉及 `KimiLinearConfig, __init__, is_dsa_layer`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-10 (69 lines); hunks: -44,6 +44,7; -72,7 +73,8; symbols: _unified_tail_applicable, project_attention_partial, K3AttnComm, acquire_projection_output，涉及 `_unified_tail_applicable, project_attention_partial, K3AttnComm`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +633/-84 (717 lines); hunks: -58,6 +58,7; -83,7 +84,6; symbols: _split_fused_qkv_a, _project_q_latent_gated, _project_qkv_gate_a
  - `python/tokenspeed/runtime/models/kimi_k31.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: KimiK31Indexer, __init__, fuse_key_weight_projections, forward
  - `python/tokenspeed/runtime/configs/kimi_k3_config.py` modified +128/-0 (128 lines); hunks: -127,6 +127,9 @@ class KimiLinearConfig(PretrainedConfig):; -179,6 +182,7 @@ def __init__(; symbols: KimiLinearConfig, __init__, is_dsa_layer
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-10 (69 lines); hunks: -44,6 +44,7; -72,7 +73,8; symbols: _unified_tail_applicable, project_attention_partial, K3AttnComm, acquire_projection_output
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +43/-15 (58 lines); hunks: -24,6 +24,11; -35,6 +40,7; symbols: prefix_granularity, max_padding_fraction, num_index_k_planes, _kda_shapes
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -58,6 +58,7 @@
+from dataclasses import dataclass
@@ -83,7 +84,6 @@
-    mm,
@@ -181,6 +181,7 @@
+    project_attention_partial,
@@ -572,21 +573,20 @@ def _split_fused_qkv_a(
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -0,0 +1,505 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/configs/kimi_k3_config.py
@@ -127,6 +127,9 @@ class KimiLinearConfig(PretrainedConfig):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +633/-84; `python/tokenspeed/runtime/models/kimi_k31.py` added +505/-0; `python/tokenspeed/runtime/configs/kimi_k3_config.py` modified +128/-0; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +59/-10; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +43/-15; `python/tokenspeed/runtime/configs/kimi_k3_dspark_config.py` modified +27/-0
  - tests: `test/runtime/layers/test_kimi_moe_topk_gfx950.py` modified +8/-8
- 验证与风险: 选中的变更文件包含测试 `test/runtime/layers/test_kimi_moe_topk_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3083 - perf(kimi-k31): trim four launches from each DSA layer's decode prologue

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3083
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；关联提交 `7d05d7d7d5f7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+425/-93，可读 patch 885 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +40/-0 (40 lines); hunks: -284,6 +284,8 @@ def __init__(; -312,6 +314,26 @@ def precomputable_qkv_a_weight(self) -> torch.Tensor | None:; symbols: __init__, _gather_prefill_topk_rows, precomputable_qkv_a_weight, fuse_query_projections，涉及 `__init__, _gather_prefill_topk_rows, precomputable_qkv_a_weight`；`test/runtime/test_kimi_k31.py` modified +56/-1 (57 lines); hunks: -1059,6 +1059,57 @@ def test_the_fused_key_and_head_weight_projection_matches...; -2113,6 +2164,7 @@ def lengths(*values):; symbols: test_the_fused_key_and_head_weight_projection_matches_the_two_gemms, test_the_fused_query_projection_matches_the_two_gemms, _separable_keys, lengths，涉及 `test_the_fused_key_and_head_weight_projection_matches_the_two_gemms, test_the_fused_query_projection_matches_the_two_gemms, _separable_keys`；`test/runtime/distributed/test_kimi_k31_dcp.py` modified +15/-6 (21 lines); hunks: -120,7 +120,9 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int,...; -148,6 +150,9 @@ def _selection_case(rank: int, kv_cache_dtype, spec_width: i...; symbols: _dense_case, _selection_case, _prefix_case，涉及 `_dense_case, _selection_case, _prefix_case`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0 (1 lines); hunks: -404,6 +404,7 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate，涉及 `test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +40/-0 (40 lines); hunks: -284,6 +284,8 @@ def __init__(; -312,6 +314,26 @@ def precomputable_qkv_a_weight(self) -> torch.Tensor | None:; symbols: __init__, _gather_prefill_topk_rows, precomputable_qkv_a_weight, fuse_query_projections
  - `test/runtime/test_kimi_k31.py` modified +56/-1 (57 lines); hunks: -1059,6 +1059,57 @@ def test_the_fused_key_and_head_weight_projection_matches...; -2113,6 +2164,7 @@ def lengths(*values):; symbols: test_the_fused_key_and_head_weight_projection_matches_the_two_gemms, test_the_fused_query_projection_matches_the_two_gemms, _separable_keys, lengths
  - `test/runtime/distributed/test_kimi_k31_dcp.py` modified +15/-6 (21 lines); hunks: -120,7 +120,9 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int,...; -148,6 +150,9 @@ def _selection_case(rank: int, kv_cache_dtype, spec_width: i...; symbols: _dense_case, _selection_case, _prefix_case
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0 (1 lines); hunks: -404,6 +404,7 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -284,6 +284,8 @@ def __init__(
+        # [q_b_proj; indexer wq_b] stacked after load: one GEMM over q_norm.
+        self.q_b_wq_b_weight: torch.Tensor | None = None
@@ -312,6 +314,26 @@ def precomputable_qkv_a_weight(self) -> torch.Tensor | None:
+    def fuse_query_projections(self) -> None:
+        """Stack ``q_b_proj`` and the indexer's ``wq_b`` into one ``[q_b rows +
+        index_heads * index_head_dim, q_lora_rank]`` weight, as
diff -- test/runtime/test_kimi_k31.py
@@ -1059,6 +1059,57 @@ def test_the_fused_key_and_head_weight_projection_matches_the_two_gemms(
+@requires_gpu
+def test_the_fused_query_projection_matches_the_two_gemms(monkeypatch) -> None:
+    """One GEMM over ``q_norm`` for ``q_b_proj`` and the indexer's ``wq_b``
+    gives the two projections, keeps tracking in-place loads into either
+    parameter, and is skipped under bitwise numerics."""
+    from tokenspeed_kernel.ops.gemm import mm
diff -- test/runtime/distributed/test_kimi_k31_dcp.py
@@ -120,7 +120,9 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int, fraction: float):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +40/-0
  - tests: `test/runtime/test_kimi_k31.py` modified +56/-1; `test/runtime/distributed/test_kimi_k31_dcp.py` modified +15/-6; `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3111 - feat(kimi-k31): replay prefill CUDA graphs on the aggregated role by default

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3111
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k31.py`；关联提交 `378ac4d3a064`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+32/-55，可读 patch 163 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k31.py` modified +22/-43 (65 lines); hunks: -225,10 +225,6 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp...; -256,55 +252,42 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tm...; symbols: test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_padded_prefill_replay_is_admitted_on_the_prefill_and_aggregated_roles, test_dsa_spec_carries_the_padded_prefill_replay_admission，涉及 `test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_padded_prefill_replay_is_admitted_on_the_prefill_and_aggregated_roles, test_dsa_spec_carries_the_padded_prefill_replay_admission`；`python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-7 (11 lines); hunks: -152,17 +152,14 @@ def dsa_padded_prefill_replay(; symbols: dsa_padded_prefill_replay，涉及 `dsa_padded_prefill_replay`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k31.py` modified +22/-43 (65 lines); hunks: -225,10 +225,6 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp...; -256,55 +252,42 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tm...; symbols: test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_padded_prefill_replay_is_admitted_on_the_prefill_and_aggregated_roles, test_dsa_spec_carries_the_padded_prefill_replay_admission
  - `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-7 (11 lines); hunks: -152,17 +152,14 @@ def dsa_padded_prefill_replay(; symbols: dsa_padded_prefill_replay
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k31.py
@@ -225,10 +225,6 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp_path) -> None:
-# Named prefill buckets: the aggregated role's opt-in to the DSA padded prefill graph.
-_NAMED_BUCKETS = {"prefill_graph_capture_sizes": [256, 1024, 4096]}
@@ -256,55 +252,42 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp_path) -> None:
-        ({"disaggregation_mode": "decode", **_NAMED_BUCKETS}, False, False),
-        # Opt-in only: naming no buckets stays eager, and a cap alone names none.
-        ({"disaggregation_mode": "null"}, False, False),
diff -- python/tokenspeed/runtime/layers/attention/configs/dsa.py
@@ -152,17 +152,14 @@ def dsa_padded_prefill_replay(
-    off), and on the aggregated role when the launch names its bucket ladder
-    (``--prefill-graph-capture-token-sizes``) and leaves
-    ``--enable-mixed-batch`` off, so every replayed round is a pure extend.
+    off), and on the aggregated role with ``--enable-mixed-batch`` off, so
+    every replayed round is a pure extend (no test covers decode rows inside
+    the narrowed break). ``--disable-prefill-graph`` turns it off.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k31.py` modified +22/-43
  - runtime: `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-7
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3130 - fix(kimi-k25): derive the absorbed MLA weights under dummy loading

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3130
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k25.py`；关联提交 `d0023a902c27`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+35/-1，可读 patch 66 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k25.py` modified +5/-0 (5 lines); hunks: -184,6 +184,11 @@ def forward(; symbols: forward, post_load_weights, load_weights，涉及 `forward, post_load_weights, load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k25.py` modified +5/-0 (5 lines); hunks: -184,6 +184,11 @@ def forward(; symbols: forward, post_load_weights, load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k25.py
@@ -184,6 +184,11 @@ def forward(
+    def post_load_weights(self) -> None:
+        """Prepare text-model derived weights for loaders that skip checkpoints."""
+        if self.language_model is not None:
+            self.language_model.post_load_weights()
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k25.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k25.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3199 - perf(kimi-k3): release the B5-8 decode experts early and prefetch the next weights into L2

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3199
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_dspark_capture.py` 等 7 个文件；关联提交 `4dc2184fe2f0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1079/-79，可读 patch 1717 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-6 (43 lines); hunks: -206,6 +206,7; -893,6 +894,16 @@ def o_proj_input(; symbols: o_proj_input, decode_weights, _sliced_scratch，涉及 `o_proj_input, decode_weights, _sliced_scratch`；`python/tokenspeed/runtime/models/kimi_k31.py` modified +18/-0 (18 lines); hunks: -408,6 +408,24 @@ def o_proj_input(; symbols: o_proj_input, decode_weights, _attend，涉及 `o_proj_input, decode_weights, _attend`；`test/runtime/test_kimi_k3_decode_chain.py` modified +110/-3 (113 lines); hunks: -241,9 +241,11 @@ def _weight(tag: str) -> SimpleNamespace:; -345,6 +347,7 @@ def _bindable(; symbols: _weight, _decoder, _bindable, test_binding_hands_each_moe_layer_its_own_weights，涉及 `_weight, _decoder, _bindable`；`test/runtime/test_kimi_k31.py` modified +36/-0 (36 lines); hunks: -812,6 +812,42 @@ def gather_prefill_topk(selection, selection_lens):; symbols: gather_prefill_topk, test_a_k31_decode_step_reads_its_query_and_index_projections, test_k31_layers_take_the_attention_iris_state，涉及 `gather_prefill_topk, test_a_k31_decode_step_reads_its_query_and_index_projections, test_k31_layers_take_the_attention_iris_state`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-6 (43 lines); hunks: -206,6 +206,7; -893,6 +894,16 @@ def o_proj_input(; symbols: o_proj_input, decode_weights, _sliced_scratch
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +18/-0 (18 lines); hunks: -408,6 +408,24 @@ def o_proj_input(; symbols: o_proj_input, decode_weights, _attend
  - `test/runtime/test_kimi_k3_decode_chain.py` modified +110/-3 (113 lines); hunks: -241,9 +241,11 @@ def _weight(tag: str) -> SimpleNamespace:; -345,6 +347,7 @@ def _bindable(; symbols: _weight, _decoder, _bindable, test_binding_hands_each_moe_layer_its_own_weights
  - `test/runtime/test_kimi_k31.py` modified +36/-0 (36 lines); hunks: -812,6 +812,42 @@ def gather_prefill_topk(selection, selection_lens):; symbols: gather_prefill_topk, test_a_k31_decode_step_reads_its_query_and_index_projections, test_k31_layers_take_the_attention_iris_state
  - `test/runtime/test_kimi_k3_dspark_capture.py` modified +1/-0 (1 lines); hunks: -193,6 +193,7 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):; symbols: mix
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -206,6 +206,7 @@
+        KimiK3DecodeMoE,
@@ -893,6 +894,16 @@ def o_proj_input(
+    def decode_weights(self) -> tuple[torch.Tensor, ...]:
+        """The weights one decode step reads, in reading order.
+        The packed [q_a | kv_a | gate] projection, q_b, the absorbed key and
+        value projections (once derived) and the o-projection.
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -408,6 +408,24 @@ def o_proj_input(
+    def decode_weights(self) -> tuple[torch.Tensor, ...]:
+        """The weights one decode step reads, in reading order.
+        The packed [q_a | kv_a | gate] projection, q_b with the index query
+        projection, the index key and head-weight projections, the absorbed key
+        and value projections (once derived) and the o-projection.
+        """
diff -- test/runtime/test_kimi_k3_decode_chain.py
@@ -241,9 +241,11 @@ def _weight(tag: str) -> SimpleNamespace:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-6; `python/tokenspeed/runtime/models/kimi_k31.py` modified +18/-0
  - tests: `test/runtime/test_kimi_k3_decode_chain.py` modified +110/-3; `test/runtime/test_kimi_k31.py` modified +36/-0; `test/runtime/test_kimi_k3_dspark_capture.py` modified +1/-0; `test/runtime/test_kimi_k3_eagle3.py` modified +1/-0; `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_eagle3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3206 - perf(dsa): fuse the Kimi-K3.1 decode indexer tail and its index query quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3206
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `b52a237b43b1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+3433/-92，可读 patch 3798 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +52/-0 (52 lines); hunks: -48,6 +48,7; -210,6 +211,51 @@ def _scorers_take_fp8_index_queries(indexer: KimiK31Indexer...; symbols: _scorers_take_fp8_index_queries, _fused_decode_topk_solution, KimiK31SparseMLAAttention, __init__，涉及 `_scorers_take_fp8_index_queries, _fused_decode_topk_solution, KimiK31SparseMLAAttention`；`test/runtime/test_kimi_k31.py` modified +228/-0 (228 lines); hunks: -580,6 +580,57 @@ def test_the_index_k_write_applies_the_deferred_key_norm(in...; -1415,6 +1466,98 @@ def test_decode_topk_keeps_the_best_topk_of_a_longer_hist...; symbols: test_the_index_k_write_applies_the_deferred_key_norm, test_the_index_k_write_can_quantize_the_index_query_in_its_launch, _indexer_attention, test_decode_topk_keeps_the_best_topk_of_a_longer_history，涉及 `test_the_index_k_write_applies_the_deferred_key_norm, test_the_index_k_write_can_quantize_the_index_query_in_its_launch, _indexer_attention`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +52/-0 (52 lines); hunks: -48,6 +48,7; -210,6 +211,51 @@ def _scorers_take_fp8_index_queries(indexer: KimiK31Indexer...; symbols: _scorers_take_fp8_index_queries, _fused_decode_topk_solution, KimiK31SparseMLAAttention, __init__
  - `test/runtime/test_kimi_k31.py` modified +228/-0 (228 lines); hunks: -580,6 +580,57 @@ def test_the_index_k_write_applies_the_deferred_key_norm(in...; -1415,6 +1466,98 @@ def test_decode_topk_keeps_the_best_topk_of_a_longer_hist...; symbols: test_the_index_k_write_applies_the_deferred_key_norm, test_the_index_k_write_can_quantize_the_index_query_in_its_launch, _indexer_attention, test_decode_topk_keeps_the_best_topk_of_a_longer_history
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -48,6 +48,7 @@
+from tokenspeed_kernel.ops.attention.dsa import cute_dsl as dsa_cute_dsl
@@ -210,6 +211,51 @@ def _scorers_take_fp8_index_queries(indexer: KimiK31Indexer) -> bool:
+def _fused_decode_topk_solution(indexer: KimiK31Indexer) -> str | None:
+    """``"cute_dsl"`` where the fused decode top-k serves this indexer, else None.
+    It serves BF16 queries, and the E4M3 ones the index-K write quantizes, over
+    a packed ``fp8_scaled`` plane, 1-8 rows per request, and is pinned only
diff -- test/runtime/test_kimi_k31.py
@@ -580,6 +580,57 @@ def test_the_index_k_write_applies_the_deferred_key_norm(index_k_format) -> None
+@requires_gpu
+def test_the_index_k_write_can_quantize_the_index_query_in_its_launch() -> None:
+    """The fused write matches the separate write and query quantization.
+    It leaves the plane as the separate deferred-norm write does, foreign slots
+    included, and returns the separate quantization of the same rows' index
+    queries.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +52/-0
  - tests: `test/runtime/test_kimi_k31.py` modified +228/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3239 - refactor(models): build the K3 DSpark draft layer on DFlashDecoderLayer's construction hooks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3239
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`；关联提交 `93c813885a0e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+152/-111，可读 patch 368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +23/-40 (63 lines); hunks: -59,7 +59,6; -68,6 +67,7; symbols: apply_latent_rope, K3DSparkDecoderLayer, __init__，涉及 `apply_latent_rope, K3DSparkDecoderLayer, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +23/-40 (63 lines); hunks: -59,7 +59,6; -68,6 +67,7; symbols: apply_latent_rope, K3DSparkDecoderLayer, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -59,7 +59,6 @@
-from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
@@ -68,6 +67,7 @@
+from tokenspeed.runtime.models.dflash import DFlashDecoderLayer
@@ -202,7 +202,7 @@ def apply_latent_rope(
-class K3DSparkDecoderLayer(nn.Module):
+class K3DSparkDecoderLayer(DFlashDecoderLayer):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +23/-40
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3238 - perf(kimi-k31): project the indexer keys in the decode chain's input projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3238
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_decode_chain.py`；关联提交 `e3fd3804ce34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+631/-159，可读 patch 1284 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +146/-28 (174 lines); hunks: -43,6 +43,7; -133,11 +134,17 @@ def __init__(self, config: KimiLinearConfig, *, prefix: st...; symbols: __init__, fuse_key_weight_projections, forward, from_key_weights，涉及 `__init__, fuse_key_weight_projections, forward`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +61/-31 (92 lines); hunks: -904,6 +904,20 @@ def decode_weights(self) -> tuple[torch.Tensor, ...]:; -1863,6 +1877,20 @@ def decode_weights(self) -> tuple[torch.Tensor, ...]:; symbols: decode_weights, decode_projection_parts, pack_decode_projection, _sliced_scratch，涉及 `decode_weights, decode_projection_parts, pack_decode_projection`；`test/runtime/test_kimi_k31.py` modified +254/-60 (314 lines); hunks: -521,9 +521,17 @@ def test_bf16_index_k_plane_keeps_the_keys_unquantized() ->...; -537,9 +545,9 @@ def test_the_index_k_write_applies_the_deferred_key_norm(ind...; symbols: test_bf16_index_k_plane_keeps_the_keys_unquantized, test_the_index_k_write_applies_the_deferred_key_norm，涉及 `test_bf16_index_k_plane_keeps_the_keys_unquantized, test_the_index_k_write_applies_the_deferred_key_norm`；`test/runtime/test_kimi_k3_decode_chain.py` modified +85/-0 (85 lines); hunks: -833,6 +833,91 @@ def test_an_unsupported_attention_keeps_only_the_moe_chain(...; symbols: test_an_unsupported_attention_keeps_only_the_moe_chain, _dsa_attention, weight, test_a_dsa_layer_binds_its_projection_packed_with_the_index_keys，涉及 `test_an_unsupported_attention_keeps_only_the_moe_chain, _dsa_attention, weight`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +146/-28 (174 lines); hunks: -43,6 +43,7; -133,11 +134,17 @@ def __init__(self, config: KimiLinearConfig, *, prefix: st...; symbols: __init__, fuse_key_weight_projections, forward, from_key_weights
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +61/-31 (92 lines); hunks: -904,6 +904,20 @@ def decode_weights(self) -> tuple[torch.Tensor, ...]:; -1863,6 +1877,20 @@ def decode_weights(self) -> tuple[torch.Tensor, ...]:; symbols: decode_weights, decode_projection_parts, pack_decode_projection, _sliced_scratch
  - `test/runtime/test_kimi_k31.py` modified +254/-60 (314 lines); hunks: -521,9 +521,17 @@ def test_bf16_index_k_plane_keeps_the_keys_unquantized() ->...; -537,9 +545,9 @@ def test_the_index_k_write_applies_the_deferred_key_norm(ind...; symbols: test_bf16_index_k_plane_keeps_the_keys_unquantized, test_the_index_k_write_applies_the_deferred_key_norm
  - `test/runtime/test_kimi_k3_decode_chain.py` modified +85/-0 (85 lines); hunks: -833,6 +833,91 @@ def test_an_unsupported_attention_keeps_only_the_moe_chain(...; symbols: test_an_unsupported_attention_keeps_only_the_moe_chain, _dsa_attention, weight, test_a_dsa_layer_binds_its_projection_packed_with_the_index_keys
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -43,6 +43,7 @@
+from collections.abc import Callable
@@ -133,11 +134,17 @@ def __init__(self, config: KimiLinearConfig, *, prefix: str) -> None:
-        """Stack ``wk`` and ``weights_proj`` into one ``[index_head_dim +
-        index_n_heads, hidden]`` weight. The two parameters become views of
-        its rows, so later in-place weight loads keep it current. Bitwise
-        numerics keep the two planned GEMMs."""
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -904,6 +904,20 @@ def decode_weights(self) -> tuple[torch.Tensor, ...]:
+    def decode_projection_parts(self) -> tuple[torch.Tensor, ...]:
+        """The weights stacked row-wise into the decode chain's input projection.
+        In output order: the packed [q_a | kv_a | gate] projection alone.
+        """
+        return (self.fused_qkv_a_proj_with_mqa.weight,)
+    def pack_decode_projection(self) -> torch.Tensor:
diff -- test/runtime/test_kimi_k31.py
@@ -521,9 +521,17 @@ def test_bf16_index_k_plane_keeps_the_keys_unquantized() -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +146/-28; `python/tokenspeed/runtime/models/kimi_k3.py` modified +61/-31
  - tests: `test/runtime/test_kimi_k31.py` modified +254/-60; `test/runtime/test_kimi_k3_decode_chain.py` modified +85/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_decode_chain.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3269 - perf(kimi-k31): run the DSA decode front in one cluster launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3269
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；关联提交 `7ee282d7d84d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+1826/-15，可读 patch 2052 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +196/-8 (204 lines); hunks: -60,7 +60,11; -89,6 +93,9; symbols: KimiK31Indexer, _fused_decode_topk_solution, _decode_front_kernel, KimiK31SparseMLAAttention，涉及 `KimiK31Indexer, _fused_decode_topk_solution, _decode_front_kernel`；`test/runtime/test_kimi_k31.py` modified +286/-3 (289 lines); hunks: -2078,9 +2078,11 @@ def _k31_attention_stack(; -2148,7 +2150,7 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, decode, test_only_a_decode_chain_round_takes_the_decode_front，涉及 `_k31_attention_stack, decode, test_only_a_decode_chain_round_takes_the_decode_front`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0 (1 lines); hunks: -406,6 +406,7 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate，涉及 `test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +196/-8 (204 lines); hunks: -60,7 +60,11; -89,6 +93,9; symbols: KimiK31Indexer, _fused_decode_topk_solution, _decode_front_kernel, KimiK31SparseMLAAttention
  - `test/runtime/test_kimi_k31.py` modified +286/-3 (289 lines); hunks: -2078,9 +2078,11 @@ def _k31_attention_stack(; -2148,7 +2150,7 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, decode, test_only_a_decode_chain_round_takes_the_decode_front
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0 (1 lines); hunks: -406,6 +406,7 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -60,7 +60,11 @@
-from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
+from tokenspeed.runtime.execution.breakable_cuda_graph import (
+    break_point,
+    is_breakable_capture_active,
+)
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
diff -- test/runtime/test_kimi_k31.py
@@ -2078,9 +2078,11 @@ def _k31_attention_stack(
+    q_lora_rank: int = 128,
-    router, at TP8's 12 local heads and K3's latent geometry.
+    router, at TP8's 12 local heads and K3's latent geometry (a narrow q
+    latent unless ``q_lora_rank`` asks for the checkpoint's 1536).
@@ -2148,7 +2150,7 @@ def _k31_attention_stack(
-        q_lora_rank=128,
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -406,6 +406,7 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +196/-8
  - tests: `test/runtime/test_kimi_k31.py` modified +286/-3; `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3276 - perf(dspark): shard the K3 draft's context projection and fuse its KV writes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3276
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_dspark_context_projection.py`, `test/runtime/test_kimi_k3_dspark_model.py`；关联提交 `b9623586f320`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1282/-205，可读 patch 1911 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +195/-50 (245 lines); hunks: -26,9 +26,11; -42,6 +44,10; symbols: _attn, project_latent_rows, project_latent_kv, __init__，涉及 `_attn, project_latent_rows, project_latent_kv`；`test/runtime/test_kimi_k3_dspark_context_projection.py` added +271/-0 (271 lines); hunks: -0,0 +1,271; symbols: _draft, _checkpoint, _bf16_steps_apart, ordered，涉及 `_draft, _checkpoint, _bf16_steps_apart`；`test/runtime/test_kimi_k3_dspark_model.py` modified +148/-34 (182 lines); hunks: -2,9 +2,9; -490,40 +490,154 @@ def test_k3_per_tap_projection_uses_local_checkpoint_colu...; symbols: test_k3_per_tap_projection_uses_local_checkpoint_columns, _tiny_draft, _LatentPool, __init__，涉及 `test_k3_per_tap_projection_uses_local_checkpoint_columns, _tiny_draft, _LatentPool`；`test/runtime/test_kimi_k3_dspark_capture.py` modified +1/-1 (2 lines); hunks: -171,7 +171,7 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):; symbols: mix，涉及 `mix`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +195/-50 (245 lines); hunks: -26,9 +26,11; -42,6 +44,10; symbols: _attn, project_latent_rows, project_latent_kv, __init__
  - `test/runtime/test_kimi_k3_dspark_context_projection.py` added +271/-0 (271 lines); hunks: -0,0 +1,271; symbols: _draft, _checkpoint, _bf16_steps_apart, ordered
  - `test/runtime/test_kimi_k3_dspark_model.py` modified +148/-34 (182 lines); hunks: -2,9 +2,9; -490,40 +490,154 @@ def test_k3_per_tap_projection_uses_local_checkpoint_colu...; symbols: test_k3_per_tap_projection_uses_local_checkpoint_columns, _tiny_draft, _LatentPool, __init__
  - `test/runtime/test_kimi_k3_dspark_capture.py` modified +1/-1 (2 lines); hunks: -171,7 +171,7 @@ def mix(prefix, residual, proj, norm, num_blocks, **kwargs):; symbols: mix
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -26,9 +26,11 @@
-concatenated, projected by ``context_proj``, and written into the draft's own
-latent KV cache; the block's queries are one anchor token plus mask tokens, and
-the intra-block token dependence comes entirely from the rank-256 Markov head.
+concatenated, projected by ``context_proj`` (column-parallel over attention TP,
+gathered before its output norm), and written into the draft's own latent KV
+cache in one launch for all layers; the block's queries are one anchor token
diff -- test/runtime/test_kimi_k3_dspark_context_projection.py
@@ -0,0 +1,271 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_kimi_k3_dspark_model.py
@@ -2,9 +2,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +195/-50
  - tests: `test/runtime/test_kimi_k3_dspark_context_projection.py` added +271/-0; `test/runtime/test_kimi_k3_dspark_model.py` modified +148/-34; `test/runtime/test_kimi_k3_dspark_capture.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_dspark_context_projection.py`, `test/runtime/test_kimi_k3_dspark_model.py`, `test/runtime/test_kimi_k3_dspark_capture.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3196 - ci(amd): add Kimi-K3.1 Pro workflows

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3196
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`；关联提交 `b2d698a13474`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+512/-1，可读 patch 545 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +74/-0 (74 lines); hunks: -0,0 +1,74。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +74/-0 (74 lines); hunks: -0,0 +1,74
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -0,0 +1,74 @@
+api_version: ci.tokenspeed.io/v1
+# Accuracy coverage for the TP8/EP1 placement and its gfx950 A8W4 SiTU MoE
+# kernel. That kernel quantizes activations to FP8, so it is the config where a
+# numerics regression would show up first -- and it shipped with one:
+# the MoE combine wrote to a freshly allocated tensor instead of the caller's
+# output buffer, and the model emitted repetition loops and wrong arithmetic
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +74/-0
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3327 - perf(kimi-k31): select a DSA decode round's top-k beside the query absorption

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3327
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `9a6150f20990`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+223/-24，可读 patch 372 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +20/-13 (33 lines); hunks: -52,6 +52,7; -80,6 +81,7; symbols: __init__, _sparse_attention, KimiK31ForConditionalGeneration，涉及 `__init__, _sparse_attention, KimiK31ForConditionalGeneration`；`test/runtime/test_kimi_k31.py` modified +174/-1 (175 lines); hunks: -39,6 +39,7; -2079,6 +2080,7 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, decode, test_decode_rounds_fork_the_top_k_only_on_nvidia, test_a_decode_round_selects_top_k_beside_the_query_absorption，涉及 `_k31_attention_stack, decode, test_decode_rounds_fork_the_top_k_only_on_nvidia`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +20/-13 (33 lines); hunks: -52,6 +52,7; -80,6 +81,7; symbols: __init__, _sparse_attention, KimiK31ForConditionalGeneration
  - `test/runtime/test_kimi_k31.py` modified +174/-1 (175 lines); hunks: -39,6 +39,7; -2079,6 +2080,7 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, decode, test_decode_rounds_fork_the_top_k_only_on_nvidia, test_a_decode_round_selects_top_k_beside_the_query_absorption
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -52,6 +52,7 @@
+from tokenspeed_kernel.platform import current_platform
@@ -80,6 +81,7 @@
+from tokenspeed.runtime.utils.cuda_stream import StreamFork
@@ -433,6 +435,10 @@ def __init__(
+        # NVIDIA only: on AMD the forked round was not bit-identical to one stream.
+        self.decode_topk_fork = StreamFork(
diff -- test/runtime/test_kimi_k31.py
@@ -39,6 +39,7 @@
+from tokenspeed_kernel.platform import current_platform
@@ -2079,6 +2080,7 @@ def _k31_attention_stack(
+    alt_stream: torch.cuda.Stream | None = None,
@@ -2181,7 +2183,7 @@ def _k31_attention_stack(
-                alt_stream=None,
+                alt_stream=alt_stream,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +20/-13
  - tests: `test/runtime/test_kimi_k31.py` modified +174/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3378 - fix(kimi): answer stores_capture_taps from the multimodal wrappers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3378
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k25.py`, `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `df646c9c9fb7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+65/-0，可读 patch 100 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k25.py` modified +9/-0 (9 lines); hunks: -33,6 +33,7; -266,6 +267,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]...; symbols: set_dflash_layers_to_capture, stores_capture_taps, get_input_embeddings，涉及 `set_dflash_layers_to_capture, stores_capture_taps, get_input_embeddings`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +8/-0 (8 lines); hunks: -5515,6 +5515,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[in...; symbols: set_dflash_layers_to_capture, stores_capture_taps, set_target_context_capture，涉及 `set_dflash_layers_to_capture, stores_capture_taps, set_target_context_capture`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k25.py` modified +9/-0 (9 lines); hunks: -33,6 +33,7; -266,6 +267,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]...; symbols: set_dflash_layers_to_capture, stores_capture_taps, get_input_embeddings
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +8/-0 (8 lines); hunks: -5515,6 +5515,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[in...; symbols: set_dflash_layers_to_capture, stores_capture_taps, set_target_context_capture
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k25.py
@@ -33,6 +33,7 @@
+from tokenspeed.runtime.execution.context import ForwardContext
@@ -266,6 +267,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
+    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
+        """Whether the language model's forward stores the draft's taps itself."""
+        if self.language_model is None:
+            raise AttributeError(
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -5515,6 +5515,14 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
+    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
+        """Whether the language model's forward stores the draft's taps itself."""
+        if self.language_model is None:
+            raise AttributeError(
+                "Kimi-K3 encoder-only mode cannot capture target hidden states."
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k25.py` modified +9/-0; `python/tokenspeed/runtime/models/kimi_k3.py` modified +8/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k25.py`, `python/tokenspeed/runtime/models/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3207 - perf(kimi-k3): fuse large attention-DP input projections with vendored front programs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3207
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_latent_front.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_ffi_checks.h`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_kernel.cu` 等 10 个文件；关联提交 `04ab2e08b6b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+5922/-22，可读 patch 2379 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +36/-5 (41 lines); hunks: -88,6 +88,7; -3114,6 +3115,26 @@ def _forward_attn_dp(; symbols: _forward_attn_dp，涉及 `_forward_attn_dp`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_kernel.cu` added +1852/-0 (1852 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_b36cca5dfbea2e45cbac_kernel.cu` added +1840/-0 (1840 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_latent_front.py` added +623/-0 (623 lines); hunks: -0,0 +1,623; symbols: m_tiles_for, front_n_tiles, front_split_plan, front_evict_first，涉及 `m_tiles_for, front_n_tiles, front_split_plan`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +36/-5 (41 lines); hunks: -88,6 +88,7; -3114,6 +3115,26 @@ def _forward_attn_dp(; symbols: _forward_attn_dp
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_kernel.cu` added +1852/-0 (1852 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_b36cca5dfbea2e45cbac_kernel.cu` added +1840/-0 (1840 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_latent_front.py` added +623/-0 (623 lines); hunks: -0,0 +1,623; symbols: m_tiles_for, front_n_tiles, front_split_plan, front_evict_first
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_binding.cu` added +339/-0 (339 lines); hunks: -0,0 +1,339
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -88,6 +88,7 @@
+    try_latent_moe_input_projections,
@@ -3114,6 +3115,26 @@ def _forward_attn_dp(
+        # The fused front runs before the fork scope: the scope's fork event is
+        # recorded at entry, so an auxiliary branch is only ordered after work
+        # enqueued on main before this point, and the shared down projection on
+        # the branch below reads the front's shared_activated.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_latent_front.py
@@ -0,0 +1,623 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_binding.cu
@@ -0,0 +1,339 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +36/-5; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_kernel.cu` added +1852/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_b36cca5dfbea2e45cbac_kernel.cu` added +1840/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/kimi3_latent_front.py` added +623/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_14ba3299b6dbce540fa9_binding.cu` added +339/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/kimi3_latent_front/cake_kimi_k3_latent_moe_b36cca5dfbea2e45cbac_binding.cu` added +339/-0
  - tests: `test/runtime/test_kimi_k3_latent_front.py` added +279/-0; `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_latent_front_cuda.py` added +173/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_latent_front.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_kimi3_latent_front_cuda.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3082 - feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3082
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py`, `test/runtime/test_kimi_k31.py` 等 12 个文件；关联提交 `9159a6443d84`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 120 个文件，+10011/-878，可读 patch 14999 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-1 (38 lines); hunks: -2053,8 +2053,12 @@ def prepare_k3_all_reduce_buffers(; -2084,6 +2088,7 @@ def prepare_group(; symbols: prepare_k3_all_reduce_buffers, prepare_group，涉及 `prepare_k3_all_reduce_buffers, prepare_group`；`python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-0 (30 lines); hunks: -50,6 +50,7; -410,6 +411,9 @@ def __init__(; symbols: __init__, _gather_prefill_topk_rows, kvp_decode_exchange_bytes, precomputable_qkv_a_weight，涉及 `__init__, _gather_prefill_topk_rows, kvp_decode_exchange_bytes`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +16/-5 (21 lines); hunks: -40,7 +40,11; -366,13 +370,20 @@ def replay_kda(self) -> bool:; symbols: replay_kda, workspace_bytes，涉及 `replay_kda, workspace_bytes`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +458/-58 (516 lines); hunks: -68,6 +68,15 @@ def _attention_format_signature(**roles: torch.Tensor):; -179,6 +188,13 @@ def _blockscaled_signature_and_scales(; symbols: _attention_format_signature, _selects, dsa_interleave_rope, _blockscaled_signature_and_scales，涉及 `_attention_format_signature, _selects, dsa_interleave_rope`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-1 (38 lines); hunks: -2053,8 +2053,12 @@ def prepare_k3_all_reduce_buffers(; -2084,6 +2088,7 @@ def prepare_group(; symbols: prepare_k3_all_reduce_buffers, prepare_group
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-0 (30 lines); hunks: -50,6 +50,7; -410,6 +411,9 @@ def __init__(; symbols: __init__, _gather_prefill_topk_rows, kvp_decode_exchange_bytes, precomputable_qkv_a_weight
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +16/-5 (21 lines); hunks: -40,7 +40,11; -366,13 +370,20 @@ def replay_kda(self) -> bool:; symbols: replay_kda, workspace_bytes
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +458/-58 (516 lines); hunks: -68,6 +68,15 @@ def _attention_format_signature(**roles: torch.Tensor):; -179,6 +188,13 @@ def _blockscaled_signature_and_scales(; symbols: _attention_format_signature, _selects, dsa_interleave_rope, _blockscaled_signature_and_scales
  - `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-0 (62 lines); hunks: -2,6 +2,7; -11,6 +12,8; symbols: _plan, test_replay_verify_workspace_reserves_conv_rows_and_payloads, test_the_amd_kvp_prefill_reserves_its_gather_workspace, on
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2053,8 +2053,12 @@ def prepare_k3_all_reduce_buffers(
+    pull_exchange_max_bytes: int = 0,
-    """Prepare and retain each node-local group's Iris buffers before capture."""
+    """Prepare and retain each node-local group's Iris buffers before capture.
+    ``pull_exchange_max_bytes`` sizes the attention group's pull exchange for
+    the KVP decode's gathers and records exchange (zero omits it)."""
@@ -2084,6 +2088,7 @@ def prepare_group(
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -50,6 +50,7 @@
+from tokenspeed_kernel.ops.attention.dsa import dsa_decode_dcp_records_workspace_bytes
@@ -410,6 +411,9 @@ def __init__(
+        # No K3.1 drafter reads the target's top-k, so KVP decode can select
+        # each rank's share as local slots.
+        self.owned_decode_topk = True
@@ -457,6 +461,32 @@ def _gather_prefill_topk_rows(
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -40,7 +40,11 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-1; `python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +16/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +458/-58; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +36/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py` modified +12/-7
  - tests: `test/runtime/test_kimi_k3_cache_spec.py` modified +62/-0; `test/runtime/test_kimi_k31.py` modified +24/-22
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_cache_spec.py`, `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3419 - perf(k3): sum a wide o-projection in the multimem staging buffer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3419
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `3dc01f36fc0f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+390/-11，可读 patch 547 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-2 (56 lines); hunks: -43,6 +43,7; -138,6 +139,9 @@ class K3AttnComm:; symbols: K3AttnComm, __init__, prepare_staged_projection, acquire_projection_output，涉及 `K3AttnComm, __init__, prepare_staged_projection`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0 (5 lines); hunks: -4862,10 +4862,13 @@ def prepare_communication_runtime(self, max_num_tokens:...; -4875,6 +4878,8 @@ def prepare_communication_runtime(self, max_num_tokens: in...; symbols: prepare_communication_runtime，涉及 `prepare_communication_runtime`；`test/runtime/test_kimi_k3_comm_arming.py` modified +112/-0 (112 lines); hunks: -689,5 +689,117 @@ def test_take_published_needs_an_iris_state():; symbols: test_take_published_needs_an_iris_state, _staged_projection_comm, test_staged_projection_window, test_staged_projection_reduce_returns_a_copy，涉及 `test_take_published_needs_an_iris_state, _staged_projection_comm, test_staged_projection_window`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-2 (56 lines); hunks: -43,6 +43,7; -138,6 +139,9 @@ class K3AttnComm:; symbols: K3AttnComm, __init__, prepare_staged_projection, acquire_projection_output
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0 (5 lines); hunks: -4862,10 +4862,13 @@ def prepare_communication_runtime(self, max_num_tokens:...; -4875,6 +4878,8 @@ def prepare_communication_runtime(self, max_num_tokens: in...; symbols: prepare_communication_runtime
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +112/-0 (112 lines); hunks: -689,5 +689,117 @@ def test_take_published_needs_an_iris_state():; symbols: test_take_published_needs_an_iris_state, _staged_projection_comm, test_staged_projection_window, test_staged_projection_reduce_returns_a_copy
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -43,6 +43,7 @@
+    multimem_view,
@@ -138,6 +139,9 @@ class K3AttnComm:
+    # The multimem staging group and row capacity of an o-projection past
+    # _MULTIMEM_AR_MIN_TOKENS rows (NVIDIA), or None.
+    staged_projection: ClassVar[tuple[str, int] | None] = None
@@ -197,6 +201,33 @@ def __init__(self, *, mapping, hidden_size: int) -> None:
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -4862,10 +4862,13 @@ def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
+        attn_comm: K3AttnComm | None = None
+            if attn_comm is None:
+                attn_comm = layer.k3_comm
@@ -4875,6 +4878,8 @@ def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
+        if attn_comm is not None:
+            prepared = attn_comm.prepare_staged_projection(max_num_tokens) or prepared
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -689,5 +689,117 @@ def test_take_published_needs_an_iris_state():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +54/-2; `python/tokenspeed/runtime/models/kimi_k3.py` modified +5/-0
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +112/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3184 - feat(k3.1): mxfp4 DSA index keys and a faster top-k on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3184
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `38228940914d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+1445/-244，可读 patch 3436 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +28/-10 (38 lines); hunks: -49,8 +49,13; -239,19 +244,24 @@ def _project_query(self, q_lora: torch.Tensor) -> torch.Te...; symbols: _project_query, _scorers_take_fp8_index_queries, _scorers_take_quantized_index_queries, __init__，涉及 `_project_query, _scorers_take_fp8_index_queries, _scorers_take_quantized_index_queries`；`test/runtime/test_kimi_k31.py` modified +6/-6 (12 lines); hunks: -1000,7 +1000,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_qu...; -1035,7 +1035,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_qu...; symbols: test_prefill_topk_split_scores_each_ranks_own_index_queries, test_configured_index_k_quantization_and_topk, test_k31_scores_an_fp8_scaled_plane_with_fp8_index_queries，涉及 `test_prefill_topk_split_scores_each_ranks_own_index_queries, test_configured_index_k_quantization_and_topk, test_k31_scores_an_fp8_scaled_plane_with_fp8_index_queries`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +28/-10 (38 lines); hunks: -49,8 +49,13; -239,19 +244,24 @@ def _project_query(self, q_lora: torch.Tensor) -> torch.Te...; symbols: _project_query, _scorers_take_fp8_index_queries, _scorers_take_quantized_index_queries, __init__
  - `test/runtime/test_kimi_k31.py` modified +6/-6 (12 lines); hunks: -1000,7 +1000,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_qu...; -1035,7 +1035,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_qu...; symbols: test_prefill_topk_split_scores_each_ranks_own_index_queries, test_configured_index_k_quantization_and_topk, test_k31_scores_an_fp8_scaled_plane_with_fp8_index_queries
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -49,8 +49,13 @@
+from tokenspeed_kernel.ops.attention.dsa import (
+    MXFP4_INDEX_QUERY_FORMAT,
+)
-from tokenspeed_kernel.ops.attention.dsa import dsa_decode_dcp_records_workspace_bytes
+from tokenspeed_kernel.ops.attention.dsa import (
+    dsa_decode_dcp_records_workspace_bytes,
diff -- test/runtime/test_kimi_k31.py
@@ -1000,7 +1000,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_queries(monkeypatch) ->
-    from tokenspeed.runtime.models.kimi_k31 import _scorers_take_fp8_index_queries
+    from tokenspeed.runtime.models.kimi_k31 import _scorers_take_quantized_index_queries
@@ -1035,7 +1035,7 @@ def test_prefill_topk_split_scores_each_ranks_own_index_queries(monkeypatch) ->
-    fp8_queries = _scorers_take_fp8_index_queries(indexer)
+    fp8_queries = _scorers_take_quantized_index_queries(indexer)
@@ -1405,7 +1405,7 @@ def test_configured_index_k_quantization_and_topk(tmp_path, phase) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +28/-10
  - tests: `test/runtime/test_kimi_k31.py` modified +6/-6
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3270 - perf(k3.1): support prefill graphs and mixed batches for KVP8

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3270
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k31.py`；关联提交 `16a2b307c807`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+176/-78，可读 patch 511 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k31.py` modified +4/-11 (15 lines); hunks: -282,8 +282,8 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp_...; -321,15 +321,11 @@ def test_dsa_spec_carries_the_padded_prefill_replay_admiss...; symbols: test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_spec_carries_the_padded_prefill_replay_admission, test_dsa_leaf_admits_prefill_graphs_only_under_padded_replay，涉及 `test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_spec_carries_the_padded_prefill_replay_admission, test_dsa_leaf_admits_prefill_graphs_only_under_padded_replay`；`python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +11/-9 (20 lines); hunks: -509,8 +509,8 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *, k...; -521,9 +521,11 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *,...; symbols: __init__, init_forward_metadata，涉及 `__init__, init_forward_metadata`；`python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-4 (8 lines); hunks: -192,14 +192,14 @@ def dsa_padded_prefill_replay(; symbols: dsa_padded_prefill_replay，涉及 `dsa_padded_prefill_replay`；`python/tokenspeed/runtime/layers/attention/dcp/placement.py` modified +5/-2 (7 lines); hunks: -80,11 +80,14 @@ def resolve_write_slots(; symbols: resolve_write_slots，涉及 `resolve_write_slots`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k31.py` modified +4/-11 (15 lines); hunks: -282,8 +282,8 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp_...; -321,15 +321,11 @@ def test_dsa_spec_carries_the_padded_prefill_replay_admiss...; symbols: test_kvp_launch_passes_the_full_attention_dcp_check, test_dsa_spec_carries_the_padded_prefill_replay_admission, test_dsa_leaf_admits_prefill_graphs_only_under_padded_replay
  - `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +11/-9 (20 lines); hunks: -509,8 +509,8 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *, k...; -521,9 +521,11 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *,...; symbols: __init__, init_forward_metadata
  - `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-4 (8 lines); hunks: -192,14 +192,14 @@ def dsa_padded_prefill_replay(; symbols: dsa_padded_prefill_replay
  - `python/tokenspeed/runtime/layers/attention/dcp/placement.py` modified +5/-2 (7 lines); hunks: -80,11 +80,14 @@ def resolve_write_slots(; symbols: resolve_write_slots
  - `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +1/-1 (2 lines); hunks: -764,7 +764,7 @@ def init_forward_metadata(; symbols: init_forward_metadata
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k31.py
@@ -282,8 +282,8 @@ def test_kvp_launch_passes_the_full_attention_dcp_check(tmp_path) -> None:
-        # A MIXED round would replay with decode rows in the narrowed break.
-        ({"disaggregation_mode": "null", "enable_mixed_batch": True}, False, False),
+        # A MIXED round replays with its decode rows in the narrowed break.
+        ({"disaggregation_mode": "null", "enable_mixed_batch": True}, False, True),
@@ -321,15 +321,11 @@ def test_dsa_spec_carries_the_padded_prefill_replay_admission(tmp_path) -> None:
-    # The disable flag or a mixed batch turns it off.
diff -- python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py
@@ -509,8 +509,8 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *, kernel_page_size: int
-        elif spec.padded_prefill_replay and platform.is_nvidia:
-            # K3.1 narrows padded replays to live rows; validated on NVIDIA only.
+        elif spec.padded_prefill_replay:
+            # K3.1 narrows padded replays to live rows.
@@ -521,9 +521,11 @@ def __init__(self, config: AttnConfig, spec: DSAConfig, *, kernel_page_size: int
-        # arm does, so prefill capture is off here too.
diff -- python/tokenspeed/runtime/layers/attention/configs/dsa.py
@@ -192,14 +192,14 @@ def dsa_padded_prefill_replay(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k31.py` modified +4/-11
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +11/-9; `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +4/-4; `python/tokenspeed/runtime/layers/attention/dcp/placement.py` modified +5/-2; `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +1/-1; `python/tokenspeed/runtime/utils/server_args.py` modified +2/-10
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3274 - perf(k3.1): faster decode at speculative verify widths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3274
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` 等 7 个文件；关联提交 `1073c86d66fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+1336/-95，可读 patch 2035 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +59/-10 (69 lines); hunks: -88,6 +88,8; -122,6 +124,7; symbols: forward, _output_norm, _o_proj_applies_output_norm, KimiLinearMoEGate，涉及 `forward, _output_norm, _o_proj_applies_output_norm`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +3/-2 (5 lines); hunks: -73,8 +73,9；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py` modified +234/-0 (234 lines); hunks: -24,13 +24,19; -180,3 +186,231 @@ def iris_k3moe_lamport_twoshot_topk(; symbols: iris_k3moe_lamport_twoshot_topk, _k3moe_routed_twoshot_program, _k3moe_shared_rs_program, iris_k3moe_lamport_twoshot_shared_rs，涉及 `iris_k3moe_lamport_twoshot_topk, _k3moe_routed_twoshot_program, _k3moe_shared_rs_program`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +107/-0 (107 lines); hunks: -108,6 +108,8; -2163,6 +2165,111 @@ def mv_weightless_rmsnorm_gated_sigmoid(; symbols: mv_weightless_rmsnorm_gated_sigmoid, _select_mv_rmsnorm_gated_sigmoid, mv_rmsnorm_gated_sigmoid_supported, mv_rmsnorm_gated_sigmoid，涉及 `mv_weightless_rmsnorm_gated_sigmoid, _select_mv_rmsnorm_gated_sigmoid, mv_rmsnorm_gated_sigmoid_supported`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +59/-10 (69 lines); hunks: -88,6 +88,8; -122,6 +124,7; symbols: forward, _output_norm, _o_proj_applies_output_norm, KimiLinearMoEGate
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +3/-2 (5 lines); hunks: -73,8 +73,9
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py` modified +234/-0 (234 lines); hunks: -24,13 +24,19; -180,3 +186,231 @@ def iris_k3moe_lamport_twoshot_topk(; symbols: iris_k3moe_lamport_twoshot_topk, _k3moe_routed_twoshot_program, _k3moe_shared_rs_program, iris_k3moe_lamport_twoshot_shared_rs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +107/-0 (107 lines); hunks: -108,6 +108,8; -2163,6 +2165,111 @@ def mv_weightless_rmsnorm_gated_sigmoid(; symbols: mv_weightless_rmsnorm_gated_sigmoid, _select_mv_rmsnorm_gated_sigmoid, mv_rmsnorm_gated_sigmoid_supported, mv_rmsnorm_gated_sigmoid
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +66/-10 (76 lines); hunks: -30,8 +30,13; -48,10 +53,12; symbols: _k3_lamport_numel, __init__, reduce_moe, _run_two_shot_topk
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -88,6 +88,8 @@
+    mv_rmsnorm_gated_sigmoid,
+    mv_rmsnorm_gated_sigmoid_supported,
@@ -122,6 +124,7 @@
+from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
@@ -1842,6 +1845,22 @@ def forward(
+        if self._o_proj_applies_output_norm(out_gate, projection_out):
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -73,8 +73,9 @@
-# Through 64 rows the replicated mix and gather tail beat row sharding (8x MI350X).
-_IRIS_ATTN_SHARDED_PREFIX_MIN_TOKENS = 72
+# Stays above the Iris K3 fused decode rows: a sharded prefix turns off the
+# replicated mix and gather tail.
+_IRIS_ATTN_SHARDED_PREFIX_MIN_TOKENS = 200
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py
@@ -24,13 +24,19 @@
+The gathered decode tail reads only its own column block of the shared
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +59/-10; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +3/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moe_reduce.py` modified +234/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +107/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +66/-10
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +8/-6; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py` modified +5/-3; `test/runtime/test_kimi_k3_comm_arming.py` modified +3/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3297 - feat(k3.1): support DSpark drafts on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3297
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`；关联提交 `d1005e69f50f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+991/-67，可读 patch 1371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +30/-10 (40 lines); hunks: -75,12 +75,34; -108,6 +130,11 @@ class K3DSparkAttention(DeepseekV3AttentionMLA):; symbols: _draft_all_reduce, _context_tap_owner_layer, K3DSparkAttention, __init__，涉及 `_draft_all_reduce, _context_tap_owner_layer, K3DSparkAttention`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +30/-10 (40 lines); hunks: -75,12 +75,34; -108,6 +130,11 @@ class K3DSparkAttention(DeepseekV3AttentionMLA):; symbols: _draft_all_reduce, _context_tap_owner_layer, K3DSparkAttention, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -75,12 +75,34 @@
+from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm
+from tokenspeed.runtime.utils.env import global_server_args_dict
+def _draft_all_reduce(hidden_states: torch.Tensor, tp_group) -> torch.Tensor:
+    """Sum a row-parallel ``[rows, hidden]`` output across ``tp_group``.
+    Rows within the target's Lamport windows reduce through its prepared
+    Iris state, which target and draft share in stream order; other widths
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +30/-10
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3298 - perf(k3.1): fuse MoE routing with the expert sort

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3298
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_latent_front.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` 等 7 个文件；关联提交 `87cd5514f517`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1532/-49，可读 patch 1909 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +87/-9 (96 lines); hunks: -92,6 +92,11; -2030,9 +2035,12 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; symbols: forward, _attnres_mlp_slot, __init__, _latent_input_projections，涉及 `forward, _attnres_mlp_slot, __init__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +565/-16 (581 lines); hunks: -36,34 +36,21 @@ def _float32_to_ordered_key(value):; -101,7 +88,43 @@ def _kimi3_sigmoid_bias_topk_kernel(; symbols: _float32_to_ordered_key, _kimi3_sigmoid_bias_topk_kernel, _kimi3_route_row，涉及 `_float32_to_ordered_key, _kimi3_sigmoid_bias_topk_kernel, _kimi3_route_row`；`tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` added +504/-0 (504 lines); hunks: -0,0 +1,504; symbols: _logits, _reference, _fused, _shared_down_inputs，涉及 `_logits, _reference, _fused`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +164/-1 (165 lines); hunks: -117,6 +117,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefix_...; -371,7 +372,12 @@ def reduce_partials(partials, actual_group):; symbols: up_proj_inject_ar, reduce_partials, gather_prefix, _Gate，涉及 `up_proj_inject_ar, reduce_partials, gather_prefix`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +87/-9 (96 lines); hunks: -92,6 +92,11; -2030,9 +2035,12 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; symbols: forward, _attnres_mlp_slot, __init__, _latent_input_projections
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +565/-16 (581 lines); hunks: -36,34 +36,21 @@ def _float32_to_ordered_key(value):; -101,7 +88,43 @@ def _kimi3_sigmoid_bias_topk_kernel(; symbols: _float32_to_ordered_key, _kimi3_sigmoid_bias_topk_kernel, _kimi3_route_row
  - `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` added +504/-0 (504 lines); hunks: -0,0 +1,504; symbols: _logits, _reference, _fused, _shared_down_inputs
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +164/-1 (165 lines); hunks: -117,6 +117,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefix_...; -371,7 +372,12 @@ def reduce_partials(partials, actual_group):; symbols: up_proj_inject_ar, reduce_partials, gather_prefix, _Gate
  - `test/runtime/test_kimi_k3_config.py` modified +2/-0 (2 lines); hunks: -212,6 +212,7 @@ def __init__(self, *args, **kwargs):; -1013,6 +1014,7 @@ def __init__(self, *args, **kwargs):; symbols: __init__, FakeSharedExperts, forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -92,6 +92,11 @@
+    kimi3_sigmoid_bias_topk_sorted,
+    kimi3_sorted_routing_accepts,
+    kimi3_sorted_routing_fuses_shared_down,
+    kimi3_sorted_routing_scratch,
+    kimi3_sorted_routing_supported,
@@ -2030,9 +2035,12 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py
@@ -36,34 +36,21 @@ def _float32_to_ordered_key(value):
-def _kimi3_sigmoid_bias_topk_kernel(
+def _kimi3_route_row(
-    topk_ids,
-    topk_weights,
-    ENABLE_PDL: tl.constexpr,
+    """Return the top-16 expert ids and route weights of the row at ``logits``."""
diff -- tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py
@@ -0,0 +1,504 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +87/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +565/-16
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` added +504/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +164/-1; `test/runtime/test_kimi_k3_config.py` modified +2/-0; `test/runtime/test_kimi_k3_latent_front.py` modified +1/-0; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_latent_front.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3483 - perf(k3): generalize shared-expert collectives and fused TP projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3483
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `7aa99bec7596`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+222/-111，可读 patch 843 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-11 (44 lines); hunks: -64,6 +64,7; -3424,14 +3425,11 @@ def _forward_attn_dp(; symbols: _forward_attn_dp, prepare_communication_runtime，涉及 `_forward_attn_dp, prepare_communication_runtime`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +6/-7 (13 lines); hunks: -37,6 +37,7; -620,7 +621,8 @@ def scope(**kwargs):; symbols: scope，涉及 `scope`；`test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` modified +2/-2 (4 lines); hunks: -139,7 +139,7 @@ def main():; -159,7 +159,7 @@ def main():; symbols: main，涉及 `main`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-11 (44 lines); hunks: -64,6 +64,7; -3424,14 +3425,11 @@ def _forward_attn_dp(; symbols: _forward_attn_dp, prepare_communication_runtime
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +6/-7 (13 lines); hunks: -37,6 +37,7; -620,7 +621,8 @@ def scope(**kwargs):; symbols: scope
  - `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` modified +2/-2 (4 lines); hunks: -139,7 +139,7 @@ def main():; -159,7 +159,7 @@ def main():; symbols: main
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -64,6 +64,7 @@
+    add3,
@@ -3424,14 +3425,11 @@ def _forward_attn_dp(
-                with fork.branch_after_main():
-                    shared_output = shared_communication.reduce_outputs(
-                        shared_output, num_tokens
-                    )
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -37,6 +37,7 @@
+from tokenspeed.runtime.layers.moe.latent import Kimi3LatentProjection
@@ -620,7 +621,8 @@ def scope(**kwargs):
-    up = mock.Mock(return_value=hidden + prefix)
+    up = Kimi3LatentProjection(4, 8, params_dtype=torch.bfloat16, solution="torch")
+    up.weight.data.normal_(std=0.1)
@@ -634,7 +636,7 @@ def scope(**kwargs):
diff -- test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py
@@ -139,7 +139,7 @@ def main():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-11
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +6/-7; `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_attn_dp.py`, `test/runtime/distributed/validate_kimi_k3_shared_expert_tp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3491 - perf(kimi-k3): add the residual to the shared partial beside the routed experts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3491
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `14f48bea4942`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+93/-12，可读 patch 209 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +31/-8 (39 lines); hunks: -521,9 +521,11 @@ class K3MoeTailComm:; -698,25 +700,47 @@ def up_proj_ag(; symbols: K3MoeTailComm, up_proj_ag, inject_residual, up_proj_inject_ar，涉及 `K3MoeTailComm, up_proj_ag, inject_residual`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0 (4 lines); hunks: -3615,6 +3615,10 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +36/-2 (38 lines); hunks: -96,21 +96,31 @@ def up_proj_ag(routed_latent, shared_shard, prefix_sum):; -163,7 +173,7 @@ def _run(*, graph_phase: bool, capture_mode: bool, num_token...; symbols: up_proj_ag, inject_residual, up_proj_inject_ar, _run，涉及 `up_proj_ag, inject_residual, up_proj_inject_ar`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +31/-8 (39 lines); hunks: -521,9 +521,11 @@ class K3MoeTailComm:; -698,25 +700,47 @@ def up_proj_ag(; symbols: K3MoeTailComm, up_proj_ag, inject_residual, up_proj_inject_ar
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0 (4 lines); hunks: -3615,6 +3615,10 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +36/-2 (38 lines); hunks: -96,21 +96,31 @@ def up_proj_ag(routed_latent, shared_shard, prefix_sum):; -163,7 +173,7 @@ def _run(*, graph_phase: bool, capture_mode: bool, num_token...; symbols: up_proj_ag, inject_residual, up_proj_inject_ar, _run
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -521,9 +521,11 @@ class K3MoeTailComm:
-    Stage 2 -- up_proj_inject_ar, for 33 or more tokens:
-        After the join, accumulate this rank's up-projection block into the
-        full shared-expert partial, then all-reduce the combined output.
+    Stage 2 -- inject_residual + up_proj_inject_ar, for 33 or more tokens:
+        Add the attention residual to this rank's block of the full
+        shared-expert partial in the shared-expert branch. After the join,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3615,6 +3615,10 @@ def forward(
+                elif not prefix_is_sharded and self.mapping.moe.tp_ep_size > 1:
+                    # Beside the routed experts instead of after the join.
+                    self.comm.inject_residual(shared_partial, prefix_sum)
+                    prefix_sum = None
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -96,21 +96,31 @@ def up_proj_ag(routed_latent, shared_shard, prefix_sum):
+    def inject_residual(shared_partial, prefix_sum):
+        assert fork.inside_scope and fork.inside_branch
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +31/-8; `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +36/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3545 - feat(k3.1): serve the released DSpark GQA draft at KVP1 and KVP8

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3545
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_cache_pool.py`, `test/runtime/test_kimi_k3_dspark_model.py`；关联提交 `2e172b892655`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1066/-225，可读 patch 2049 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +94/-5 (99 lines); hunks: -29,6 +29,11; -40,12 +45,14; symbols: _one_based_layers, KimiK3Recipe, target_group_ids, num_target_layers，涉及 `_one_based_layers, KimiK3Recipe, target_group_ids`；`python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +4/-25 (29 lines); hunks: -56,7 +56,7; -75,34 +75,13; symbols: _draft_all_reduce, _context_tap_owner_layer, _norm_with_allreduce, _finalize_hidden，涉及 `_draft_all_reduce, _context_tap_owner_layer, _norm_with_allreduce`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +23/-0 (23 lines); hunks: -767,8 +767,31 @@ def up_proj_inject_ar(; symbols: up_proj_inject_ar, draft_all_reduce，涉及 `up_proj_inject_ar, draft_all_reduce`；`test/runtime/test_kimi_k3_cache_pool.py` modified +194/-0 (194 lines); hunks: -228,5 +228,199 @@ def test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_targe...; symbols: test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena, test_kimi_k3_gqa_block_draft_kv_pages_join_the_full_attention_group, _kvp8, _pool_spec，涉及 `test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena, test_kimi_k3_gqa_block_draft_kv_pages_join_the_full_attention_group, _kvp8`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +94/-5 (99 lines); hunks: -29,6 +29,11; -40,12 +45,14; symbols: _one_based_layers, KimiK3Recipe, target_group_ids, num_target_layers
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +4/-25 (29 lines); hunks: -56,7 +56,7; -75,34 +75,13; symbols: _draft_all_reduce, _context_tap_owner_layer, _norm_with_allreduce, _finalize_hidden
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +23/-0 (23 lines); hunks: -767,8 +767,31 @@ def up_proj_inject_ar(; symbols: up_proj_inject_ar, draft_all_reduce
  - `test/runtime/test_kimi_k3_cache_pool.py` modified +194/-0 (194 lines); hunks: -228,5 +228,199 @@ def test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_targe...; symbols: test_kimi_k3_bf16_draft_uses_typed_view_over_fp8_target_arena, test_kimi_k3_gqa_block_draft_kv_pages_join_the_full_attention_group, _kvp8, _pool_spec
  - `test/runtime/test_kimi_k3_dspark_model.py` modified +1/-1 (2 lines); hunks: -387,7 +387,7 @@ def forward(self, hidden_states, residual):; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -29,6 +29,11 @@
+A draft's layers join the full-attention group: MLA latent planes for an MLA
+draft, K and V planes for a GQA (MHA) block draft. A GQA block draft whose
+every layer slides owns a sliding-window group instead, which retains only its
+window and which KVP leaves unsharded.
@@ -40,12 +45,14 @@
+from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -56,7 +56,7 @@
-from tokenspeed.runtime.distributed.comm_ops import all_gather, all_reduce
+from tokenspeed.runtime.distributed.comm_ops import all_gather
@@ -75,34 +75,13 @@
-from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm
+from tokenspeed.runtime.models.kimi_k3_comm import draft_all_reduce
-from tokenspeed.runtime.utils.env import global_server_args_dict
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -767,8 +767,31 @@ def up_proj_inject_ar(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +94/-5; `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +4/-25; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +23/-0
  - tests: `test/runtime/test_kimi_k3_cache_pool.py` modified +194/-0; `test/runtime/test_kimi_k3_dspark_model.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_cache_pool.py`, `test/runtime/test_kimi_k3_dspark_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3493 - perf(k3.1): fuse decode AttnRes mixes into the collectives on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3493
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` 等 7 个文件；关联提交 `f80d5eb73a42`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+1356/-102，可读 patch 2045 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +95/-18 (113 lines); hunks: -1005,6 +1005,19 @@ class _AttnResMixSpec:; -2895,6 +2908,7 @@ def _forward_amd(; symbols: _AttnResMixSpec, _AttentionPremix, _forward_amd, forward，涉及 `_AttnResMixSpec, _AttentionPremix, _forward_amd`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +491/-1 (492 lines); hunks: -25,7 +25,11; -35,6 +39,11; symbols: attnres_supported, _lamport_mailbox_shape, IrisAttnResState, heap_bytes，涉及 `attnres_supported, _lamport_mailbox_shape, IrisAttnResState`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +205/-16 (221 lines); hunks: -41,6 +41,9; -239,14 +242,16 @@ def _k3moe_mfma_send(; symbols: _k3moe_mfma_send, _k3moe_tile_gather_reduce, _k3moe_row_slots, _k3moe_row_missing，涉及 `_k3moe_mfma_send, _k3moe_tile_gather_reduce, _k3moe_row_slots`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +136/-22 (158 lines); hunks: -236,6 +236,9 @@ def kimi3_sigmoid_bias_topk(; -250,8 +253,10 @@ def _shared_down_block_n(rows: int) -> int:; symbols: kimi3_sigmoid_bias_topk, _shared_down_block_n, _sorted_scratch_words, _kimi3_sorted_routes，涉及 `kimi3_sigmoid_bias_topk, _shared_down_block_n, _sorted_scratch_words`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +95/-18 (113 lines); hunks: -1005,6 +1005,19 @@ class _AttnResMixSpec:; -2895,6 +2908,7 @@ def _forward_amd(; symbols: _AttnResMixSpec, _AttentionPremix, _forward_amd, forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +491/-1 (492 lines); hunks: -25,7 +25,11; -35,6 +39,11; symbols: attnres_supported, _lamport_mailbox_shape, IrisAttnResState, heap_bytes
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +205/-16 (221 lines); hunks: -41,6 +41,9; -239,14 +242,16 @@ def _k3moe_mfma_send(; symbols: _k3moe_mfma_send, _k3moe_tile_gather_reduce, _k3moe_row_slots, _k3moe_row_missing
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +136/-22 (158 lines); hunks: -236,6 +236,9 @@ def kimi3_sigmoid_bias_topk(; -250,8 +253,10 @@ def _shared_down_block_n(rows: int) -> int:; symbols: kimi3_sigmoid_bias_topk, _shared_down_block_n, _sorted_scratch_words, _kimi3_sorted_routes
  - `test/runtime/test_kimi_k3_attn_res.py` modified +156/-0 (156 lines); hunks: -735,6 +735,7 @@ def branch(self):; -874,6 +875,161 @@ def sliced_scratch(_, slot, num_tokens):; symbols: branch, sliced_scratch, test_attention_premix_carries_the_fast_mix_operands, test_premixed_attention_input_replaces_the_combine
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1005,6 +1005,19 @@ class _AttnResMixSpec:
+@dataclass
+class _AttentionPremix:
+    """A layer's fast-path AttnRes attention-input mix, ``attnres_combine``'s
+    operands, for the previous layer's MoE tail to apply as it gathers the
+    residual. ``out`` receives the mixed input if the tail did."""
+    weight: torch.Tensor
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py
@@ -25,7 +25,11 @@
+    _iris_lamport_push,
+    _iris_sanitize_lamport_bf16,
+    _iris_subgroup_any,
+    _iris_wait_lamport_slots,
@@ -35,6 +39,11 @@
+# Rows the fused Lamport two-shot serves.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py
@@ -41,6 +41,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +95/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +491/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +205/-16; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +136/-22; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +129/-11
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +156/-0; `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` modified +21/-7
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_attn_res.py`, `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3494 - perf(k3.1): Iris argmax exchange and fused DSpark/DSA GEMMs on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3494
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_comm_arming.py` 等 7 个文件；关联提交 `b2d9689393d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+1430/-58，可读 patch 2130 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +57/-12 (69 lines); hunks: -44,6 +44,7; -405,6 +406,9 @@ def __init__(; symbols: __init__, write_context_kv, load_weights, post_load_weights，涉及 `__init__, write_context_kv, load_weights`；`python/tokenspeed/runtime/models/kimi_k31.py` modified +33/-3 (36 lines); hunks: -57,7 +57,12; -750,18 +755,21 @@ def _attend(; symbols: _attend, _normalize_project_query, _takes_decode_front，涉及 `_attend, _normalize_project_query, _takes_decode_front`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-2 (33 lines); hunks: -2098,6 +2098,9 @@ def _attnres_scratch(; -2113,11 +2116,13 @@ def prepare_k3_all_reduce_buffers(; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers, prepare_group，涉及 `_attnres_scratch, prepare_k3_all_reduce_buffers, prepare_group`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +126/-1 (127 lines); hunks: -56,7 +56,7; -108,6 +108,8; symbols: mv_rmsnorm_gated_sigmoid, _select_mv_rmsnorm, mv_rmsnorm_supported, mv_rmsnorm，涉及 `mv_rmsnorm_gated_sigmoid, _select_mv_rmsnorm, mv_rmsnorm_supported`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +57/-12 (69 lines); hunks: -44,6 +44,7; -405,6 +406,9 @@ def __init__(; symbols: __init__, write_context_kv, load_weights, post_load_weights
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +33/-3 (36 lines); hunks: -57,7 +57,12; -750,18 +755,21 @@ def _attend(; symbols: _attend, _normalize_project_query, _takes_decode_front
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-2 (33 lines); hunks: -2098,6 +2098,9 @@ def _attnres_scratch(; -2113,11 +2116,13 @@ def prepare_k3_all_reduce_buffers(; symbols: _attnres_scratch, prepare_k3_all_reduce_buffers, prepare_group
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +126/-1 (127 lines); hunks: -56,7 +56,7; -108,6 +108,8; symbols: mv_rmsnorm_gated_sigmoid, _select_mv_rmsnorm, mv_rmsnorm_supported, mv_rmsnorm
  - `test/runtime/test_kimi_k3_dspark_model.py` modified +53/-7 (60 lines); hunks: -547,18 +547,31 @@ def kv_write_target(self, layer_id, slots, write_mask):; -579,13 +592,19 @@ def _chain_write(model, rows, positions, slots, planes, pl...; symbols: kv_write_target, _chain_write, test_the_one_launch_context_write_stores_the_per_layer_chains_bytes, test_context_kv_write_respects_dcp_ownership
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -44,6 +44,7 @@
+from tokenspeed_kernel.ops.gemm import mm as kernel_mm
@@ -405,6 +406,9 @@ def __init__(
+        # Every layer's KV rows of the fused down-projection, stacked so the
+        # context write projects all layers in one GEMM.
+        self.register_buffer("_kv_a_weight", None, persistent=False)
@@ -583,23 +587,32 @@ def write_context_kv(
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -57,7 +57,12 @@
-from tokenspeed_kernel.ops.gemm import kimi3_mla_gate_projection, mm
+from tokenspeed_kernel.ops.gemm import (
+    kimi3_mla_gate_projection,
+    mm,
+    mv_rmsnorm,
+    mv_rmsnorm_supported,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2098,6 +2098,9 @@ def _attnres_scratch(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +57/-12; `python/tokenspeed/runtime/models/kimi_k31.py` modified +33/-3; `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +126/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +15/-1
  - tests: `test/runtime/test_kimi_k3_dspark_model.py` modified +53/-7; `test/runtime/test_kimi_k31.py` modified +51/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +15/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_dspark_model.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3495 - perf(k3.1): fuse the KDA verify preparation and o-projection reduce on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3495
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_sharded_residual.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` 等 6 个文件；关联提交 `9881aa9c0800`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+1236/-84，可读 patch 1693 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +124/-23 (147 lines); hunks: -1018,6 +1018,45 @@ class _AttentionPremix:; -1822,7 +1861,10 @@ def forward(; symbols: _AttentionPremix, _GatedProjectionReduce, __call__, forward，涉及 `_AttentionPremix, _GatedProjectionReduce, __call__`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +74/-0 (74 lines); hunks: -508,6 +508,80 @@ def attn_reduce(; symbols: attn_reduce, gated_projection_reduce_available, gated_projection_reduce, K3MoeTailComm，涉及 `attn_reduce, gated_projection_reduce_available, gated_projection_reduce`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +413/-0 (413 lines); hunks: -34,6 +34,14; -266,6 +274,142 @@ def lamport(; symbols: lamport, gated_projection_supported, gated_projection_lamport, epilogue，涉及 `lamport, gated_projection_supported, gated_projection_lamport`；`test/runtime/test_kimi_k3_attn_res.py` modified +250/-6 (256 lines); hunks: -29,7 +29,7; -486,6 +486,7 @@ def mlp(value):; symbols: mlp, test_fused_graph_projection_carries_the_next_split_partials, test_mixer_passes_an_explicit_residual_shard_to_moe，涉及 `mlp, test_fused_graph_projection_carries_the_next_split_partials, test_mixer_passes_an_explicit_residual_shard_to_moe`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +124/-23 (147 lines); hunks: -1018,6 +1018,45 @@ class _AttentionPremix:; -1822,7 +1861,10 @@ def forward(; symbols: _AttentionPremix, _GatedProjectionReduce, __call__, forward
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +74/-0 (74 lines); hunks: -508,6 +508,80 @@ def attn_reduce(; symbols: attn_reduce, gated_projection_reduce_available, gated_projection_reduce, K3MoeTailComm
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +413/-0 (413 lines); hunks: -34,6 +34,14; -266,6 +274,142 @@ def lamport(; symbols: lamport, gated_projection_supported, gated_projection_lamport, epilogue
  - `test/runtime/test_kimi_k3_attn_res.py` modified +250/-6 (256 lines); hunks: -29,7 +29,7; -486,6 +486,7 @@ def mlp(value):; symbols: mlp, test_fused_graph_projection_carries_the_next_split_partials, test_mixer_passes_an_explicit_residual_shard_to_moe
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +51/-0 (51 lines); hunks: -1093,6 +1093,57 @@ def attnres_combine(; symbols: attnres_combine, attnres_projection_supported, attnres_projection_combine, _reduce_attention_lamport
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1018,6 +1018,45 @@ class _AttentionPremix:
+@dataclass
+class _GatedProjectionReduce:
+    """A layer's attention reduce, ``K3AttnComm.attn_reduce``'s operands, for
+    its KDA attention to run with the gated o-projection in one launch.
+    ``result`` receives ``(prefix_sum, hidden)`` if the attention did."""
+    comm: K3AttnComm
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -508,6 +508,80 @@ def attn_reduce(
+    def gated_projection_reduce_available(
+        self,
+        x: torch.Tensor,
+        gate: torch.Tensor,
+        norm_weight: torch.Tensor,
+        weight: torch.Tensor,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py
@@ -34,6 +34,14 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +124/-23; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +74/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +413/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +51/-0
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +250/-6; `test/runtime/test_kimi_k3_sharded_residual.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3496 - perf(k3.1): route the decode MoE rows in the latent gather on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3496
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_gather.py` 等 6 个文件；关联提交 `da3f6a53a448`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+1308/-52，可读 patch 1630 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +96/-13 (109 lines); hunks: -2796,6 +2796,11 @@ def pack_input_projection_weights(self) -> None:; -2831,11 +2836,8 @@ def _latent_input_projections(; symbols: pack_input_projection_weights, _apply_reads_gathered_fp8, _latent_input_projections，涉及 `pack_input_projection_weights, _apply_reads_gathered_fp8, _latent_input_projections`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_route.py` added +372/-0 (372 lines); hunks: -0,0 +1,372; symbols: _k3_add, _k3_max_pair, _k3_order_pairs, _k3_top16，涉及 `_k3_add, _k3_max_pair, _k3_order_pairs`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +270/-16 (286 lines); hunks: -57,6 +57,9; -158,6 +161,22 @@ def unused(cls, like: torch.Tensor) -> "K3AttentionMix":; symbols: unused, K3MoeRouting, allreduce_residual_attnres_max_tokens, __init__，涉及 `unused, K3MoeRouting, allreduce_residual_attnres_max_tokens`；`tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py` modified +274/-6 (280 lines); hunks: -47,20 +47,27 @@ def _require_iris():; -80,6 +87,14 @@ def test_latent_input_gather_codegen(rank, quantize, tmp_path):; symbols: _require_iris, test_latent_input_gather_codegen，涉及 `_require_iris, test_latent_input_gather_codegen`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +96/-13 (109 lines); hunks: -2796,6 +2796,11 @@ def pack_input_projection_weights(self) -> None:; -2831,11 +2836,8 @@ def _latent_input_projections(; symbols: pack_input_projection_weights, _apply_reads_gathered_fp8, _latent_input_projections
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_route.py` added +372/-0 (372 lines); hunks: -0,0 +1,372; symbols: _k3_add, _k3_max_pair, _k3_order_pairs, _k3_top16
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +270/-16 (286 lines); hunks: -57,6 +57,9; -158,6 +161,22 @@ def unused(cls, like: torch.Tensor) -> "K3AttentionMix":; symbols: unused, K3MoeRouting, allreduce_residual_attnres_max_tokens, __init__
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py` modified +274/-6 (280 lines); hunks: -47,20 +47,27 @@ def _require_iris():; -80,6 +87,14 @@ def test_latent_input_gather_codegen(rank, quantize, tmp_path):; symbols: _require_iris, test_latent_input_gather_codegen
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_gather.py` modified +214/-7 (221 lines); hunks: -35,6 +35,11; -184,11 +189,18 @@ def _k3_latent_gather_row(; symbols: _k3_latent_gather_row, _k3_latent_shared_input, iris_k3moe_latent_input_gather
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2796,6 +2796,11 @@ def pack_input_projection_weights(self) -> None:
+    def _apply_reads_gathered_fp8(self) -> bool:
+        """Whether the apply takes the FP8 latent the gather quantizes instead
+        of quantizing the BF16 latent itself."""
+        return self.experts.plan.get("supports_fp8_per_tensor_input", False)
@@ -2831,11 +2836,8 @@ def _latent_input_projections(
-            # Project own columns and gather; A8W4 reuses the gathered FP8 latent.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_route.py
@@ -0,0 +1,372 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py
@@ -57,6 +57,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +96/-13; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_route.py` added +372/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +270/-16; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/latent_gather.py` modified +214/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +4/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py` modified +274/-6; `test/runtime/test_kimi_k3_config.py` modified +74/-10; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_moe_latent_gather.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3613 - feat(Kimi-K3): run each MoE layer's post-attention work as one gfx950 launch in single-request decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3613
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_config.py` 等 35 个文件；关联提交 `1780127a7734`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+8734/-303，可读 patch 10533 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +374/-2 (376 lines); hunks: -92,6 +92,15; -143,7 +152,7; symbols: _decode_graph_rows, _moe_tail_shape, _moe_tail_expert_layout, _moe_tail_reads_layer，涉及 `_decode_graph_rows, _moe_tail_shape, _moe_tail_expert_layout`；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +3/-0 (3 lines); hunks: -161,6 +161,9 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` added +861/-0 (861 lines); hunks: -0,0 +1,861; symbols: _launch_metadata, gluon_kimi_k3_moe_tail_gfx950, compile_signature, _check，涉及 `_launch_metadata, gluon_kimi_k3_moe_tail_gfx950, compile_signature`；`tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: _weights, normal, norm, _inputs，涉及 `_weights, normal, norm`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +374/-2 (376 lines); hunks: -92,6 +92,15; -143,7 +152,7; symbols: _decode_graph_rows, _moe_tail_shape, _moe_tail_expert_layout, _moe_tail_reads_layer
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +3/-0 (3 lines); hunks: -161,6 +161,9 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` added +861/-0 (861 lines); hunks: -0,0 +1,861; symbols: _launch_metadata, gluon_kimi_k3_moe_tail_gfx950, compile_signature, _check
  - `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: _weights, normal, norm, _inputs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/kimi_k3/gluon.py` added +383/-0 (383 lines); hunks: -0,0 +1,383; symbols: _Workspace, __init__, _LayerOptions, gluon_kimi_k3_moe_tail_prepare_gfx950
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -92,6 +92,15 @@
+from tokenspeed_kernel.ops.model.kimi_k3 import (
+    KimiK3MoeTailLayer,
+    KimiK3MoeTailShape,
+    KimiK3NextMix,
+    kimi_k3_moe_tail,
+    kimi_k3_moe_tail_expert_layout,
diff -- python/tokenspeed/runtime/models/kimi_k3_nextn.py
@@ -161,6 +161,9 @@ def __init__(
+            # The draft binds no fused MoE tail; kernel selection keeps its
+            # default bank layout.
+            expert_layout=None,
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py
@@ -0,0 +1,861 @@
+# SPDX-License-Identifier: MIT AND Apache-2.0
+# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
+# SPDX-FileCopyrightText: Copyright 2026 SGLang contributors
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +374/-2; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +3/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` added +861/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/kimi_k3/gluon.py` added +383/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py` added +365/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/kimi_k3/__init__.py` added +336/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` added +581/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3524 - feat(kimi-k3): serve EP sizes that do not divide the experts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3524
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_expert_placement.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `32d0de3de843`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+426/-30，可读 patch 708 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +142/-5 (147 lines); hunks: -59,7 +59,7; -164,6 +164,7; symbols: _amd_moe_join_lane, _check_k3_expert_placement, KimiLinearMoE, __init__，涉及 `_amd_moe_join_lane, _check_k3_expert_placement, KimiLinearMoE`；`test/runtime/test_kimi_k3_expert_placement.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _placement, test_k3_moe_builds_physical_slots_and_a_static_router_map, Experts, __init__，涉及 `_placement, test_k3_moe_builds_physical_slots_and_a_static_router_map, Experts`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +2/-0 (2 lines); hunks: -418,6 +418,7 @@ def up(value, residual, shared, *, norm_weight, eps):; -628,6 +629,7 @@ def scope(**kwargs):; symbols: up, scope，涉及 `up, scope`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +142/-5 (147 lines); hunks: -59,7 +59,7; -164,6 +164,7; symbols: _amd_moe_join_lane, _check_k3_expert_placement, KimiLinearMoE, __init__
  - `test/runtime/test_kimi_k3_expert_placement.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _placement, test_k3_moe_builds_physical_slots_and_a_static_router_map, Experts, __init__
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +2/-0 (2 lines); hunks: -418,6 +418,7 @@ def up(value, residual, shared, *, norm_weight, eps):; -628,6 +629,7 @@ def scope(**kwargs):; symbols: up, scope
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -59,7 +59,7 @@
-from typing import TYPE_CHECKING
+from typing import TYPE_CHECKING, ClassVar
@@ -164,6 +164,7 @@
+    ExpertLocationDispatchInfo,
@@ -215,6 +216,11 @@
+from tokenspeed.runtime.moe.expert_location import (
diff -- test/runtime/test_kimi_k3_expert_placement.py
@@ -0,0 +1,189 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -418,6 +418,7 @@ def up(value, residual, shared, *, norm_weight, eps):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +142/-5
  - tests: `test/runtime/test_kimi_k3_expert_placement.py` added +189/-0; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_expert_placement.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3588 - perf(moe): run Kimi-K3 NVFP4 SiTU experts on FlashInfer's CuTe DSL MoE

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3588
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `1983549040f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+712/-18，可读 patch 910 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-10 (24 lines); hunks: -2653,10 +2653,11 @@ def __init__(; -2697,10 +2698,13 @@ def __init__(; symbols: __init__, _routed_latent_inputs, process_weights_after_loading, _routed_experts，涉及 `__init__, _routed_latent_inputs, process_weights_after_loading`；`test/runtime/test_kimi_k3_config.py` modified +10/-0 (10 lines); hunks: -315,6 +315,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -344,6 +345,7 @@ def test_the_latent_gather_quantizes_only_for_experts_that_r...; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_latent_gather_quantizes_only_for_experts_that_read_fp8, test_the_routed_latent_gather_hands_its_routes_to_the_experts, test_the_shard_is_wired_on_the_plan_that_absorbs_it，涉及 `test_the_packed_input_projection_declines_a_narrowed_weight, test_the_latent_gather_quantizes_only_for_experts_that_read_fp8, test_the_routed_latent_gather_hands_its_routes_to_the_experts`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0 (1 lines); hunks: -101,6 +101,7 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-10 (24 lines); hunks: -2653,10 +2653,11 @@ def __init__(; -2697,10 +2698,13 @@ def __init__(; symbols: __init__, _routed_latent_inputs, process_weights_after_loading, _routed_experts
  - `test/runtime/test_kimi_k3_config.py` modified +10/-0 (10 lines); hunks: -315,6 +315,7 @@ def test_the_packed_input_projection_declines_a_narrowed_wei...; -344,6 +345,7 @@ def test_the_latent_gather_quantizes_only_for_experts_that_r...; symbols: test_the_packed_input_projection_declines_a_narrowed_weight, test_the_latent_gather_quantizes_only_for_experts_that_read_fp8, test_the_routed_latent_gather_hands_its_routes_to_the_experts, test_the_shard_is_wired_on_the_plan_that_absorbs_it
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0 (1 lines); hunks: -101,6 +101,7 @@ def __init__(self, **kwargs):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2653,10 +2653,11 @@ def __init__(
-            if not plan.use_trtllm:
+            if not (plan.use_trtllm or plan.use_cutedsl):
-                    "Kimi-K3 MXFP4 SiTU MoE requires the native, FlashInfer "
-                    "TRT-LLM, or Marlin (Hopper W4A16) backend; no portable SiTU "
+                    "Kimi-K3 SiTU MoE requires the native, FlashInfer TRT-LLM, "
+                    "FlashInfer CuTe DSL (NVFP4), or Marlin (Hopper W4A16) "
diff -- test/runtime/test_kimi_k3_config.py
@@ -315,6 +315,7 @@ def test_the_packed_input_projection_declines_a_narrowed_weight(self):
+                use_cutedsl=False,
@@ -344,6 +345,7 @@ def test_the_latent_gather_quantizes_only_for_experts_that_read_fp8(
+                use_cutedsl=False,
@@ -394,6 +396,7 @@ def test_the_routed_latent_gather_hands_its_routes_to_the_experts(self, quantize
+                use_cutedsl=False,
@@ -460,6 +463,7 @@ def test_the_shard_is_wired_on_the_plan_that_absorbs_it(self):
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -101,6 +101,7 @@ def __init__(self, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +14/-10
  - tests: `test/runtime/test_kimi_k3_config.py` modified +10/-0; `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_config.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3645 - perf(dcp): merge and project K3.1's KVP decode partials in one CuTe DSL launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3645
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/distributed/test_kimi_k31_dcp.py`；关联提交 `f0fbe27ec696`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+1170/-14，可读 patch 1420 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +8/-0 (8 lines); hunks: -903,6 +903,14 @@ def _decode_front(; symbols: _decode_front, owned_decode_value_weight, project_latent_values，涉及 `_decode_front, owned_decode_value_weight, project_latent_values`；`test/runtime/distributed/test_kimi_k31_dcp.py` modified +66/-5 (71 lines); hunks: -40,7 +40,7; -120,11 +120,44 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int...; symbols: _dense_case, _prepare_value_tail, _selection_case, test_kvp2_attention_matches_dense_mla_and_replays_in_a_decode_graph，涉及 `_dense_case, _prepare_value_tail, _selection_case`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +8/-0 (8 lines); hunks: -903,6 +903,14 @@ def _decode_front(; symbols: _decode_front, owned_decode_value_weight, project_latent_values
  - `test/runtime/distributed/test_kimi_k31_dcp.py` modified +66/-5 (71 lines); hunks: -40,7 +40,7; -120,11 +120,44 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int...; symbols: _dense_case, _prepare_value_tail, _selection_case, test_kvp2_attention_matches_dense_mla_and_replays_in_a_decode_graph
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -903,6 +903,14 @@ def _decode_front(
+    def owned_decode_value_weight(self) -> torch.Tensor | None:
+        """The absorbed k-major ``w_vc``, or None.
+        The KVP combine projects with it as it merges; None while the decode
+        weights are not absorbed k-major.
+        """
+        return self.w_vc if self.absorbed_weights_k_major else None
diff -- test/runtime/distributed/test_kimi_k31_dcp.py
@@ -40,7 +40,7 @@
-register_cuda_ci(est_time=180, suite="runtime-2gpu")
+register_cuda_ci(est_time=240, suite="runtime-2gpu")
@@ -120,11 +120,44 @@ def _dense_case(rank: int, kv_cache_dtype, spec_width: int, fraction: float):
+def _prepare_value_tail():
+    """Prepare the KVP group's decode exchange with the fused value tail.
+    As the device setup does; returns a patch that counts the tail's calls.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +8/-0
  - tests: `test/runtime/distributed/test_kimi_k31_dcp.py` modified +66/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_kimi_k31_dcp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3691 - perf(kimi-k3): share target cache planes with sliding drafts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3691
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_pool.py`；关联提交 `c4baff725fa4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+255/-40，可读 patch 432 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +71/-19 (90 lines); hunks: -33,11 +33,14; -84,6 +87,7; symbols: KimiK3Recipe, fields_for_layer, packing, check_layout，涉及 `KimiK3Recipe, fields_for_layer, packing`；`test/runtime/test_kimi_k3_cache_pool.py` modified +71/-8 (79 lines); hunks: -335,16 +335,16 @@ def _pool_spec(recipe):; -365,13 +365,24 @@ def test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded...; symbols: _pool_spec, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k31_sliding_gqa_block_draft_pads_kv_pages_inside_mla_planes，涉及 `_pool_spec, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k31_sliding_gqa_block_draft_pads_kv_pages_inside_mla_planes`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +71/-19 (90 lines); hunks: -33,11 +33,14; -84,6 +87,7; symbols: KimiK3Recipe, fields_for_layer, packing, check_layout
  - `test/runtime/test_kimi_k3_cache_pool.py` modified +71/-8 (79 lines); hunks: -335,16 +335,16 @@ def _pool_spec(recipe):; -365,13 +365,24 @@ def test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded...; symbols: _pool_spec, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k31_sliding_gqa_block_draft_pads_kv_pages_inside_mla_planes
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -33,11 +33,14 @@
-window and which KVP leaves unsharded.
+window and which KVP leaves unsharded. That group adds no planes: each layer's
+K and V pages ride in two of the target's MLA planes, padded to the page
+stride its own packing gives them there.
+import math
@@ -84,6 +87,7 @@
diff -- test/runtime/test_kimi_k3_cache_pool.py
@@ -335,16 +335,16 @@ def _pool_spec(recipe):
-    window group of its own, in the bytes it took inside the MLA group, and
-    KVP shards the MLA group but not that window."""
+    window group of its own, inside the target's MLA planes, and KVP shards
+    the MLA group but not that window."""
-    _, _, shared = kimi_tp8_layout(draft_layers=num_draft_layers, draft_attn="mha")
+    _, _, target = kimi_tp8_layout()
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +71/-19
  - tests: `test/runtime/test_kimi_k3_cache_pool.py` modified +71/-8
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_cache_pool.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3615 - ci(kimi-k3.1): gate AMD on the documented DSpark KVP8 recipe with an agentic replay

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3615
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`；关联提交 `703af0bdab68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+284/-237，可读 patch 646 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` added +95/-0 (95 lines); hunks: -0,0 +1,95；`test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml` renamed +19/-27 (46 lines); hunks: -1,6 +1,6; -12,43 +12,35 @@ runner:。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` added +95/-0 (95 lines); hunks: -0,0 +1,95
  - `test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml` renamed +19/-27 (46 lines); hunks: -1,6 +1,6; -12,43 +12,35 @@ runner:
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml
@@ -0,0 +1,95 @@
+api_version: ci.tokenspeed.io/v1
+# Kimi-K3.1 Pro + Kimi-K3.1 DSpark multi-turn agentic performance gate.
+name: perf-kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-agentic-mi35x
+type: perf
+workflow_stage: model-test
+triggers:
diff -- test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml
@@ -1,6 +1,6 @@
-# Kimi-K3.1 Pro + Kimi-K3 EAGLE-3.1 accuracy gate.
-name: eval-kimi-k3.1-pro-eagle3.1-mxfp4-tp8ep1-aime26-amd
+# Kimi-K3.1 Pro + Kimi-K3.1 DSpark accuracy gate.
+name: eval-kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-aime26-amd
@@ -12,43 +12,35 @@ runner:
+  GPU_MAX_HW_QUEUES: "2"
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` added +95/-0; `test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml` renamed +19/-27
- 验证与风险: 选中的变更文件包含测试 `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`, `test/ci/eval/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-aime26-amd.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3676 - perf(dsa): run Kimi-K3.1's fused decode front under a KVP placement

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3676
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `9a5f0ca1d179`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+188/-46，可读 patch 455 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +26/-10 (36 lines); hunks: -819,11 +819,11 @@ def _takes_decode_front(; -836,11 +836,6 @@ def _takes_decode_front(; symbols: _takes_decode_front, _decode_front, owned_decode_value_weight, _index_slot_owner，涉及 `_takes_decode_front, _decode_front, owned_decode_value_weight`；`test/runtime/test_kimi_k31.py` modified +27/-4 (31 lines); hunks: -2970,8 +2970,9 @@ def test_only_a_decode_chain_round_takes_the_decode_front(...; -3001,9 +3002,9 @@ def rows_supported(*tensors):; symbols: test_only_a_decode_chain_round_takes_the_decode_front, rows_supported, _bf16_step, test_the_front_writes_index_keys_through_the_kvp_placement，涉及 `test_only_a_decode_chain_round_takes_the_decode_front, rows_supported, _bf16_step`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +26/-10 (36 lines); hunks: -819,11 +819,11 @@ def _takes_decode_front(; -836,11 +836,6 @@ def _takes_decode_front(; symbols: _takes_decode_front, _decode_front, owned_decode_value_weight, _index_slot_owner
  - `test/runtime/test_kimi_k31.py` modified +27/-4 (31 lines); hunks: -2970,8 +2970,9 @@ def test_only_a_decode_chain_round_takes_the_decode_front(...; -3001,9 +3002,9 @@ def rows_supported(*tensors):; symbols: test_only_a_decode_chain_round_takes_the_decode_front, rows_supported, _bf16_step, test_the_front_writes_index_keys_through_the_kvp_placement
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -819,11 +819,11 @@ def _takes_decode_front(
-        the round's index-K write quantizes its query, its KV is not placed
-        across ranks, the front addresses the rows, there are at most
-        ``_DECODE_FRONT_MAX_ROWS`` of them, and no breakable capture records
-        the round (its eager break would replay the capture-time choice over
-        padded rows).
+        the round's index-K write quantizes its query, the front addresses
diff -- test/runtime/test_kimi_k31.py
@@ -2970,8 +2970,9 @@ def test_only_a_decode_chain_round_takes_the_decode_front(monkeypatch, case) ->
-    a-projection and whose index-K write quantizes the query, without KV
-    placement or a breakable capture, over at most 32 rows it addresses.
+    a-projection and whose index-K write quantizes the query, without a
+    breakable capture, over at most 32 rows it addresses, KV placement or
+    not.
@@ -3001,9 +3002,9 @@ def rows_supported(*tensors):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +26/-10
  - tests: `test/runtime/test_kimi_k31.py` modified +27/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3719 - perf(dspark): fuse the K3 draft's all-reduce into its boundary norms

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3719
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_dspark.py`, `test/runtime/test_kimi_k3_dspark_model.py`；关联提交 `8f161919b4fd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+213/-52，可读 patch 357 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +51/-21 (72 lines); hunks: -74,9 +74,12; -284,12 +287,14 @@ def forward(; symbols: forward, _norm_with_allreduce, K3DSparkModel, __init__，涉及 `forward, _norm_with_allreduce, K3DSparkModel`；`test/runtime/test_kimi_k3_dspark_model.py` modified +138/-22 (160 lines); hunks: -32,8 +32,12; -371,29 +375,141 @@ def test_idle_forward_with_no_rows_skips_dense_draft_laye...; symbols: test_idle_forward_with_no_rows_skips_dense_draft_layers, test_final_norm_reduces_the_last_row_parallel_mlp_output, _tp, _Norm，涉及 `test_idle_forward_with_no_rows_skips_dense_draft_layers, test_final_norm_reduces_the_last_row_parallel_mlp_output, _tp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +51/-21 (72 lines); hunks: -74,9 +74,12; -284,12 +287,14 @@ def forward(; symbols: forward, _norm_with_allreduce, K3DSparkModel, __init__
  - `test/runtime/test_kimi_k3_dspark_model.py` modified +138/-22 (160 lines); hunks: -32,8 +32,12; -371,29 +375,141 @@ def test_idle_forward_with_no_rows_skips_dense_draft_laye...; symbols: test_idle_forward_with_no_rows_skips_dense_draft_layers, test_final_norm_reduces_the_last_row_parallel_mlp_output, _tp, _Norm
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_dspark.py
@@ -74,9 +74,12 @@
-from tokenspeed.runtime.models.dflash import DFlashDecoderLayer
+from tokenspeed.runtime.models.dflash import (
+    DFlashDecoderLayer,
+    prepare_reduce_norm_fusion,
+    reduce_norm,
+)
diff -- test/runtime/test_kimi_k3_dspark_model.py
@@ -32,8 +32,12 @@
+from tokenspeed.runtime.models import dflash as dflash_module
-from tokenspeed.runtime.models.kimi_k3_dspark import K3DSparkModel
+from tokenspeed.runtime.models.kimi_k3_dspark import (
+    K3DSparkDecoderLayer,
+    K3DSparkModel,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_dspark.py` modified +51/-21
  - tests: `test/runtime/test_kimi_k3_dspark_model.py` modified +138/-22
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_dspark_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3527 - feat: enable projection TP for Kimi-K3.1 DSA

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3527
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3_projection.py`, `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py`, `test/runtime/distributed/test_kimi_k31_projection_tp.py` 等 6 个文件；关联提交 `6fbe272a763b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+4910/-1047，可读 patch 3416 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_projection.py` modified +28/-12 (40 lines); hunks: -92,10 +92,9 @@ def validate_projection_settings(; -172,9 +171,7 @@ def __init__(; symbols: validate_projection_settings, projection_storage_rows, projection_fp8_config, __init__，涉及 `validate_projection_settings, projection_storage_rows, projection_fp8_config`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-6 (18 lines); hunks: -631,12 +631,18 @@ def _project_qkv_gate_a(; symbols: _project_qkv_gate_a，涉及 `_project_qkv_gate_a`；`python/tokenspeed/runtime/models/kimi_k31.py` modified +10/-7 (17 lines); hunks: -394,11 +394,6 @@ def __init__(; -562,8 +557,16 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`；`test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _worker, project, test_native_k31_dsa_qkv_intermediate_output_lifetime，涉及 `_worker, project, test_native_k31_dsa_qkv_intermediate_output_lifetime`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_projection.py` modified +28/-12 (40 lines); hunks: -92,10 +92,9 @@ def validate_projection_settings(; -172,9 +171,7 @@ def __init__(; symbols: validate_projection_settings, projection_storage_rows, projection_fp8_config, __init__
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-6 (18 lines); hunks: -631,12 +631,18 @@ def _project_qkv_gate_a(; symbols: _project_qkv_gate_a
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +10/-7 (17 lines); hunks: -394,11 +394,6 @@ def __init__(; -562,8 +557,16 @@ def forward(; symbols: __init__, forward
  - `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py` added +256/-0 (256 lines); hunks: -0,0 +1,256; symbols: _worker, project, test_native_k31_dsa_qkv_intermediate_output_lifetime
  - `test/runtime/distributed/test_kimi_k31_projection_tp.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: _forward, _worker, test_k31_projection_tp_runs_sparse_prefill_decode_and_empty_owners
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_projection.py
@@ -92,10 +92,9 @@ def validate_projection_settings(
-def projection_storage_rows(rows: int, tp_size: int, block_fp8: bool) -> int:
-    """Pad at the end so each output shard meets its GEMM/scale alignment."""
-    alignment = 128 if block_fp8 else 16
-    return ceil_div(rows, tp_size * alignment) * tp_size * alignment
+def projection_storage_rows(rows: int, tp_size: int) -> int:
+    """Pad each BF16/FP8 output shard to the fused GEMM's 128-row alignment."""
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -631,12 +631,18 @@ def _project_qkv_gate_a(
-            qkv_gate, _ = self.fused_qkv_a_proj_with_mqa(
-                hidden_states,
-                block_scale,
-                torch.bfloat16 if prequantized else None,
-                ctx=ctx,
-            )
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -394,11 +394,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_projection.py` modified +28/-12; `python/tokenspeed/runtime/models/kimi_k3.py` modified +12/-6; `python/tokenspeed/runtime/models/kimi_k31.py` modified +10/-7
  - tests: `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py` added +256/-0; `test/runtime/distributed/test_kimi_k31_projection_tp.py` added +255/-0; `test/runtime/distributed/test_kimi_k3_projection_tp.py` modified +26/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py`, `test/runtime/distributed/test_kimi_k31_projection_tp.py`, `test/runtime/distributed/test_kimi_k3_projection_tp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3755 - perf(k3.1): fuse and speed up the c1 decode's small DSA and KDA kernels on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3755
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/common.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/final.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/latent.py` 等 16 个文件；关联提交 `c75135ef64ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+3654/-473，可读 patch 5470 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-7 (40 lines); hunks: -97,6 +97,7; -2082,6 +2083,21 @@ def o_proj_input(; symbols: o_proj_input, o_proj_input_and_norm, decode_weights, _forward_moe_tail，涉及 `o_proj_input, o_proj_input_and_norm, decode_weights`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +186/-0 (186 lines); hunks: -674,6 +674,190 @@ def dsa_decode(; -2510,6 +2694,8 @@ def dsa_plan(; symbols: dsa_decode, _projected_value_traits, dsa_decode_projected_value_supported, dsa_decode_projected_value，涉及 `dsa_decode, _projected_value_traits, dsa_decode_projected_value_supported`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py` modified +96/-25 (121 lines); hunks: -55,6 +55,8; -88,7 +90,47 @@ def stage_o(xl, red, peer_regions, rank, group, weights, S: g...; symbols: stage_o, _stage_oproj_role, _stage_oproj_groups, stage_oproj，涉及 `stage_o, _stage_oproj_role, _stage_oproj_groups`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/__init__.py` modified +82/-32 (114 lines); hunks: -265,6 +265,79 @@ def qk_norm_rope(; -313,39 +386,15 @@ def mla_prologue(; symbols: qk_norm_rope, _select_mla, mla_prologue_kernel, mla_prologue，涉及 `qk_norm_rope, _select_mla, mla_prologue_kernel`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-7 (40 lines); hunks: -97,6 +97,7; -2082,6 +2083,21 @@ def o_proj_input(; symbols: o_proj_input, o_proj_input_and_norm, decode_weights, _forward_moe_tail
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +186/-0 (186 lines); hunks: -674,6 +674,190 @@ def dsa_decode(; -2510,6 +2694,8 @@ def dsa_plan(; symbols: dsa_decode, _projected_value_traits, dsa_decode_projected_value_supported, dsa_decode_projected_value
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py` modified +96/-25 (121 lines); hunks: -55,6 +55,8; -88,7 +90,47 @@ def stage_o(xl, red, peer_regions, rank, group, weights, S: g...; symbols: stage_o, _stage_oproj_role, _stage_oproj_groups, stage_oproj
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/__init__.py` modified +82/-32 (114 lines); hunks: -265,6 +265,79 @@ def qk_norm_rope(; -313,39 +386,15 @@ def mla_prologue(; symbols: qk_norm_rope, _select_mla, mla_prologue_kernel, mla_prologue
  - `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` modified +77/-13 (90 lines); hunks: -33,6 +33,7; -83,6 +84,9; symbols: _inputs, _tail_mlp_input, _check
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -97,6 +97,7 @@
+    kimi_k3_moe_tail_applies_attn_norm,
@@ -2082,6 +2083,21 @@ def o_proj_input(
+    def o_proj_input_and_norm(
+        self,
+        hidden_states: torch.Tensor,
+        ctx: "ForwardContext",
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py
@@ -674,6 +674,190 @@ def dsa_decode(
+def _projected_value_traits(
+    *,
+    tokens: int,
+    heads: int,
+    topk: int,
+    q_dtype: torch.dtype,
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py
@@ -55,6 +55,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/__init__.py` modified +186/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py` modified +96/-25; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/__init__.py` modified +82/-32; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` modified +72/-3; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py` modified +47/-24
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` modified +77/-13
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3860 - test(agentic): add the Kimi K3 AgentX DWDP16 + DEP16 disaggregated recipe

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3860
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/README.md`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/agentx_client.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/aiperf-smg-routing-key-source.patch`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/bench_agentx.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh` 等 11 个文件；关联提交 `74b0a31b70e5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+978/-0，可读 patch 989 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh` added +84/-0 (84 lines); hunks: -0,0 +1,84；`test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh` added +81/-0 (81 lines); hunks: -0,0 +1,81；`test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh` added +53/-0 (53 lines); hunks: -0,0 +1,53；`test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/gateway.sh` added +48/-0 (48 lines); hunks: -0,0 +1,48。
- 代码 diff 细节:
  - `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh` added +84/-0 (84 lines); hunks: -0,0 +1,84
  - `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh` added +81/-0 (81 lines); hunks: -0,0 +1,81
  - `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh` added +53/-0 (53 lines); hunks: -0,0 +1,53
  - `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/gateway.sh` added +48/-0 (48 lines); hunks: -0,0 +1,48
  - `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- 关键代码摘录:

```diff
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh
@@ -0,0 +1,84 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh
@@ -0,0 +1,81 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh
@@ -0,0 +1,53 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh` added +84/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh` added +81/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh` added +53/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/gateway.sh` added +48/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2.json` added +5/-0; `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/README.md` added +201/-0
- 验证与风险: 选中的变更文件包含测试 `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/decode_dep16.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/shared_l2_services.sh`, `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/gateway.sh`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3905 - ci(amd-kernel): Retune Kimi K3 gfx950 benchmarks to K3.1 Pro AgentX shapes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3905
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` 等 6 个文件；关联提交 `ba023c6487c7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1624/-674，可读 patch 2711 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json` added +207/-0 (207 lines); hunks: -0,0 +1,207；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +70/-104 (174 lines); hunks: -1,34 +1,6; -37,7 +9,7；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +8/-154 (162 lines); hunks: -13,7 +13,7; -37,7 +37,7；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +33/-94 (127 lines); hunks: -30,85 +30,38; -119,21 +72,19。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json` added +207/-0 (207 lines); hunks: -0,0 +1,207
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +70/-104 (174 lines); hunks: -1,34 +1,6; -37,7 +9,7
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +8/-154 (162 lines); hunks: -13,7 +13,7; -37,7 +37,7
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +33/-94 (127 lines); hunks: -30,85 +30,38; -119,21 +72,19
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/README.md` added +57/-0 (57 lines); hunks: -0,0 +1,57
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json
@@ -0,0 +1,207 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "kimi_k31_tp8",
+    "dtype": "bfloat16",
+    "kv_cache_dtype": "float8_e4m3fn",
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json
@@ -1,34 +1,6 @@
-    {
-      "id": "kimi_k3.gemm.mm/gluon_mm_a16w16_prefill_gfx950/tp8-kv_b-n3072-k512-bfloat16",
-      "comparison_epoch": 1,
-      "measurement_blocks": 30,
-      "definition": {
-        "family": "gemm",
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json
@@ -13,7 +13,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json` added +207/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +70/-104; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +8/-154; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/kda.json` modified +33/-94; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/README.md` added +57/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/residual.json` modified +43/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4035 - perf(kernel): run Kimi K3.1's MXFP4 MoE, KDA and all-reduce fusion kernels on SM107

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4035
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_kda.py`；关联提交 `1769eedaffd7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+400/-226，可读 patch 1160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_kda.py` modified +3/-0 (3 lines); hunks: -1104,10 +1104,13 @@ def test_kda_prefill_fused_staging_matches_pytorch(; symbols: test_kda_prefill_fused_staging_matches_pytorch，涉及 `test_kda_prefill_fused_staging_matches_pytorch`；`python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +1/-1 (2 lines); hunks: -116,7 +116,7 @@ def resolve_kda_backend(kda_backend: str) -> str:; symbols: resolve_kda_backend，涉及 `resolve_kda_backend`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/allreduce_fusion.py` modified +122/-86 (208 lines); hunks: -21,7 +21,11; -41,8 +45,8 @@ def allreduce_fusion_support_error(group, hidden_size, top_k,...; symbols: allreduce_fusion_support_error, MNNVLAllReduceFusionBackend, allreduce_fusion_config, __init__，涉及 `allreduce_fusion_support_error, MNNVLAllReduceFusionBackend, allreduce_fusion_config`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/README.md` modified +32/-4 (36 lines); hunks: -62,6 +62,30 @@ The workspace holds about 176 MB of symmetric memory per rank...; -232,8 +256,8 @@ the GEMM and NCCL's reduce-scatter.。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_kda.py` modified +3/-0 (3 lines); hunks: -1104,10 +1104,13 @@ def test_kda_prefill_fused_staging_matches_pytorch(; symbols: test_kda_prefill_fused_staging_matches_pytorch
  - `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +1/-1 (2 lines); hunks: -116,7 +116,7 @@ def resolve_kda_backend(kda_backend: str) -> str:; symbols: resolve_kda_backend
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/allreduce_fusion.py` modified +122/-86 (208 lines); hunks: -21,7 +21,11; -41,8 +45,8 @@ def allreduce_fusion_support_error(group, hidden_size, top_k,...; symbols: allreduce_fusion_support_error, MNNVLAllReduceFusionBackend, allreduce_fusion_config, __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/README.md` modified +32/-4 (36 lines); hunks: -62,6 +62,30 @@ The workspace holds about 176 MB of symmetric memory per rank...; -232,8 +256,8 @@ the GEMM and NCCL's reduce-scatter.
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/cute_dsl.py` modified +7/-5 (12 lines); hunks: -52,7 +52,9; -75,7 +77,7 @@ def cutedsl_kda_supported() -> bool:; symbols: cutedsl_kda_supported, cutedsl_kda_chunk_prefill, cute_dsl_kda_recoverssm_verify, cute_dsl_kda_fused_paged_verify_step
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_kda.py
@@ -1104,10 +1104,13 @@ def test_kda_prefill_fused_staging_matches_pytorch(
+    from tokenspeed_kernel.ops.attention.kda.cudnn import cudnn_kda_supported
+    if backend_name == "cudnn" and not cudnn_kda_supported():
+        pytest.skip("requires the cuDNN KDA prefill")
diff -- python/tokenspeed/runtime/layers/attention/backends/state/kda.py
@@ -116,7 +116,7 @@ def resolve_kda_backend(kda_backend: str) -> str:
-            "--kda-backend cutedsl_kda requires an NVIDIA sm_100 or sm_103 device"
+            "--kda-backend cutedsl_kda requires an NVIDIA sm_100, sm_103 or sm_107 device"
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/allreduce_fusion.py
@@ -21,7 +21,11 @@
-LL/BT routes cap at 1024 tokens; HT covers the full serving capacity.
+``allreduce_fusion_config`` routes up to 32 tokens to LL, up to 1024 to BT and
+the rest of the serving capacity to HT, except on SM107, where BT serves every
+M above 32. There BT measured faster than the GB300 HT presets at 1025 to 8192
+rows at TP4 and TP8 (TP16 and larger M are unmeasured), while its workspace
+takes about 43 KB per row of capacity against 14 KB for HT.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/README.md
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_kda.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/allreduce_fusion.py` modified +122/-86; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/README.md` modified +32/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/cute_dsl.py` modified +7/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/README.md` modified +5/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/cute_dsl.py` modified +4/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_kda.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4036 - feat(moe): add CuTe DSL MXFP4 prefill for Kimi K3

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4036
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`；关联提交 `0330a3fe62ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+5336/-7，可读 patch 2084 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-7 (13 lines); hunks: -2678,7 +2678,7 @@ def __init__(; -2719,18 +2719,17 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-7 (13 lines); hunks: -2678,7 +2678,7 @@ def __init__(; -2719,18 +2719,17 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2678,7 +2678,7 @@ def __init__(
-                    "FlashInfer CuTe DSL (NVFP4), FlashInfer Cake (MXFP4), or "
+                    "CuTe DSL (NVFP4/MXFP4), FlashInfer Cake (MXFP4), or "
@@ -2719,18 +2719,17 @@ def __init__(
-            # itself, which the registry models as "input". CuTe DSL NVFP4
-            # SiTU quantizes its bf16 input the same way. MegaMoE follows the
-            # same split by weight dtype.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +6/-7
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/kimi_k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3976 - perf(k3.1): merge the KVP decode top-k across ranks and speed up DCP records on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3976
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json` 等 8 个文件；关联提交 `3ecd93564a5c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+2970/-164，可读 patch 3714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +72/-32 (104 lines); hunks: -2299,12 +2299,17 @@ def prepare_k3_all_reduce_buffers(; -2339,6 +2344,8 @@ def prepare_group(; symbols: prepare_k3_all_reduce_buffers, prepare_group，涉及 `prepare_k3_all_reduce_buffers, prepare_group`；`python/tokenspeed/runtime/models/kimi_k31.py` modified +19/-0 (19 lines); hunks: -505,6 +505,25 @@ def kvp_decode_exchange_bytes(self, max_rows: int) -> int:; symbols: kvp_decode_exchange_bytes, kvp_decode_topk_merge_capacity, precomputable_qkv_a_weight，涉及 `kvp_decode_exchange_bytes, kvp_decode_topk_merge_capacity, precomputable_qkv_a_weight`；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/topk_gather_merge_bench.py` added +225/-0 (225 lines); hunks: -0,0 +1,225; symbols: _inputs, main, gathered, current，涉及 `_inputs, main, gathered`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/topk_merge.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: IrisTopkGatherMerge, supported, max_rows_for, heap_bytes，涉及 `IrisTopkGatherMerge, supported, max_rows_for`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +72/-32 (104 lines); hunks: -2299,12 +2299,17 @@ def prepare_k3_all_reduce_buffers(; -2339,6 +2344,8 @@ def prepare_group(; symbols: prepare_k3_all_reduce_buffers, prepare_group
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +19/-0 (19 lines); hunks: -505,6 +505,25 @@ def kvp_decode_exchange_bytes(self, max_rows: int) -> int:; symbols: kvp_decode_exchange_bytes, kvp_decode_topk_merge_capacity, precomputable_qkv_a_weight
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/topk_gather_merge_bench.py` added +225/-0 (225 lines); hunks: -0,0 +1,225; symbols: _inputs, main, gathered, current
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/topk_merge.py` added +147/-0 (147 lines); hunks: -0,0 +1,147; symbols: IrisTopkGatherMerge, supported, max_rows_for, heap_bytes
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +94/-0 (94 lines); hunks: -1319,6 +1319,100 @@ kept candidate in candidate order.
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2299,12 +2299,17 @@ def prepare_k3_all_reduce_buffers(
+    topk_merge_max_rows: int = 0,
+    topk_merge_rider_bytes: int = 0,
-    the KVP decode's gathers and records exchange, and ``word_max_rows`` its
-    word MAX for the greedy argmax and DSpark walk (zero omits either)."""
+    the KVP decode's gathers and records exchange, ``word_max_rows`` its
+    word MAX for the greedy argmax and DSpark walk, and
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -505,6 +505,25 @@ def kvp_decode_exchange_bytes(self, max_rows: int) -> int:
+    def kvp_decode_topk_merge_capacity(self, max_rows: int) -> tuple[int, int]:
+        """Rows of this layer's owned KVP decode top-k, up to ``max_rows``,
+        that the K3 state's gather-merge holds, and the bytes of the query
+        heads riding each (at most two bytes a value); zeros where it serves
+        none."""
+        from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/topk_gather_merge_bench.py
@@ -0,0 +1,225 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +72/-32; `python/tokenspeed/runtime/models/kimi_k31.py` modified +19/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/topk_gather_merge_bench.py` added +225/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/topk_merge.py` added +147/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +94/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/dsa.json` modified +0/-42
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +11/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3977 - perf(k3.1): gather the KVP8 decode query and fuse the value tail on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3977
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `bad20df02bc4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+3156/-60，可读 patch 3515 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +215/-16 (231 lines); hunks: -57,6 +57,7; -80,6 +81,7; symbols: __init__, _gather_prefill_topk_rows, _attend, _normalize_project_query，涉及 `__init__, _gather_prefill_topk_rows, _attend`；`test/runtime/test_kimi_k31.py` modified +6/-1 (7 lines); hunks: -949,6 +949,7 @@ def test_k31_layers_take_the_attention_iris_state(; -1336,7 +1337,11 @@ def test_the_query_norm_and_projection_match_the_two_laun...; symbols: test_k31_layers_take_the_attention_iris_state, test_the_query_norm_and_projection_match_the_two_launches，涉及 `test_k31_layers_take_the_attention_iris_state, test_the_query_norm_and_projection_match_the_two_launches`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +215/-16 (231 lines); hunks: -57,6 +57,7; -80,6 +81,7; symbols: __init__, _gather_prefill_topk_rows, _attend, _normalize_project_query
  - `test/runtime/test_kimi_k31.py` modified +6/-1 (7 lines); hunks: -949,6 +949,7 @@ def test_k31_layers_take_the_attention_iris_state(; -1336,7 +1337,11 @@ def test_the_query_norm_and_projection_match_the_two_laun...; symbols: test_k31_layers_take_the_attention_iris_state, test_the_query_norm_and_projection_match_the_two_launches
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -57,6 +57,7 @@
+from tokenspeed_kernel.ops.attention.prologue import KVCacheFormat, LatentKVCache
@@ -80,6 +81,7 @@
+from tokenspeed.runtime.layers.attention.dcp.comm import gather_group_value_weight
@@ -94,8 +96,10 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
+    from tokenspeed_kernel.ops.attention.dsa.query_gather import DcpQueryGather
diff -- test/runtime/test_kimi_k31.py
@@ -949,6 +949,7 @@ def test_k31_layers_take_the_attention_iris_state(
+    model.mapping = SimpleNamespace(attn=SimpleNamespace(kvp_size=1))
@@ -1336,7 +1337,11 @@ def test_the_query_norm_and_projection_match_the_two_launches(
-        layer, projected[:, :1536], projected[:, 1536:2048], q_norm
+        layer,
+        projected[:, :1536],
+        projected[:, 1536:2048],
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +215/-16
  - tests: `test/runtime/test_kimi_k31.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4062 - ci(k3.1): stabilize agentic perf and trim redundant coverage

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4062
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`；关联提交 `bf9f90b735d8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+37/-127，可读 patch 240 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +8/-4 (12 lines); hunks: -6,6 +6,10 @@ api_version: ci.tokenspeed.io/v1; -35,9 +39,9 @@ server:；`test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +3/-1 (4 lines); hunks: -34,6 +34,7 @@ server:; -91,5 +92,6 @@ report:。
- 代码 diff 细节:
  - `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +8/-4 (12 lines); hunks: -6,6 +6,10 @@ api_version: ci.tokenspeed.io/v1; -35,9 +39,9 @@ server:
  - `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +3/-1 (4 lines); hunks: -34,6 +34,7 @@ server:; -91,5 +92,6 @@ report:
- 关键代码摘录:

```diff
diff -- test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -6,6 +6,10 @@ api_version: ci.tokenspeed.io/v1
+# Its speculator-free batch-1 graph also guards the TP8/EP1 startup deadlock
+# that the old random performance job covered. Keep --cudagraph-capture-sizes
+# including 1: the failure occurred during capture, before the first request.
+#
@@ -35,9 +39,9 @@ server:
-    --max-num-seqs 16
diff -- test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml
@@ -34,6 +34,7 @@ server:
+    --synthetic-acceptance-length 3.81
@@ -91,5 +92,6 @@ report:
+# Synthetic acceptance 3.81, 64 SWE-Smith conversations at concurrency 32.
-  32: [24.8, 9400]
+  32: [32.0, 11750]
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +8/-4; `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +3/-1
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/kimi-k3.1-pro-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4065 - fix(k3.1): size the KVP top-k merge without Iris off gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4065
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `2f509da68d57`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+16/-0，可读 patch 30 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +3/-0 (3 lines); hunks: -538,6 +538,9 @@ def kvp_decode_topk_merge_capacity(self, max_rows: int) -> t...; symbols: kvp_decode_topk_merge_capacity，涉及 `kvp_decode_topk_merge_capacity`；`test/runtime/test_kimi_k31.py` modified +13/-0 (13 lines); hunks: -932,6 +932,19 @@ def test_a_k31_decode_step_reads_its_query_and_index_projec...; symbols: test_a_k31_decode_step_reads_its_query_and_index_projections, test_the_kvp_decode_topk_merge_holds_no_rows_off_gfx950, test_k31_layers_take_the_attention_iris_state，涉及 `test_a_k31_decode_step_reads_its_query_and_index_projections, test_the_kvp_decode_topk_merge_holds_no_rows_off_gfx950, test_k31_layers_take_the_attention_iris_state`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +3/-0 (3 lines); hunks: -538,6 +538,9 @@ def kvp_decode_topk_merge_capacity(self, max_rows: int) -> t...; symbols: kvp_decode_topk_merge_capacity
  - `test/runtime/test_kimi_k31.py` modified +13/-0 (13 lines); hunks: -932,6 +932,19 @@ def test_a_k31_decode_step_reads_its_query_and_index_projec...; symbols: test_a_k31_decode_step_reads_its_query_and_index_projections, test_the_kvp_decode_topk_merge_holds_no_rows_off_gfx950, test_k31_layers_take_the_attention_iris_state
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -538,6 +538,9 @@ def kvp_decode_topk_merge_capacity(self, max_rows: int) -> tuple[int, int]:
+        # Only gfx950 merges through Iris, which is packaged for ROCm only.
+        if not current_platform().is_cdna4:
+            return 0, 0
diff -- test/runtime/test_kimi_k31.py
@@ -932,6 +932,19 @@ def test_a_k31_decode_step_reads_its_query_and_index_projections(fused, packed)
+@pytest.mark.skipif(
+    current_platform().is_cdna4, reason="gfx950 merges the KVP top-k through Iris"
+)
+def test_the_kvp_decode_topk_merge_holds_no_rows_off_gfx950() -> None:
+    """Off gfx950, return zero capacity without importing ROCm-only Iris."""
+    from tokenspeed.runtime.models import kimi_k31
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +3/-0
  - tests: `test/runtime/test_kimi_k31.py` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4066 - fix(k3): keep the prepared K3 communication state across a forward reload

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4066
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `9f7984fc53b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+79/-13，可读 patch 143 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +41/-12 (53 lines); hunks: -29,7 +29,7; -114,6 +114,17 @@ def _unified_tail_applicable(; symbols: _unified_tail_applicable, _kept, bodies, project_attention_partial，涉及 `_unified_tail_applicable, _kept, bodies`；`test/runtime/test_kimi_k3_comm_arming.py` modified +34/-0 (34 lines); hunks: -24,6 +24,7; -835,5 +836,38 @@ def test_prepare_staged_projection(; symbols: test_prepare_staged_projection, test_a_forward_reload_keeps_the_prepared_communication_state，涉及 `test_prepare_staged_projection, test_a_forward_reload_keeps_the_prepared_communication_state`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +41/-12 (53 lines); hunks: -29,7 +29,7; -114,6 +114,17 @@ def _unified_tail_applicable(; symbols: _unified_tail_applicable, _kept, bodies, project_attention_partial
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +34/-0 (34 lines); hunks: -24,6 +24,7; -835,5 +836,38 @@ def test_prepare_staged_projection(; symbols: test_prepare_staged_projection, test_a_forward_reload_keeps_the_prepared_communication_state
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -29,7 +29,7 @@
-from typing import TYPE_CHECKING, ClassVar
+from typing import TYPE_CHECKING, Any, ClassVar
@@ -114,6 +114,17 @@ def _unified_tail_applicable(
+def _kept(owner: str, name: str, initial: Any) -> Any:
+    """Return ``initial``, or the live ``owner`` class's value on re-execution.
+    A forward reload re-executes this module and patches the live classes in
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -24,6 +24,7 @@
+import time
@@ -835,5 +836,38 @@ def test_prepare_staged_projection(
+def test_a_forward_reload_keeps_the_prepared_communication_state(monkeypatch, request):
+    from tokenspeed_kernel.hot_reload import SourceTracker, reload_modules
+    from tokenspeed.runtime.models import kimi_k3_comm
+    from tokenspeed.runtime.models.kimi_k3_comm import K3AttnComm, K3MoeTailComm
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +41/-12
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +34/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3978 - perf(k3.1): fuse the KDA prefill conv and speed up the retained verify on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3978
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_kimi_k3_kda_eager_commit.py`；关联提交 `92a1cc6da6ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+2305/-144，可读 patch 3548 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_kda.py` modified +5/-4 (9 lines); hunks: -34,9 +34,10; -181,7 +182,7 @@ def _backend_config(device: str, *, spec_tokens: int = 1):; symbols: _backend_config, _backend，涉及 `_backend_config, _backend`；`test/runtime/test_kimi_k3_kda_eager_commit.py` modified +6/-1 (7 lines); hunks: -276,7 +276,9 @@ def test_packed_qkv_views_keep_projection_storage_and_stride():; -303,6 +305,7 @@ def _reference_round(harness, pages, inputs, accepted, *, sl...; symbols: test_packed_qkv_views_keep_projection_storage_and_stride, _reference_round, forward，涉及 `test_packed_qkv_views_keep_projection_storage_and_stride, _reference_round, forward`；`python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +64/-19 (83 lines); hunks: -53,6 +53,7; -2074,6 +2075,7 @@ def forward_extend(; symbols: forward_extend，涉及 `forward_extend`；`python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +46/-4 (50 lines); hunks: -25,6 +25,7; -33,6 +34,7; symbols: resolve_kda_backend, _prefill_scan_fuses_conv，涉及 `resolve_kda_backend, _prefill_scan_fuses_conv`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_kda.py` modified +5/-4 (9 lines); hunks: -34,9 +34,10; -181,7 +182,7 @@ def _backend_config(device: str, *, spec_tokens: int = 1):; symbols: _backend_config, _backend
  - `test/runtime/test_kimi_k3_kda_eager_commit.py` modified +6/-1 (7 lines); hunks: -276,7 +276,9 @@ def test_packed_qkv_views_keep_projection_storage_and_stride():; -303,6 +305,7 @@ def _reference_round(harness, pages, inputs, accepted, *, sl...; symbols: test_packed_qkv_views_keep_projection_storage_and_stride, _reference_round, forward
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +64/-19 (83 lines); hunks: -53,6 +53,7; -2074,6 +2075,7 @@ def forward_extend(; symbols: forward_extend
  - `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +46/-4 (50 lines); hunks: -25,6 +25,7; -33,6 +34,7; symbols: resolve_kda_backend, _prefill_scan_fuses_conv
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba2.py` modified +6/-0 (6 lines); hunks: -27,6 +27,7; -193,6 +194,7 @@ def _prefill_scan(; symbols: _prefill_scan
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_kda.py
@@ -34,9 +34,10 @@
-# The chunked-prefill KDA path resolves to the flash-linear-attention ("fla")
-# solution, an optional reference dependency not installed in CI. Tests that
-# exercise it skip when it is absent (mirrors the kernel-level KDA tests).
+# The chunked-prefill KDA path resolves to the "triton" solution, which runs
+# flash-linear-attention (fla), an optional reference dependency not installed
+# in CI. Tests that exercise it skip when it is absent (mirrors the
diff -- test/runtime/test_kimi_k3_kda_eager_commit.py
@@ -276,7 +276,9 @@ def test_packed_qkv_views_keep_projection_storage_and_stride():
-def _reference_round(harness, pages, inputs, accepted, *, slots, prefill, layers=None):
+def _reference_round(
+    harness, pages, inputs, accepted, *, slots, prefill, layers=None, fused_conv=False
+):
@@ -303,6 +305,7 @@ def _reference_round(harness, pages, inputs, accepted, *, slots, prefill, layers
+            options["fused_conv"] = fused_conv
diff -- python/tokenspeed/runtime/layers/attention/backends/state/mamba.py
@@ -53,6 +53,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_kda.py` modified +5/-4; `test/runtime/test_kimi_k3_kda_eager_commit.py` modified +6/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +64/-19; `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +46/-4; `python/tokenspeed/runtime/layers/attention/backends/state/mamba2.py` modified +6/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/decode.py` modified +779/-27; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/kda/prefill.py` modified +446/-49; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/conv/causal_conv1d_rows.py` added +170/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_kda.py`, `test/runtime/test_kimi_k3_kda_eager_commit.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3979 - perf(k3.1): faster decode MoE, dense GEMMs and AttnRes collectives on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3979
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_eagle3.py` 等 17 个文件；关联提交 `505e21856eb0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+3564/-516，可读 patch 5994 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +151/-40 (191 lines); hunks: -1040,6 +1040,16 @@ class _AttentionPremix:; -2225,12 +2235,12 @@ def forward(self, hidden_states: torch.Tensor) -> torch....; symbols: _AttentionPremix, _AttentionBankPremix, _GatedProjectionReduce, forward，涉及 `_AttentionPremix, _AttentionBankPremix, _GatedProjectionReduce`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +53/-0 (53 lines); hunks: -343,6 +343,59 @@ def reduce_for_attnres(; symbols: reduce_for_attnres, reduce_and_mix, mix_for_moe，涉及 `reduce_for_attnres, reduce_and_mix, mix_for_moe`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +579/-0 (579 lines); hunks: -49,6 +49,11; -125,6 +130,7 @@ def __init__(; symbols: __init__, bank_supported, bank_preferred, bank，涉及 `__init__, bank_supported, bank_preferred`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +419/-101 (520 lines); hunks: -38,6 +38,11; -219,15 +224,17 @@ def _k3moe_gather_send(; symbols: _k3moe_gather_send, _k3moe_mfma_send, _k3moe_mfma_tile，涉及 `_k3moe_gather_send, _k3moe_mfma_send, _k3moe_mfma_tile`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +151/-40 (191 lines); hunks: -1040,6 +1040,16 @@ class _AttentionPremix:; -2225,12 +2235,12 @@ def forward(self, hidden_states: torch.Tensor) -> torch....; symbols: _AttentionPremix, _AttentionBankPremix, _GatedProjectionReduce, forward
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +53/-0 (53 lines); hunks: -343,6 +343,59 @@ def reduce_for_attnres(; symbols: reduce_for_attnres, reduce_and_mix, mix_for_moe
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +579/-0 (579 lines); hunks: -49,6 +49,11; -125,6 +130,7 @@ def __init__(; symbols: __init__, bank_supported, bank_preferred, bank
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +419/-101 (520 lines); hunks: -38,6 +38,11; -219,15 +224,17 @@ def _k3moe_gather_send(; symbols: _k3moe_gather_send, _k3moe_mfma_send, _k3moe_mfma_tile
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +216/-23 (239 lines); hunks: -26,15 +26,16; -47,16 +48,30; symbols: _k3_two_shot_heap_bytes, _k3_gather_run, cost, _k3_gather_warmup_variants
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1040,6 +1040,16 @@ class _AttentionPremix:
+@dataclass
+class _AttentionBankPremix:
+    """A layer's AttnRes attention-input mix over its block snapshots, for the
+    previous layer's gathered MoE tail to apply. ``out`` receives the mixed
+    input if the tail did; the tail then also stored the snapshot it owes."""
+    mix: _AttnResMixSpec
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -343,6 +343,59 @@ def reduce_for_attnres(
+    def reduce_and_mix(
+        self,
+        partial: torch.Tensor,
+        prefix: torch.Tensor | None,
+        block_residual: torch.Tensor,
+        num_valid_blocks: int,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py
@@ -49,6 +49,11 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +151/-40; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +53/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/attnres.py` modified +579/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/moetail_gather.py` modified +419/-101; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +216/-23; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +36/-22
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py` modified +36/-18; `test/runtime/test_kimi_k3_attn_res.py` modified +38/-12
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_kimi3_sorted_routing_gfx950.py`, `test/runtime/test_kimi_k3_attn_res.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3980 - perf(k3.1): faster DSA prefill top-k and MXFP4 MoE prefill stage 1 on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3980
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py`；关联提交 `9bdb146b8c2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1815/-234，可读 patch 3161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6 (19 lines); hunks: -5414,14 +5414,13 @@ def _dspark_capture_stream(; -5542,9 +5541,10 @@ def capture_tap(layer_idx: int) -> None:; symbols: _dspark_capture_stream, _sharded_residual_stream, capture_tap，涉及 `_dspark_capture_stream, _sharded_residual_stream, capture_tap`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +77/-6 (83 lines); hunks: -241,17 +241,26 @@ def test_declined_sharded_mix_gathers_before_the_ordinary_...; -314,6 +323,69 @@ def test_backbone_captures_gathered_rows_and_returns_the_pr...; symbols: test_declined_sharded_mix_gathers_before_the_ordinary_reduce, _FakeLayer, __init__, pre_attention_mix，涉及 `test_declined_sharded_mix_gathers_before_the_ordinary_reduce, _FakeLayer, __init__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +12/-9 (21 lines); hunks: -534,9 +534,9 @@ def iris_k3attn_pull_scatter_published(; -554,7 +554,7 @@ def iris_k3attn_pull_scatter_published(; symbols: iris_k3attn_pull_scatter_published, _side_stream, _published_tiles，涉及 `iris_k3attn_pull_scatter_published, _side_stream, _published_tiles`；`test/runtime/test_kimi_k31.py` modified +13/-0 (13 lines); hunks: -1823,6 +1823,19 @@ def test_prefill_topk_matches_the_causal_reference(prefix...; symbols: test_prefill_topk_matches_the_causal_reference，涉及 `test_prefill_topk_matches_the_causal_reference`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6 (19 lines); hunks: -5414,14 +5414,13 @@ def _dspark_capture_stream(; -5542,9 +5541,10 @@ def capture_tap(layer_idx: int) -> None:; symbols: _dspark_capture_stream, _sharded_residual_stream, capture_tap
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +77/-6 (83 lines); hunks: -241,17 +241,26 @@ def test_declined_sharded_mix_gathers_before_the_ordinary_...; -314,6 +323,69 @@ def test_backbone_captures_gathered_rows_and_returns_the_pr...; symbols: test_declined_sharded_mix_gathers_before_the_ordinary_reduce, _FakeLayer, __init__, pre_attention_mix
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +12/-9 (21 lines); hunks: -534,9 +534,9 @@ def iris_k3attn_pull_scatter_published(; -554,7 +554,7 @@ def iris_k3attn_pull_scatter_published(; symbols: iris_k3attn_pull_scatter_published, _side_stream, _published_tiles
  - `test/runtime/test_kimi_k31.py` modified +13/-0 (13 lines); hunks: -1823,6 +1823,19 @@ def test_prefill_topk_matches_the_causal_reference(prefix...; symbols: test_prefill_topk_matches_the_causal_reference
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -5414,14 +5414,13 @@ def _dspark_capture_stream(
-        self, hidden_states: torch.Tensor, capturing_streams: bool
+        self, hidden_states: torch.Tensor
-            or capturing_streams
@@ -5542,9 +5541,10 @@ def capture_tap(layer_idx: int) -> None:
-        stream = KimiLinearModel._sharded_residual_stream(
-            self, prefix_sum, capture_dflash or dspark_context is not None
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -241,17 +241,26 @@ def test_declined_sharded_mix_gathers_before_the_ordinary_reduce():
-    def __init__(self, index, rank):
+    def __init__(self, index, rank, write_idx=-1):
+        self.write_idx = write_idx
-        return SimpleNamespace(name=("pre", self.index), block_write_idx=-1)
+        return SimpleNamespace(name=("pre", self.index), block_write_idx=self.write_idx)
-    def __call__(self, positions, prefix_sum, ctx, block_residual, residual_stream):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py
@@ -534,9 +534,9 @@ def iris_k3attn_pull_scatter_published(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +12/-9
  - tests: `test/runtime/test_kimi_k3_sharded_residual.py` modified +77/-6; `test/runtime/test_kimi_k31.py` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4077 - perf(k3): skip two Multimem staging copies per K3 prefill layer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4077
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `4c49c9361677`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+266/-36，可读 patch 472 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +36/-13 (49 lines); hunks: -42,7 +42,6; -322,7 +321,12 @@ def reduce_for_attnres(; symbols: reduce_for_attnres, inject_residual, acquire_shared_output, up_proj_inject_ar，涉及 `reduce_for_attnres, inject_residual, acquire_shared_output`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +7/-2 (9 lines); hunks: -4048,11 +4048,16 @@ def forward(; -4078,7 +4083,7 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_comm_arming.py` modified +9/-4 (13 lines); hunks: -773,7 +773,7 @@ def test_staged_projection_window(monkeypatch, rows, eligible):; -785,11 +785,16 @@ def test_staged_projection_reduce_returns_a_copy(monkeypat...; symbols: test_staged_projection_window, test_staged_projection_reduce_returns_a_copy, test_staged_projection_reduce_copies_only_the_residual，涉及 `test_staged_projection_window, test_staged_projection_reduce_returns_a_copy, test_staged_projection_reduce_copies_only_the_residual`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefix_...; symbols: up_proj_inject_ar，涉及 `up_proj_inject_ar`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +36/-13 (49 lines); hunks: -42,7 +42,6; -322,7 +321,12 @@ def reduce_for_attnres(; symbols: reduce_for_attnres, inject_residual, acquire_shared_output, up_proj_inject_ar
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +7/-2 (9 lines); hunks: -4048,11 +4048,16 @@ def forward(; -4078,7 +4083,7 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +9/-4 (13 lines); hunks: -773,7 +773,7 @@ def test_staged_projection_window(monkeypatch, rows, eligible):; -785,11 +785,16 @@ def test_staged_projection_reduce_returns_a_copy(monkeypat...; symbols: test_staged_projection_window, test_staged_projection_reduce_returns_a_copy, test_staged_projection_reduce_copies_only_the_residual
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefix_...; symbols: up_proj_inject_ar
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -42,7 +42,6 @@
-    multimem_stage,
@@ -322,7 +321,12 @@ def reduce_for_attnres(
-        """Return the residual and optional delta consumed by the AttnRes mixer."""
+        """Return the residual and optional delta consumed by the AttnRes mixer.
+        A multimem-reduced delta stays in the staging buffer: add it into owned
+        storage before the MoE's shared partial (``acquire_shared_output``)
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -4048,11 +4048,16 @@ def forward(
+        # Wide shared partials land in the Multimem buffer the tail reduces in place.
+        shared_out = self.comm.acquire_shared_output(num_tokens)
-        fused_inputs = self._latent_input_projections(hidden_states, shared_out=None)
+        fused_inputs = self._latent_input_projections(
+            hidden_states, shared_out=shared_out
+        )
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -773,7 +773,7 @@ def test_staged_projection_window(monkeypatch, rows, eligible):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +36/-13; `python/tokenspeed/runtime/models/kimi_k3.py` modified +7/-2
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +9/-4; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4004 - feat(kimi-k3): route attention-TP slices under attention DP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4004
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `53c1c08ed5fa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+308/-73，可读 patch 614 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +113/-41 (154 lines); hunks: -57,7 +57,7; -129,6 +129,8; symbols: KimiLinearMLP, __init__, _check_k3_expert_placement, attn_tp_route_slices，涉及 `KimiLinearMLP, __init__, _check_k3_expert_placement`；`test/runtime/test_kimi_k3_moe_attn_dp.py` modified +185/-28 (213 lines); hunks: -37,20 +37,22; -77,12 +79,14 @@ def test_attn_dp_rejects_partial_world_layout_before_backend...; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, __init__，涉及 `test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +113/-41 (154 lines); hunks: -57,7 +57,7; -129,6 +129,8; symbols: KimiLinearMLP, __init__, _check_k3_expert_placement, attn_tp_route_slices
  - `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +185/-28 (213 lines); hunks: -37,20 +37,22; -77,12 +79,14 @@ def test_attn_dp_rejects_partial_world_layout_before_backend...; symbols: test_attn_dp_rejects_partial_world_layout_before_backend_setup, test_attn_dp_replicates_dense_weights_and_selects_transport, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -57,7 +57,7 @@
-from collections.abc import Iterable
+from collections.abc import Iterable, Sequence
@@ -129,6 +129,8 @@
+    token_all_gather,
+    token_reduce_scatter,
@@ -138,6 +140,7 @@
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -37,20 +37,22 @@
+from tokenspeed.runtime.execution.query_shard import scatter_count
-from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE
+from tokenspeed.runtime.models.kimi_k3 import KimiLinearMoE, attn_tp_route_slices
-@pytest.mark.parametrize("dp,ep,world", [(4, 2, 4), (2, 4, 4), (4, 4, 8)])
+# (attention DP, MoE EP, world): the expert group must span every attention rank.
+@pytest.mark.parametrize("dp,ep,world", [(4, 2, 4), (2, 2, 4), (4, 4, 8), (2, 8, 16)])
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +113/-41
  - tests: `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +185/-28
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_attn_dp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4205 - perf(attention): fuse K3.1 prefill value gating

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4205
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；关联提交 `d24a97a1d067`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+27/-14，可读 patch 161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +1/-2 (3 lines); hunks: -783,10 +783,9 @@ def _attend(; symbols: _attend，涉及 `_attend`；`test/runtime/test_kimi_k31.py` modified +6/-3 (9 lines); hunks: -2752,7 +2752,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_...; -2765,7 +2765,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_...; symbols: test_k31_attention_matches_dense_mla_and_replays_in_a_decode_graph, q_b_proj, sparse_prefill，涉及 `test_k31_attention_matches_dense_mla_and_replays_in_a_decode_graph, q_b_proj, sparse_prefill`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +2/-1 (3 lines); hunks: -510,7 +510,8 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate，涉及 `test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +1/-2 (3 lines); hunks: -783,10 +783,9 @@ def _attend(; symbols: _attend
  - `test/runtime/test_kimi_k31.py` modified +6/-3 (9 lines); hunks: -2752,7 +2752,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_...; -2765,7 +2765,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_...; symbols: test_k31_attention_matches_dense_mla_and_replays_in_a_decode_graph, q_b_proj, sparse_prefill
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +2/-1 (3 lines); hunks: -510,7 +510,8 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_on...; symbols: test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -783,10 +783,9 @@ def _attend(
-        # Decode gates in the value projection; an FP8 o_proj gates in its input quant.
+        # An FP8 o_proj gates in its input quant; BF16 gates in the value projection.
-            and ctx.num_extends == 0
diff -- test/runtime/test_kimi_k31.py
@@ -2752,7 +2752,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_decode_graph(
-    prompt = 40
+    prompt = 256
@@ -2765,7 +2765,7 @@ def test_k31_attention_matches_dense_mla_and_replays_in_a_decode_graph(
-        blocks=[5],
+        blocks=[5, 6, 7],
@@ -3596,7 +3596,10 @@ def q_b_proj(q_norm):
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -510,7 +510,8 @@ def test_mla_forward_takes_precomputed_qkv_a_and_projects_only_the_gate():
-    assert attention._gate_project_output.call_args.args[1] is gate
+    assert attention._sparse_attention.call_args.args[6] is gate
+    assert attention._gate_project_output.call_args.args[1] is None
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +1/-2
  - tests: `test/runtime/test_kimi_k31.py` modified +6/-3; `test/runtime/test_kimi_k3_sharded_residual.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4192 - perf(gemm): one packed K3 MLA QKV-a/gate GEMM through the decode-verify rows on every GPU

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4192
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `769dc7cf892e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+8/-24，可读 patch 72 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-18 (21 lines); hunks: -130,12 +130,13 @@ def test_kimi3_shared_projection_falls_back_for_noncanonic...; -149,22 +150,6 @@ def test_kimi3_mla_projection_owns_schedule_selection() ->...; symbols: test_kimi3_shared_projection_falls_back_for_noncanonical_shape, test_kimi3_mla_projection_owns_schedule_selection, test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule，涉及 `test_kimi3_shared_projection_falls_back_for_noncanonical_shape, test_kimi3_mla_projection_owns_schedule_selection, test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +5/-6 (11 lines); hunks: -3214,10 +3214,10 @@ def prefers_gluon_rowcta_bf16_gemv_gfx950(n: int, k: int...; -3530,7 +3530,7 @@ def kimi3_mla_qkv_gate_projection(; symbols: prefers_gluon_rowcta_bf16_gemv_gfx950, kimi3_mla_qkv_gate_projection，涉及 `prefers_gluon_rowcta_bf16_gemv_gfx950, kimi3_mla_qkv_gate_projection`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-18 (21 lines); hunks: -130,12 +130,13 @@ def test_kimi3_shared_projection_falls_back_for_noncanonic...; -149,22 +150,6 @@ def test_kimi3_mla_projection_owns_schedule_selection() ->...; symbols: test_kimi3_shared_projection_falls_back_for_noncanonical_shape, test_kimi3_mla_projection_owns_schedule_selection, test_kimi3_mla_projection_preserves_non_cdna_prefill_schedule
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +5/-6 (11 lines); hunks: -3214,10 +3214,10 @@ def prefers_gluon_rowcta_bf16_gemv_gfx950(n: int, k: int...; -3530,7 +3530,7 @@ def kimi3_mla_qkv_gate_projection(; symbols: prefers_gluon_rowcta_bf16_gemv_gfx950, kimi3_mla_qkv_gate_projection
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/test_kimi_prefill_ops.py
@@ -130,12 +130,13 @@ def test_kimi3_shared_projection_falls_back_for_noncanonical_shape() -> None:
-def test_kimi3_mla_projection_owns_schedule_selection() -> None:
+@pytest.mark.parametrize("is_cdna4", [True, False])
+def test_kimi3_mla_projection_owns_schedule_selection(is_cdna4: bool) -> None:
-        return_value=SimpleNamespace(is_cdna4=True, is_cdna5=False),
+        return_value=SimpleNamespace(is_cdna4=is_cdna4, is_cdna5=False),
@@ -149,22 +150,6 @@ def test_kimi3_mla_projection_owns_schedule_selection() -> None:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py
@@ -3214,10 +3214,10 @@ def prefers_gluon_rowcta_bf16_gemv_gfx950(n: int, k: int) -> bool:
-# Through the decode-verify rows one CDNA4 GEMM over the packed QKV/gate
-# weight beats two over its halves: hipBLASLt runs each half no faster than
+# Through the decode-verify rows one GEMM over the packed QKV/gate
+# weight beats two over its halves: cuBLAS and hipBLASLt run each half no faster than
-_KIMI3_MLA_CDNA4_FUSED_MAX_M = 512
+_KIMI3_MLA_FUSED_MAX_M = 512
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +3/-18
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +5/-6
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4203 - feat(spec): serve Kimi-K3.1's v1 and v2 DFlash2 drafts on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4203
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py`, `test/runtime/test_kimi_k3_cache_pool.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；关联提交 `5154e3244ed1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+4552/-181，可读 patch 5502 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +41/-44 (85 lines); hunks: -32,11 +32,11; -114,9 +114,9 @@ class KimiK3Recipe(CacheRecipe):; symbols: KimiK3Recipe, num_target_layers, draft_window_tokens, group_ids，涉及 `KimiK3Recipe, num_target_layers, draft_window_tokens`；`test/runtime/test_kimi_k3_cache_pool.py` modified +173/-2 (175 lines); hunks: -38,9 +38,10; -500,6 +501,176 @@ def test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded...; symbols: test_kimi_k3_draft_mla_cache_retains_full_history, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k3_sliding_mla_block_draft_owns_an_unsharded_window_group, test_dflash_window_tokens_need_every_layer_to_slide_without_a_sink，涉及 `test_kimi_k3_draft_mla_cache_retains_full_history, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k3_sliding_mla_block_draft_owns_an_unsharded_window_group`；`tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +53/-1 (54 lines); hunks: -169,6 +169,58 @@ def test_attn_res_public_block_major_dispatch_matches_refer...; -197,7 +249,7 @@ def capture_selection(*args, **kwargs):; symbols: test_attn_res_public_block_major_dispatch_matches_reference, test_attn_res_without_output_norm_matches_reference, test_attn_res_large_prefill_dispatch_boundary, capture_selection，涉及 `test_attn_res_public_block_major_dispatch_matches_reference, test_attn_res_without_output_norm_matches_reference, test_attn_res_large_prefill_dispatch_boundary`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +41/-44 (85 lines); hunks: -32,11 +32,11; -114,9 +114,9 @@ class KimiK3Recipe(CacheRecipe):; symbols: KimiK3Recipe, num_target_layers, draft_window_tokens, group_ids
  - `test/runtime/test_kimi_k3_cache_pool.py` modified +173/-2 (175 lines); hunks: -38,9 +38,10; -500,6 +501,176 @@ def test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded...; symbols: test_kimi_k3_draft_mla_cache_retains_full_history, test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group, test_kimi_k3_sliding_mla_block_draft_owns_an_unsharded_window_group, test_dflash_window_tokens_need_every_layer_to_slide_without_a_sink
  - `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +53/-1 (54 lines); hunks: -169,6 +169,58 @@ def test_attn_res_public_block_major_dispatch_matches_refer...; -197,7 +249,7 @@ def capture_selection(*args, **kwargs):; symbols: test_attn_res_public_block_major_dispatch_matches_reference, test_attn_res_without_output_norm_matches_reference, test_attn_res_large_prefill_dispatch_boundary, capture_selection
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -32,11 +32,11 @@
-draft, K and V planes for a GQA (MHA) block draft. A GQA block draft whose
-every layer slides owns a sliding-window group instead, which retains only its
+draft, K and V planes for a GQA (MHA) block draft. A block draft whose every
+layer slides owns a sliding-window group instead, which retains only its
-K and V pages ride in two of the target's MLA planes, padded to the page
-stride its own packing gives them there.
diff -- test/runtime/test_kimi_k3_cache_pool.py
@@ -38,9 +38,10 @@
-    """DFlash2 SWA changes compute visibility, never draft KV retention."""
+    """An MLA draft that drafts no block keeps its whole history, even when
+    its layers slide: there the window only masks what it computes."""
-    recipe = kimi_recipe(draft_layers=num_draft_layers)
+    recipe = kimi_recipe(draft_layers=num_draft_layers, draft_window=1024)
@@ -500,6 +501,176 @@ def test_kimi_k3_sliding_gqa_block_draft_owns_an_unsharded_window_group() -> Non
diff -- tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py
@@ -169,6 +169,58 @@ def test_attn_res_public_block_major_dispatch_matches_reference() -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +41/-44
  - tests: `test/runtime/test_kimi_k3_cache_pool.py` modified +173/-2; `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py` modified +53/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_cache_pool.py`, `tokenspeed-kernel/test/amd/ops/test_kimi3_prefill_gluon_amd.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4214 - fix(kimi-k3): rewrite post-load derived weights in place on a live update

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4214
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_latent_front.py`；关联提交 `20ea9917474f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+89/-15，可读 patch 163 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-15 (46 lines); hunks: -3057,7 +3057,9 @@ def pack_input_projection_weights(self) -> None:; -3070,8 +3072,9 @@ def pack_input_projection_weights(self) -> None:; symbols: pack_input_projection_weights, __init__, fold_attn_res_weights，涉及 `pack_input_projection_weights, __init__, fold_attn_res_weights`；`test/runtime/test_kimi_k3_attn_res.py` modified +39/-0 (39 lines); hunks: -45,6 +45,7; -83,6 +84,44 @@ def _bind_dense_mlp(layer):; symbols: _bind_dense_mlp, TestAttnResTests, test_attn_res_fold_rewrites_its_products_in_place, load，涉及 `_bind_dense_mlp, TestAttnResTests, test_attn_res_fold_rewrites_its_products_in_place`；`test/runtime/test_kimi_k3_latent_front.py` modified +19/-0 (19 lines); hunks: -142,6 +142,25 @@ def build_layer(monkeypatch, *, alt_stream):; symbols: build_layer, test_repacking_after_a_live_update_keeps_the_packed_storage, forward_context，涉及 `build_layer, test_repacking_after_a_live_update_keeps_the_packed_storage, forward_context`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-15 (46 lines); hunks: -3057,7 +3057,9 @@ def pack_input_projection_weights(self) -> None:; -3070,8 +3072,9 @@ def pack_input_projection_weights(self) -> None:; symbols: pack_input_projection_weights, __init__, fold_attn_res_weights
  - `test/runtime/test_kimi_k3_attn_res.py` modified +39/-0 (39 lines); hunks: -45,6 +45,7; -83,6 +84,44 @@ def _bind_dense_mlp(layer):; symbols: _bind_dense_mlp, TestAttnResTests, test_attn_res_fold_rewrites_its_products_in_place, load
  - `test/runtime/test_kimi_k3_latent_front.py` modified +19/-0 (19 lines); hunks: -142,6 +142,25 @@ def build_layer(monkeypatch, *, alt_stream):; symbols: build_layer, test_repacking_after_a_live_update_keeps_the_packed_storage, forward_context
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3057,7 +3057,9 @@ def pack_input_projection_weights(self) -> None:
-        leaves the separate composition working unchanged.
+        leaves the separate composition working unchanged. A live weight
+        update re-runs this; the packed tensor is written in place so captured
+        CUDA graphs keep its address.
@@ -3070,8 +3072,9 @@ def pack_input_projection_weights(self) -> None:
-        self.packed_input_projection_weight = torch.cat(
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -45,6 +45,7 @@
+from tokenspeed.runtime.layers.linear import ReplicatedLinear  # noqa: E402
@@ -83,6 +84,44 @@ def _bind_dense_mlp(layer):
+    def test_attn_res_fold_rewrites_its_products_in_place(self):
+        layer = kimi_k3.KimiLinearDecoderLayer.__new__(kimi_k3.KimiLinearDecoderLayer)
+        torch.nn.Module.__init__(layer)
+        layer.self_attention_res_norm = RMSNorm(_HIDDEN, eps=_EPS)
diff -- test/runtime/test_kimi_k3_latent_front.py
@@ -142,6 +142,25 @@ def build_layer(monkeypatch, *, alt_stream):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-15
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +39/-0; `test/runtime/test_kimi_k3_latent_front.py` modified +19/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_latent_front.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4239 - perf(gemm): fuse K3 projection and residual adds with CuTe DSL

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4239
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py`；关联提交 `707acf153dda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+1609/-12，可读 patch 1700 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py` modified +117/-5 (122 lines); hunks: -19,13 +19,127; -63,22 +177,20 @@ def test_skinny_add3_matches_reference(m):; symbols: test_cutlass_add3_rounding_and_strided_residuals, test_cutlass_add3_auto_warms_configs_and_replays_changed_rows, run, test_cutlass_add3_addresses_rows_beyond_int32，涉及 `test_cutlass_add3_rounding_and_strided_residuals, test_cutlass_add3_auto_warms_configs_and_replays_changed_rows, run`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3_kernel.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: _load_residual, PersistentAdd3Gemm, __init__, _setup_attributes，涉及 `_load_residual, PersistentAdd3Gemm, __init__`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: GemmConfig, _configurations, _select_config, _Gemm，涉及 `GemmConfig, _configurations, _select_config`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +34/-7 (41 lines); hunks: -3790,20 +3790,21 @@ def kimi3_latent_projection_add3(; -3835,6 +3836,7 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3，涉及 `kimi3_latent_projection_add3`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py` modified +117/-5 (122 lines); hunks: -19,13 +19,127; -63,22 +177,20 @@ def test_skinny_add3_matches_reference(m):; symbols: test_cutlass_add3_rounding_and_strided_residuals, test_cutlass_add3_auto_warms_configs_and_replays_changed_rows, run, test_cutlass_add3_addresses_rows_beyond_int32
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3_kernel.py` added +1156/-0 (1156 lines); hunks: -0,0 +1,1156; symbols: _load_residual, PersistentAdd3Gemm, __init__, _setup_attributes
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: GemmConfig, _configurations, _select_config, _Gemm
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +34/-7 (41 lines); hunks: -3790,20 +3790,21 @@ def kimi3_latent_projection_add3(; -3835,6 +3836,7 @@ def kimi3_latent_projection_add3(; symbols: kimi3_latent_projection_add3
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md` modified +13/-0 (13 lines); hunks: -3,6 +3,19
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py
@@ -19,13 +19,127 @@
-"""K3 fused skinny-add3 correctness and capture-safety contracts."""
+"""K3 fused projection-add3 correctness and capture-safety contracts."""
+from utils import assert_no_cute_compile
+@pytest.mark.skipif(
+    not torch.cuda.is_available() or not current_platform().is_blackwell,
+    reason="requires Blackwell",
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3_kernel.py
@@ -0,0 +1,1156 @@
+# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: BSD-3-Clause
+# Redistribution and use in source and binary forms, with or without
+# modification, are permitted provided that the following conditions are met:
+# 1. Redistributions of source code must retain the above copyright notice, this
+# list of conditions and the following disclaimer.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3.py
@@ -0,0 +1,289 @@
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py` modified +117/-5
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3_kernel.py` added +1156/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/linear_add3.py` added +289/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +34/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_add3.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4230 - perf(kimi-k3): one launch per decode all-reduce + AttnRes junction past the chain

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4230
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `81d2acff52f2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1193/-13，可读 patch 1400 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +146/-4 (150 lines); hunks: -53,6 +53,7; -67,6 +68,8; symbols: attn_ar_eligible, K3AttnComm, __init__, prepare_staged_projection，涉及 `attn_ar_eligible, K3AttnComm, __init__`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +15/-1 (16 lines); hunks: -4192,8 +4192,13 @@ def forward(; -6042,6 +6047,15 @@ def prepare_communication_runtime(self, max_num_tokens: i...; symbols: forward, prepare_communication_runtime，涉及 `forward, prepare_communication_runtime`；`test/runtime/test_kimi_k3_comm_arming.py` modified +65/-0 (65 lines); hunks: -874,5 +874,70 @@ def test_a_forward_reload_keeps_the_prepared_communication_...; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, RecordingJunction, __init__，涉及 `test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, RecordingJunction`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1 (2 lines); hunks: -101,7 +101,7 @@ def inject_residual(shared_partial, prefix_sum):; symbols: inject_residual, up_proj_inject_ar，涉及 `inject_residual, up_proj_inject_ar`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +146/-4 (150 lines); hunks: -53,6 +53,7; -67,6 +68,8; symbols: attn_ar_eligible, K3AttnComm, __init__, prepare_staged_projection
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +15/-1 (16 lines); hunks: -4192,8 +4192,13 @@ def forward(; -6042,6 +6047,15 @@ def prepare_communication_runtime(self, max_num_tokens: i...; symbols: forward, prepare_communication_runtime
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +65/-0 (65 lines); hunks: -874,5 +874,70 @@ def test_a_forward_reload_keeps_the_prepared_communication_...; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, RecordingJunction, __init__
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1 (2 lines); hunks: -101,7 +101,7 @@ def inject_residual(shared_partial, prefix_sum):; symbols: inject_residual, up_proj_inject_ar
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -53,6 +53,7 @@
+from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResJunction
@@ -67,6 +68,8 @@
+    from tokenspeed.runtime.models.kimi_k3 import _AttentionBankPremix
@@ -80,6 +83,10 @@
+# AttnRes junction parities: attention and MoE junctions alternate, so another collective separates each parity's uses.
+_ATTENTION_JUNCTION = 0
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -4192,8 +4192,13 @@ def forward(
+            bank = (
+                attention_mix
+                if isinstance(attention_mix, _AttentionBankPremix)
+                else None
+            )
-                routed_latent, shared_partial, prefix_sum
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -874,5 +874,70 @@ def test_a_forward_reload_keeps_the_prepared_communication_state(monkeypatch, re
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +146/-4; `python/tokenspeed/runtime/models/kimi_k3.py` modified +15/-1
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +65/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4232 - perf(kimi-k3): one MoE front placement for every forward

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4232
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；关联提交 `e27bc4a13734`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+77/-20，可读 patch 192 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +11/-14 (25 lines); hunks: -2702,10 +2702,11 @@ def __init__(; -4124,7 +4125,6 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +28/-6 (34 lines); hunks: -52,6 +52,7 @@ def __init__(self) -> None:; -73,6 +74,14 @@ def branch(self):; symbols: __init__, branch, record_checkpoint, join_checkpoint，涉及 `__init__, branch, record_checkpoint`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +11/-14 (25 lines); hunks: -2702,10 +2702,11 @@ def __init__(; -4124,7 +4125,6 @@ def forward(; symbols: __init__, forward
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +28/-6 (34 lines); hunks: -52,6 +52,7 @@ def __init__(self) -> None:; -73,6 +74,14 @@ def branch(self):; symbols: __init__, branch, record_checkpoint, join_checkpoint
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2702,10 +2702,11 @@ def __init__(
-        # Router (gate+topk) and shared experts run on this stream during
-        # graph capture, overlapped with the main-stream routed chain
+        # Router (gate+topk) and shared experts run on this stream,
+        # overlapped with the main-stream routed chain
-        # stream (aux-stream collectives can deadlock across ranks).
+        # stream (aux-stream collectives can deadlock across ranks), except the
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -52,6 +52,7 @@ def __init__(self) -> None:
+        self.router_at: list[tuple[bool, bool]] = []
@@ -73,6 +74,14 @@ def branch(self):
+    def record_checkpoint(self):
+        assert self.inside_scope and self.inside_branch
+        self.events.append("routes")
+    def join_checkpoint(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +11/-14
  - tests: `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +28/-6
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4254 - test(kimi-k3): set up the AttnRes junction inputs in the NextN iris test

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4254
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `95ffcf492d88`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-0，可读 patch 18 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_kimi_k3_comm_arming.py` modified +4/-0 (4 lines); hunks: -107,6 +107,8 @@ def test_nextn_reuses_target_iris_state(monkeypatch):; -130,6 +132,8 @@ def moe():; symbols: test_nextn_reuses_target_iris_state, moe，涉及 `test_nextn_reuses_target_iris_state, moe`。
- 代码 diff 细节:
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +4/-0 (4 lines); hunks: -107,6 +107,8 @@ def test_nextn_reuses_target_iris_state(monkeypatch):; -130,6 +132,8 @@ def moe():; symbols: test_nextn_reuses_target_iris_state, moe
- 关键代码摘录:

```diff
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -107,6 +107,8 @@ def test_nextn_reuses_target_iris_state(monkeypatch):
+    # Server args resolve max_num_seqs before the model prepares communication.
+    monkeypatch.setitem(kimi_k3.global_server_args_dict, "max_num_seqs", 128)
@@ -130,6 +132,8 @@ def moe():
+        layer.k3_comm.mapping = mapping
+        layer.k3_comm.hidden_size = config.hidden_size
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_kimi_k3_comm_arming.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4235 - perf(kimi-k3): prefill junctions keep the residual row-owned in one launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4235
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；关联提交 `402ffe0a660e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1964/-263，可读 patch 2718 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +221/-7 (228 lines); hunks: -41,6 +41,7; -53,10 +54,14; symbols: K3AttnComm, __init__, prepare_staged_projection, prepare_row_junction，涉及 `K3AttnComm, __init__, prepare_staged_projection`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +52/-26 (78 lines); hunks: -1101,6 +1101,8 @@ def __call__(; -1113,17 +1115,24 @@ class _ShardedResidualStream:; symbols: __call__, _ShardedResidualStream, __init__, owned_span，涉及 `__call__, _ShardedResidualStream, __init__`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +126/-27 (153 lines); hunks: -34,7 +34,7; -89,7 +89,7 @@ def test_stream_records_owned_rows_and_gathers_them_back():; symbols: test_stream_records_owned_rows_and_gathers_them_back, test_declined_sharded_mix_gathers_before_the_ordinary_reduce, test_backbone_captures_gathered_rows_and_returns_the_premixed_output，涉及 `test_stream_records_owned_rows_and_gathers_them_back, test_declined_sharded_mix_gathers_before_the_ordinary_reduce, test_backbone_captures_gathered_rows_and_returns_the_premixed_output`；`test/runtime/test_kimi_k3_comm_arming.py` modified +131/-0 (131 lines); hunks: -858,6 +858,7 @@ def test_a_forward_reload_keeps_the_prepared_communication_s...; -943,5 +944,135 @@ def test_the_attnres_junction_mixes_at_most_its_sources(mo...; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, test_the_attnres_junction_mixes_at_most_its_sources, _recording_row_junction, RecordingRowJunction，涉及 `test_a_forward_reload_keeps_the_prepared_communication_state, test_the_attnres_junction_mixes_at_most_its_sources, _recording_row_junction`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +221/-7 (228 lines); hunks: -41,6 +41,7; -53,10 +54,14; symbols: K3AttnComm, __init__, prepare_staged_projection, prepare_row_junction
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +52/-26 (78 lines); hunks: -1101,6 +1101,8 @@ def __call__(; -1113,17 +1115,24 @@ class _ShardedResidualStream:; symbols: __call__, _ShardedResidualStream, __init__, owned_span
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +126/-27 (153 lines); hunks: -34,7 +34,7; -89,7 +89,7 @@ def test_stream_records_owned_rows_and_gathers_them_back():; symbols: test_stream_records_owned_rows_and_gathers_them_back, test_declined_sharded_mix_gathers_before_the_ordinary_reduce, test_backbone_captures_gathered_rows_and_returns_the_premixed_output
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +131/-0 (131 lines); hunks: -858,6 +858,7 @@ def test_a_forward_reload_keeps_the_prepared_communication_s...; -943,5 +944,135 @@ def test_the_attnres_junction_mixes_at_most_its_sources(mo...; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, test_the_attnres_junction_mixes_at_most_its_sources, _recording_row_junction, RecordingRowJunction
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +58/-1 (59 lines); hunks: -110,7 +110,9 @@ def inject_residual(shared_partial, prefix_sum):; -944,6 +946,8 @@ def gather_prefix(*args, **kwargs):; symbols: inject_residual, up_proj_inject_ar, gather_prefix
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -41,6 +41,7 @@
+    multimem_multicast_address,
@@ -53,10 +54,14 @@
-from tokenspeed_kernel.thirdparty.cuda.attn_res import AttnResJunction
+from tokenspeed_kernel.thirdparty.cuda.attn_res import (
+    AttnResJunction,
+    AttnResRowJunction,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1101,6 +1101,8 @@ def __call__(
+    Rank ``r`` keeps rows ``[r * local_rows, ...)``, ``local_rows = ceil(rows /
+    8)``, ``owned_rows`` of them (fewer on the last ranks of an uneven split).
@@ -1113,17 +1115,24 @@ class _ShardedResidualStream:
-        self.local_rows = rows // world_size
-        self.first_row = rank * self.local_rows
+        self.local_rows = ceil_div(rows, world_size)
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -34,7 +34,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +221/-7; `python/tokenspeed/runtime/models/kimi_k3.py` modified +52/-26
  - tests: `test/runtime/test_kimi_k3_sharded_residual.py` modified +126/-27; `test/runtime/test_kimi_k3_comm_arming.py` modified +131/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +58/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4286 - fix(kimi-k3): keep row-owned residuals off EP MoE layers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4286
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_sharded_residual.py`；关联提交 `c66b8326eb6e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+129/-28，可读 patch 257 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-7 (22 lines); hunks: -73,6 +73,7; -139,6 +140,17 @@ def _kept(owner: str, name: str, initial: Any) -> Any:; symbols: _kept, moe_takes_owned_rows, project_attention_partial, prepare_row_junction，涉及 `_kept, moe_takes_owned_rows, project_attention_partial`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-11 (15 lines); hunks: -212,6 +212,7; -4091,11 +4092,7 @@ def forward(; symbols: forward, _forward_fused_attnres_graph, _sharded_residual_stream，涉及 `forward, _forward_fused_attnres_graph, _sharded_residual_stream`；`test/runtime/test_kimi_k3_sharded_residual.py` modified +93/-1 (94 lines); hunks: -34,6 +34,7; -127,7 +128,7 @@ def _moe_layer(comm, moe, *, writes_block):; symbols: _moe_layer, stream, test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps, RecordingRowJunction，涉及 `_moe_layer, stream, test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps`；`test/runtime/test_kimi_k3_comm_arming.py` modified +15/-8 (23 lines); hunks: -1038,18 +1038,25 @@ def test_the_row_junction_mixes_at_most_its_sources(monk...; symbols: test_the_row_junction_mixes_at_most_its_sources, test_prepare_row_junction，涉及 `test_the_row_junction_mixes_at_most_its_sources, test_prepare_row_junction`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-7 (22 lines); hunks: -73,6 +73,7; -139,6 +140,17 @@ def _kept(owner: str, name: str, initial: Any) -> Any:; symbols: _kept, moe_takes_owned_rows, project_attention_partial, prepare_row_junction
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-11 (15 lines); hunks: -212,6 +212,7; -4091,11 +4092,7 @@ def forward(; symbols: forward, _forward_fused_attnres_graph, _sharded_residual_stream
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +93/-1 (94 lines); hunks: -34,6 +34,7; -127,7 +128,7 @@ def _moe_layer(comm, moe, *, writes_block):; symbols: _moe_layer, stream, test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps, RecordingRowJunction
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +15/-8 (23 lines); hunks: -1038,18 +1038,25 @@ def test_the_row_junction_mixes_at_most_its_sources(monk...; symbols: test_the_row_junction_mixes_at_most_its_sources, test_prepare_row_junction
  - `test/runtime/test_kimi_k3_attn_res.py` modified +2/-1 (3 lines); hunks: -44,6 +44,7; -690,7 +691,7 @@ def test_mixer_passes_an_explicit_residual_shard_to_moe(self...; symbols: test_mixer_passes_an_explicit_residual_shard_to_moe
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -73,6 +73,7 @@
+    from tokenspeed.runtime.distributed.mapping import Mapping
@@ -139,6 +140,17 @@ def _kept(owner: str, name: str, initial: Any) -> Any:
+def moe_takes_owned_rows(mapping: Mapping) -> bool:
+    """Whether a MoE layer accepts a residual of only this rank's rows."""
+    return (
+        mapping.attn.dp_size == 1
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -212,6 +212,7 @@
+    moe_takes_owned_rows,
@@ -4091,11 +4092,7 @@ def forward(
-            self.mapping.attn.dp_size > 1
-            or self.mapping.attn.tp_size != 8
-            or self.mapping.moe.tp_size != 8
-            or self.mapping.moe.ep_size != 1
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -34,6 +34,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-7; `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-11
  - tests: `test/runtime/test_kimi_k3_sharded_residual.py` modified +93/-1; `test/runtime/test_kimi_k3_comm_arming.py` modified +15/-8; `test/runtime/test_kimi_k3_attn_res.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_attn_res.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4258 - perf(kimi-k3): one AttnRes junction for the block-write layers too

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4258
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；关联提交 `4cd94c3f470f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+308/-15，可读 patch 483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-2 (17 lines); hunks: -466,6 +466,7 @@ def junction_mix(; -479,6 +480,7 @@ def junction_mix(; symbols: junction_mix, reduce_and_mix, up_proj_inject_ar，涉及 `junction_mix, reduce_and_mix, up_proj_inject_ar`；`test/runtime/test_kimi_k3_attn_res.py` modified +62/-0 (62 lines); hunks: -1370,6 +1370,68 @@ def test_cuda_kernel_matches_torch_fallback(self):; symbols: test_cuda_kernel_matches_torch_fallback, test_cuda_kernel_writes_the_snapshot_after_its_delta, test_cuda_kernel_single_token_dispatches_match_torch，涉及 `test_cuda_kernel_matches_torch_fallback, test_cuda_kernel_writes_the_snapshot_after_its_delta, test_cuda_kernel_single_token_dispatches_match_torch`；`test/runtime/test_kimi_k3_comm_arming.py` modified +50/-8 (58 lines); hunks: -880,7 +880,7 @@ def test_a_forward_reload_keeps_the_prepared_communication_s...; -894,19 +894,26 @@ def __init__(self):; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, __init__, __call__，涉及 `test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-2 (17 lines); hunks: -466,6 +466,7 @@ def junction_mix(; -479,6 +480,7 @@ def junction_mix(; symbols: junction_mix, reduce_and_mix, up_proj_inject_ar
  - `test/runtime/test_kimi_k3_attn_res.py` modified +62/-0 (62 lines); hunks: -1370,6 +1370,68 @@ def test_cuda_kernel_matches_torch_fallback(self):; symbols: test_cuda_kernel_matches_torch_fallback, test_cuda_kernel_writes_the_snapshot_after_its_delta, test_cuda_kernel_single_token_dispatches_match_torch
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +50/-8 (58 lines); hunks: -880,7 +880,7 @@ def test_a_forward_reload_keeps_the_prepared_communication_s...; -894,19 +894,26 @@ def __init__(self):; symbols: test_a_forward_reload_keeps_the_prepared_communication_state, _recording_junction, __init__, __call__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -466,6 +466,7 @@ def junction_mix(
+        block_write_idx: int,
@@ -479,6 +480,7 @@ def junction_mix(
+            block_write_idx: Snapshot that keeps the residual, or -1.
@@ -491,7 +493,16 @@ def junction_mix(
-        residual = torch.empty_like(partial) if prefix is None else prefix
+        if block_write_idx >= 0:
diff -- test/runtime/test_kimi_k3_attn_res.py
@@ -1370,6 +1370,68 @@ def test_cuda_kernel_matches_torch_fallback(self):
+    def test_cuda_kernel_writes_the_snapshot_after_its_delta(self):
+        # Where no junction serves, a block-write layer's own mix stores its snapshot.
+        try:
+            from tokenspeed_kernel.ops.residual.cuda import _HAS_CUDA_KERNEL
+        except ImportError:
+            _HAS_CUDA_KERNEL = False
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -880,7 +880,7 @@ def test_a_forward_reload_keeps_the_prepared_communication_state(monkeypatch, re
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +15/-2
  - tests: `test/runtime/test_kimi_k3_attn_res.py` modified +62/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +50/-8
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4314 - fix(attention): use direct FP8 query projection in K3.1 decode

- 状态/时间: merged / 2026-12-07T09:04:55Z
- 已逐行审阅完整 diff，共 165 行，+120/−4；涉及 `docs/design/attention-prologue.md`、`runtime/models/glm5.py` 和 `test/runtime/test_kimi_k31.py`。[TokenSpeed PR #4314](https://github.com/lightseekorg/tokenspeed/pull/4314)

`KimiK31SparseMLAAttention` 继承 `glm5.py` 的 DSA mixin。在全是本地 decode 行时，MXFP4 index-K 打包路径可合并 NoPE query 尾部和 latent KV 写入。旧路径中 FP8 query 前缀可能经历一次 BF16 中间舍入。现在使用 FP8 latent cache 且未显式指定 absorption plan 时，`_index_launch_prologue` 用转置后的 absorption 权重选择兼容的投影内核。选中后 GEMM 直接产生 FP8 前缀，融合的 index 写入只补 query 尾部。形状或内核不匹配时沿用原有 absorption 路径。[Kimi 调用方](https://github.com/lightseekorg/tokenspeed/blob/e6bbb65f57557b0b456a68c3ff83b449392a1997/python/tokenspeed/runtime/models/kimi_k31.py#L361) · [Decode 分支](https://github.com/lightseekorg/tokenspeed/blob/e6bbb65f57557b0b456a68c3ff83b449392a1997/python/tokenspeed/runtime/models/glm5.py#L2029-L2057)

```python
nope_source, rope_out = None, query[..., rank:]
```

Blackwell 测试构造点积 `1.0625 + 2**-10`，直接转 FP8 得到 1.125，先转 BF16 再转 FP8 得到 1.0。在 5 或 20 个 token、12 或 96 个 head 的组合上重放 CUDA Graph，逐项检查 512 维前缀、64 维未旋转尾部、latent KV 的字节、index-key 缓存和打包的 index query。覆盖范围是 K3.1 fixture 中的这条内核调用路径。[回归测试](https://github.com/lightseekorg/tokenspeed/blob/e6bbb65f57557b0b456a68c3ff83b449392a1997/test/runtime/test_kimi_k31.py#L2552-L2647)

### PR #3826 - fix(runtime): manage breakable graph storage across memory release

- 状态/时间: merged / 2026-12-07T10:12:17Z
- 已逐行审阅 40 个变更文件的完整 diff，共 2,609 行，+1,313/−168。[TokenSpeed PR #3826](https://github.com/lightseekorg/tokenspeed/pull/3826)

副本释放显存后，分段捕获的 prefill 图和 drafter 图可能仍持有普通 CUDA allocator 的内存段。`BreakableCapture` 现在要求调用方显式传入 executor 的分配器适配层。每个 segment 在可丢弃的 `cuda_graph` 区域中捕获；段间交接、静态输入、输出和循环状态的容量元数据放在有 CPU 备份的命名区域，以便恢复原地址和内容。host 在释放指定区域后清理 eager allocator 空闲缓存。主要变更在 `breakable_cuda_graph.py`、`prefill_graph.py`、`torch_memory_saver_adapter.py`、`prefill_capacity.py`、drafter 的捕获调用方和 `rust_host.py`。[固定版本的分段捕获](https://github.com/lightseekorg/tokenspeed/blob/e6bbb65f57557b0b456a68c3ff83b449392a1997/python/tokenspeed/runtime/execution/breakable_cuda_graph.py#L315-L339)

```python
self._graph_context = self.memory_saver_adapter.capture_segment(
    graph, pool=self.pool, stream=self._stream, tag="cuda_graph"
)
```

K3.1 的 padded-prefill 和分布式 DCP indexer 测试均传入 `TorchMemorySaverAdapter.create(False, device="cuda")`，走普通捕获路径。验证显存释放与恢复要看单独的六组 `test_breakable_graph_storage_growth_survives_memory_release` 用例：启用 adapter，并使用小型 fixture 检查三轮释放恢复后的普通分配器字节数、持久张量地址和重放输出。作者报告这些生命周期用例在 H200、Torch 2.9 上验证；未给出完整 K3.1 checkpoint 运行结果。[K3.1 fixture](https://github.com/lightseekorg/tokenspeed/blob/e6bbb65f57557b0b456a68c3ff83b449392a1997/test/runtime/test_kimi_k31.py#L4022-L4032)

### PR #4390 - ci(k3.1): raise the MI350 agentic perf reference

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4390
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`；关联提交 `f8cb3699eb2f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+2/-2，可读 patch 15 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +1/-1 (2 lines); hunks: -94,4 +94,4 @@ perf_threshold: 0.95。
- 代码 diff 细节:
  - `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +1/-1 (2 lines); hunks: -94,4 +94,4 @@ perf_threshold: 0.95
- 关键代码摘录:

```diff
diff -- test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml
@@ -94,4 +94,4 @@ perf_threshold: 0.95
-  32: [32.0, 11750]
+  32: [38.0, 13900]
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/ci/perf/kimi-k3.1-pro-dspark-mxfp4-tp8-kvp8-evalscope-agentic-mi35x.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4343 - perf(k3.1): pad eager prefill to whole Iris row tiles and raise the row caps to 16384 on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4343
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py` 等 7 个文件；关联提交 `8b74d4083f67`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+820/-35，可读 patch 1199 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-6 (37 lines); hunks: -2304,7 +2304,7 @@ def _attnres_scratch(; -4686,8 +4686,15 @@ def pre_attention_mix(; symbols: _attnres_scratch, pre_attention_mix, _sharded_residual_stream, prefill_row_tile，涉及 `_attnres_scratch, pre_attention_mix, _sharded_residual_stream`；`python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1 (2 lines); hunks: -83,7 +83,7；`test/runtime/test_kimi_k3_sharded_residual.py` modified +36/-4 (40 lines); hunks: -512,25 +512,57 @@ def stream(rows, junction_rows=8192, **changes):; symbols: stream, test_prefill_pads_to_whole_kda_projection_tiles_only_on_the_iris_tail, row_tile, test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps，涉及 `stream, test_prefill_pads_to_whole_kda_projection_tiles_only_on_the_iris_tail, row_tile`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +28/-8 (36 lines); hunks: -503,7 +503,7 @@ def iris_k3attn_pull_scatter(; -524,6 +524,10 @@ def iris_k3attn_pull_scatter_published(; symbols: iris_k3attn_pull_scatter, iris_k3attn_pull_scatter_published，涉及 `iris_k3attn_pull_scatter, iris_k3attn_pull_scatter_published`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-6 (37 lines); hunks: -2304,7 +2304,7 @@ def _attnres_scratch(; -4686,8 +4686,15 @@ def pre_attention_mix(; symbols: _attnres_scratch, pre_attention_mix, _sharded_residual_stream, prefill_row_tile
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1 (2 lines); hunks: -83,7 +83,7
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +36/-4 (40 lines); hunks: -512,25 +512,57 @@ def stream(rows, junction_rows=8192, **changes):; symbols: stream, test_prefill_pads_to_whole_kda_projection_tiles_only_on_the_iris_tail, row_tile, test_only_a_tp8_moe_takes_the_rows_the_attention_junction_keeps
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +28/-8 (36 lines); hunks: -503,7 +503,7 @@ def iris_k3attn_pull_scatter(; -524,6 +524,10 @@ def iris_k3attn_pull_scatter_published(; symbols: iris_k3attn_pull_scatter, iris_k3attn_pull_scatter_published
  - `test/runtime/test_kimi_k3_dspark_capture.py` modified +29/-0 (29 lines); hunks: -244,3 +244,32 @@ def no_decode_window():; symbols: no_decode_window, test_a_padded_prefill_writes_the_context_of_its_real_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2304,7 +2304,7 @@ def _attnres_scratch(
-_IRIS_MAX_TOKENS = 8192
+_IRIS_MAX_TOKENS = 16384
@@ -4686,8 +4686,15 @@ def pre_attention_mix(
-        elif isinstance(self.self_attn, KimiLinearKDA) and rows % 2048 == 0:
-            next_weight = self.self_attn.precomputable_projection_weight()
+        elif isinstance(self.self_attn, KimiLinearKDA):
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -83,7 +83,7 @@
-_IRIS_MAX_TOKENS = 8192
+_IRIS_MAX_TOKENS = 16384
diff -- test/runtime/test_kimi_k3_sharded_residual.py
@@ -512,25 +512,57 @@ def stream(rows, junction_rows=8192, **changes):
-        stream(8200),
-        # The Iris mix takes 1024 rows and needs equal shares.
+        # The Iris mix takes 1024 to 16384 rows and needs equal shares.
-        rejected.append(stream(2052))
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +31/-6; `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +28/-8
  - tests: `test/runtime/test_kimi_k3_sharded_residual.py` modified +36/-4; `test/runtime/test_kimi_k3_dspark_capture.py` modified +29/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +14/-6; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k3_dspark_capture.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4347 - perf(kimi-k3): no experts for padded rows, chain at every row count, shared down rows on spare SMs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4347
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/kimi-k3-1-pro.md`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_decode_chain.py` 等 9 个文件；关联提交 `ad077f004e3d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+677/-176，可读 patch 1973 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +25/-5 (30 lines); hunks: -1195,6 +1195,18 @@ def _decode_graph_rows() -> set[int]:; -4072,6 +4084,7 @@ def forward(; symbols: _decode_graph_rows, _decode_live_rows, _moe_tail_shape, forward，涉及 `_decode_graph_rows, _decode_live_rows, _moe_tail_shape`；`python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +2/-0 (2 lines); hunks: -191,7 +191,9 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_kimi_k3_decode_chain.py` modified +58/-22 (80 lines); hunks: -77,7 +77,7 @@ def _moe(batches=(1, 8)):; -88,14 +88,37 @@ def _forward(moe, mode, rows, *, sharded=False, ctx=True):; symbols: _moe, _forward, _decode_ctx，涉及 `_moe, _forward, _decode_ctx`；`test/runtime/test_kimi_k3_attn_res.py` modified +11/-2 (13 lines); hunks: -702,7 +702,12 @@ def test_mixer_passes_an_explicit_residual_shard_to_moe(sel...; -731,6 +736,7 @@ def test_mixer_passes_an_explicit_residual_shard_to_moe(self...; symbols: test_mixer_passes_an_explicit_residual_shard_to_moe, scope, branch，涉及 `test_mixer_passes_an_explicit_residual_shard_to_moe, scope, branch`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +25/-5 (30 lines); hunks: -1195,6 +1195,18 @@ def _decode_graph_rows() -> set[int]:; -4072,6 +4084,7 @@ def forward(; symbols: _decode_graph_rows, _decode_live_rows, _moe_tail_shape, forward
  - `python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +2/-0 (2 lines); hunks: -191,7 +191,9 @@ def forward(; symbols: forward
  - `test/runtime/test_kimi_k3_decode_chain.py` modified +58/-22 (80 lines); hunks: -77,7 +77,7 @@ def _moe(batches=(1, 8)):; -88,14 +88,37 @@ def _forward(moe, mode, rows, *, sharded=False, ctx=True):; symbols: _moe, _forward, _decode_ctx
  - `test/runtime/test_kimi_k3_attn_res.py` modified +11/-2 (13 lines); hunks: -702,7 +702,12 @@ def test_mixer_passes_an_explicit_residual_shard_to_moe(sel...; -731,6 +736,7 @@ def test_mixer_passes_an_explicit_residual_shard_to_moe(self...; symbols: test_mixer_passes_an_explicit_residual_shard_to_moe, scope, branch
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +9/-4 (13 lines); hunks: -35,12 +35,17; -177,7 +182,7 @@ def test_premixed_layer_skips_its_input_mix_and_passes_the_n...; symbols: _extend_ctx, _peer_rows, test_premixed_layer_skips_its_input_mix_and_passes_the_next_one, test_declined_sharded_mix_gathers_before_the_ordinary_reduce
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1195,6 +1195,18 @@ def _decode_graph_rows() -> set[int]:
+def _decode_live_rows(ctx: ForwardContext) -> torch.Tensor | None:
+    """A decode forward's live token rows as a [1] INT32 device count, else None.
+    It is the KDA layers' last query offset, which every decode metadata refresh
+    rewrites in place (a padded graph replay counts only its live requests), so a
+    captured graph reads each replay's count.
+    """
diff -- python/tokenspeed/runtime/models/kimi_k3_deepep.py
@@ -191,7 +191,9 @@ def forward(
+        live_rows: torch.Tensor | None = None,
+        del live_rows  # The decode window mask below gives the filler rows no expert.
diff -- test/runtime/test_kimi_k3_decode_chain.py
@@ -77,7 +77,7 @@ def _moe(batches=(1, 8)):
-def _forward(moe, mode, rows, *, sharded=False, ctx=True):
+def _forward(moe, mode, rows, *, sharded=False, ctx=True, live_rows=None):
@@ -88,14 +88,37 @@ def _forward(moe, mode, rows, *, sharded=False, ctx=True):
+        live_rows=live_rows,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +25/-5; `python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +2/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_triton/kimi3_sigmoid_topk.py` modified +12/-0
  - tests: `test/runtime/test_kimi_k3_decode_chain.py` modified +58/-22; `test/runtime/test_kimi_k3_attn_res.py` modified +11/-2; `test/runtime/test_kimi_k3_sharded_residual.py` modified +9/-4; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +1/-1
  - docs: `docs/recipes/kimi-k3-1-pro.md` modified +5/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_decode_chain.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4400 - docs(kimi-k3.1): capture a decode graph per request count up to 16 on Vera Rubin

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4400
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/kimi-k3-1-pro.md`；关联提交 `b229116e4370`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+6/-5，可读 patch 25 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/recipes/kimi-k3-1-pro.md` modified +5/-4 (9 lines); hunks: -51,10 +51,11 @@ distributed-launch flags `--nnodes`, `--node-rank`, and `--d...。
- 代码 diff 细节:
  - `docs/recipes/kimi-k3-1-pro.md` modified +5/-4 (9 lines); hunks: -51,10 +51,11 @@ distributed-launch flags `--nnodes`, `--node-rank`, and `--d...
- 关键代码摘录:

```diff
diff -- docs/recipes/kimi-k3-1-pro.md
@@ -51,10 +51,11 @@ distributed-launch flags `--nnodes`, `--node-rank`, and `--dist-init-addr`.
-`--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 16 24 32 40 48 56 64` captures a
-decode graph for each of 1 to 8 requests, so the Kimi-K3 decode chain runs 3
-and 5 to 7 concurrent requests at their own 24 to 56 verify rows instead of
-padding them to a larger graph.
+`--cudagraph-capture-sizes 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 24 32 40 48 56 64`
+captures a decode graph for each of 1 to 16 requests, so the Kimi-K3 decode
```

- 提取文件（未人工审阅）:
  - docs: `docs/recipes/kimi-k3-1-pro.md` modified +5/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs/recipes/kimi-k3-1-pro.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #4427 - docs(kimi-k3.1): offer 16k prefill chunks on Vera Rubin

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4427
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/kimi-k3-1-pro.md`；关联提交 `e85aabba6525`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+24/-0，可读 patch 38 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/recipes/kimi-k3-1-pro.md` modified +17/-0 (17 lines); hunks: -84,6 +84,23 @@ token of 8k- and 16k-token prompts by about 3.5%. However, th...。
- 代码 diff 细节:
  - `docs/recipes/kimi-k3-1-pro.md` modified +17/-0 (17 lines); hunks: -84,6 +84,23 @@ token of 8k- and 16k-token prompts by about 3.5%. However, th...
- 关键代码摘录:

```diff
diff -- docs/recipes/kimi-k3-1-pro.md
@@ -84,6 +84,23 @@ token of 8k- and 16k-token prompts by about 3.5%. However, this layout turns
+### Optional: Prefill up to 16k tokens per forward
+On 2 nodes of 4 Vera Rubin (SM107) GPUs, the **16k prefill chunks** option in
+the builder adds `--chunked-prefill-size 16384 --max-prefill-tokens 16384`. It
+prefills up to 16,384 tokens per forward instead of the default 8,192, so a
+16k-token prompt runs as one forward instead of two. This cut the time to
+first token of 16k- and 32k-token prompts by about 8%, and the decode stall
```

- 提取文件（未人工审阅）:
  - docs: `docs/recipes/kimi-k3-1-pro.md` modified +17/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/recipes/kimi-k3-1-pro.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #4415 - perf(dsa): optimize Kimi-K3.1 MXFP4 DSA decode front, query packing, and prefill gather

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4415
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `2d9915da10d1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1405/-278，可读 patch 2694 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-15 (45 lines); hunks: -323,14 +323,16 @@ def _fused_decode_topk_solution(; -343,7 +345,7 @@ def _decode_front_kernel(; symbols: _fused_decode_topk_solution, _decode_front_kernel, __init__, _takes_decode_front，涉及 `_fused_decode_topk_solution, _decode_front_kernel, __init__`；`test/runtime/test_kimi_k31.py` modified +238/-23 (261 lines); hunks: -2384,6 +2384,7 @@ def _k31_attention_stack(; -2419,7 +2420,9 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, test_only_a_decode_chain_round_takes_the_decode_front, test_dsa_core_refuses_a_written_index_query_it_cannot_take，涉及 `_k31_attention_stack, test_only_a_decode_chain_round_takes_the_decode_front, test_dsa_core_refuses_a_written_index_query_it_cannot_take`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-15 (45 lines); hunks: -323,14 +323,16 @@ def _fused_decode_topk_solution(; -343,7 +345,7 @@ def _decode_front_kernel(; symbols: _fused_decode_topk_solution, _decode_front_kernel, __init__, _takes_decode_front
  - `test/runtime/test_kimi_k31.py` modified +238/-23 (261 lines); hunks: -2384,6 +2384,7 @@ def _k31_attention_stack(; -2419,7 +2420,9 @@ def _k31_attention_stack(; symbols: _k31_attention_stack, test_only_a_decode_chain_round_takes_the_decode_front, test_dsa_core_refuses_a_written_index_query_it_cannot_take
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -323,14 +323,16 @@ def _fused_decode_topk_solution(
-    indexer: KimiK31Indexer, q_lora_rank: int, kv_lora_rank: int, q_b_rows: int
+    indexer: KimiK31Indexer,
+    q_lora_rank: int,
+    kv_lora_rank: int,
+    q_b_rows: int,
+    index_k_format: str,
diff -- test/runtime/test_kimi_k31.py
@@ -2384,6 +2384,7 @@ def _k31_attention_stack(
+    dsa_index_k_format: str = "fp8_scaled",
@@ -2419,7 +2420,9 @@ def _k31_attention_stack(
-    recipe = kimi_recipe(dsa_index_k_format="fp8_scaled", kv_cache_dtype=kv_cache_dtype)
+    recipe = kimi_recipe(
+        dsa_index_k_format=dsa_index_k_format, kv_cache_dtype=kv_cache_dtype
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k31.py` modified +30/-15
  - tests: `test/runtime/test_kimi_k31.py` modified +238/-23
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k31.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4439 - perf(kimi-k3): column-split MoE router on wide prefill chunks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4439
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；关联提交 `d16345c370e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+381/-13，可读 patch 539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-0 (39 lines); hunks: -2263,6 +2263,27 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; -2276,6 +2297,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, project_columns, gather_columns, _attnres_mlp_slot，涉及 `forward, project_columns, gather_columns`；`tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: _inputs, _blocks, test_router_blocks_match_the_whole_router, test_router_block_bits_do_not_depend_on_the_weight_view，涉及 `_inputs, _blocks, test_router_blocks_match_the_whole_router`；`test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +74/-2 (76 lines); hunks: -39,6 +39,7; -160,7 +161,9 @@ def router(hs):; symbols: router, test_one_rank_moe_adds_the_residual_after_the_join, test_column_router_projects_on_main_and_gathers_on_the_branch, project_columns，涉及 `router, test_one_rank_moe_adds_the_residual_after_the_join, test_column_router_projects_on_main_and_gathers_on_the_branch`；`tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +31/-0 (31 lines); hunks: -97,6 +97,37 @@ def solution_for(m: int) -> str:; symbols: solution_for, test_kimi3_router_projection_sends_expert_blocks_to_cublas, takes_cublas, test_kimi3_router_projection_cublas_requires_out_dtype_support，涉及 `solution_for, test_kimi3_router_projection_sends_expert_blocks_to_cublas, takes_cublas`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-0 (39 lines); hunks: -2263,6 +2263,27 @@ def forward(self, hidden_states: torch.Tensor) -> torch.T...; -2276,6 +2297,8 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward, project_columns, gather_columns, _attnres_mlp_slot
  - `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py` added +91/-0 (91 lines); hunks: -0,0 +1,91; symbols: _inputs, _blocks, test_router_blocks_match_the_whole_router, test_router_block_bits_do_not_depend_on_the_weight_view
  - `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +74/-2 (76 lines); hunks: -39,6 +39,7; -160,7 +161,9 @@ def router(hs):; symbols: router, test_one_rank_moe_adds_the_residual_after_the_join, test_column_router_projects_on_main_and_gathers_on_the_branch, project_columns
  - `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +31/-0 (31 lines); hunks: -97,6 +97,37 @@ def solution_for(m: int) -> str:; symbols: solution_for, test_kimi3_router_projection_sends_expert_blocks_to_cublas, takes_cublas, test_kimi3_router_projection_cublas_requires_out_dtype_support
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2263,6 +2263,27 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
+    def project_columns(
+        self, hidden_states: torch.Tensor, rank: int, ranks: int
+    ) -> torch.Tensor:
+        """This rank's block of the logits, one of ``ranks`` equal expert blocks."""
+        width = self.weight.shape[0] // ranks
+        return kimi3_router_projection(
diff -- tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py
@@ -0,0 +1,91 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -39,6 +39,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +39/-0
  - tests: `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py` added +91/-0; `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +74/-2; `tokenspeed-kernel/test/test_kimi_prefill_ops.py` modified +31/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/gemm/test_kimi3_router_blocks.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/test/test_kimi_prefill_ops.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4495 - perf(kimi-k3): overlap the prefill row junction with its projection GEMM in row windows

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4495
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_attn_res.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_row_windows.py` 等 6 个文件；关联提交 `1247eaa82d8b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 17 个文件，+1711/-57，可读 patch 2396 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +203/-6 (209 lines); hunks: -29,6 +29,7; -57,6 +58,7; symbols: moe_takes_owned_rows, _share_windows, RowWindows, project，涉及 `moe_takes_owned_rows, _share_windows, RowWindows`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-18 (55 lines); hunks: -212,6 +212,8; -801,8 +803,8 @@ def forward(; symbols: forward, _gate_project_output, _output_norm, _o_proj_applies_output_norm，涉及 `forward, _gate_project_output, _output_norm`；`test/runtime/test_kimi_k3_row_windows.py` added +637/-0 (637 lines); hunks: -0,0 +1,637; symbols: test_window_rule_at_its_edges, _SignalSlots, window_open, window_ready，涉及 `test_window_rule_at_its_edges, _SignalSlots, window_open`；`test/runtime/test_kimi_k3_comm_arming.py` modified +48/-7 (55 lines); hunks: -672,6 +672,7 @@ def test_attention_mix_window(monkeypatch, rows, is_cdna4, e...; -1003,8 +1004,8 @@ def __init__(self):; symbols: test_attention_mix_window, __init__, __call__, test_the_row_junction_keeps_this_rank_rows，涉及 `test_attention_mix_window, __init__, __call__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +203/-6 (209 lines); hunks: -29,6 +29,7; -57,6 +58,7; symbols: moe_takes_owned_rows, _share_windows, RowWindows, project
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-18 (55 lines); hunks: -212,6 +212,8; -801,8 +803,8 @@ def forward(; symbols: forward, _gate_project_output, _output_norm, _o_proj_applies_output_norm
  - `test/runtime/test_kimi_k3_row_windows.py` added +637/-0 (637 lines); hunks: -0,0 +1,637; symbols: test_window_rule_at_its_edges, _SignalSlots, window_open, window_ready
  - `test/runtime/test_kimi_k3_comm_arming.py` modified +48/-7 (55 lines); hunks: -672,6 +672,7 @@ def test_attention_mix_window(monkeypatch, rows, is_cdna4, e...; -1003,8 +1004,8 @@ def __init__(self):; symbols: test_attention_mix_window, __init__, __call__, test_the_row_junction_keeps_this_rank_rows
  - `test/runtime/test_kimi_k3_sharded_residual.py` modified +5/-1 (6 lines); hunks: -163,6 +163,7 @@ def test_premixed_layer_skips_its_input_mix_and_passes_the_n...; -214,6 +215,7 @@ def test_declined_sharded_mix_gathers_before_the_ordinary_re...; symbols: test_premixed_layer_skips_its_input_mix_and_passes_the_next_one, test_declined_sharded_mix_gathers_before_the_ordinary_reduce, RecordingRowJunction, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -29,6 +29,7 @@
+from dataclasses import dataclass
@@ -57,6 +58,7 @@
+    RowWindowRound,
@@ -67,8 +69,10 @@
+from tokenspeed.runtime.distributed.utils import in_kernel_wait_timeout_ns
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -212,6 +212,8 @@
+    ProjectedWindows,
+    RowWindows,
@@ -801,8 +803,8 @@ def forward(
-        projection_out: torch.Tensor | None,
-    ) -> torch.Tensor:
+        projection_out: torch.Tensor | RowWindows | None,
diff -- test/runtime/test_kimi_k3_row_windows.py
@@ -0,0 +1,637 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +203/-6; `python/tokenspeed/runtime/models/kimi_k3.py` modified +37/-18
  - tests: `test/runtime/test_kimi_k3_row_windows.py` added +637/-0; `test/runtime/test_kimi_k3_comm_arming.py` modified +48/-7; `test/runtime/test_kimi_k3_sharded_residual.py` modified +5/-1; `test/runtime/test_kimi_k3_attn_res.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_kimi_k3_row_windows.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_sharded_residual.py`, `test/runtime/test_kimi_k3_attn_res.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4584 - test(agentx): consolidate Kimi K3 benchmarks and add K3.1 configs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4584
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/agentx_client.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/bench_agentx.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/agg_dcp8.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh` 等 22 个文件；关联提交 `942eb3335fa7`
- 自动提取（不是人工审计）: GitHub files API，26 个文件，+1873/-608，可读补丁 2748 行。

- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh` added +121/-0 (121 lines); hunks: -0,0 +1,121
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh` added +116/-0 (116 lines); hunks: -0,0 +1,116
- `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/agg_dcp8.sh` added +82/-0 (82 lines); hunks: -0,0 +1,82
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/agg_dcp8.sh` added +76/-0 (76 lines); hunks: -0,0 +1,76
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2_services.sh` added +69/-0 (69 lines); hunks: -0,0 +1,69
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/gateway.sh` added +65/-0 (65 lines); hunks: -0,0 +1,65
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- `test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/prefill_dwdp16.sh` modified +3/-2 (5 lines); hunks: -62,6 +62,7 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \; -79,6 +80,6 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \

```diff
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh
@@ -0,0 +1,121 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh
@@ -0,0 +1,116 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/kimi_k3/tokenspeed_agentx/configs/agg_dcp8.sh
@@ -0,0 +1,82 @@
```

### PR #4558 - perf(k3.1): cut prefill indexer launches and hide the shared expert's gather on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4558
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py`；关联提交 `b4811ec3cbef`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+599/-63，可读补丁 1019 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +61/-32 (93 lines); hunks: -3408,7 +3408,9 @@ def _forward_amd(; -3450,6 +3452,8 @@ def _forward_amd(; symbols: _forward_amd, route
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py` modified +143/-3 (146 lines); hunks: -22,6 +22,7; -1318,6 +1319,7 @@ def heap_bytes(max_rows: int, world_size: int, dtype: torc...; symbols: heap_bytes, __init__, moe_row_sharded_inputs
- `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +64/-7 (71 lines); hunks: -676,6 +676,7 @@ def reduce_partials(*args, **kwargs):; -688,13 +689,15 @@ def reduce_partials(*args, **kwargs):; symbols: reduce_partials, test_row_sharded_moe_inputs_feed_experts_and_tail, project_moe_shared, routed_stages
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +32/-0 (32 lines); hunks: -1334,6 +1334,38 @@ def moe_row_sharded_inputs(; symbols: moe_row_sharded_inputs, moe_row_sharded_inputs_and_shared, join_gather

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3408,7 +3408,9 @@ def _forward_amd(
-        projection reads ``hidden_states`` before ``attention_gather`` joins.
+        projection reads ``hidden_states`` before ``attention_gather`` joins;
+        where the shared expert waits until the routed experts' stages split,
+        it alone joins that gather, between their gate/up and down GEMMs.
@@ -3450,6 +3452,8 @@ def _forward_amd(
+        shared_reduced = None
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/allreduce_sharded.py
@@ -22,6 +22,7 @@
+from contextlib import AbstractContextManager
@@ -1318,6 +1319,7 @@ def heap_bytes(max_rows: int, world_size: int, dtype: torch.dtype) -> int:
+            + allocation_bytes((MOE_INPUT_GATHER_PROGRAMS, world_size), torch.int32)
@@ -1357,6 +1359,11 @@ def __init__(self, pull: ProducerPull, *, max_rows: int) -> None:
+        # The MoE input gather's own flags let it run while the attention
+        # activation still gathers on the side stream.
diff -- test/runtime/test_kimi_k3_moe_fork_warmup.py
@@ -676,6 +676,7 @@ def reduce_partials(*args, **kwargs):
```

### PR #4655 - feat(moe): support uneven DWDP weight shards and static expert placement for Kimi K3.1

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4655
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `test/runtime/test_kimi_k31.py`；关联提交 `e44f457284d1`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+135/-23，可读补丁 341 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +10/-12 (22 lines); hunks: -5454,7 +5454,9 @@ def __init__(; -5466,7 +5468,9 @@ def __init__(; symbols: __init__, _try_fp8_fused_assembly
- `python/tokenspeed/runtime/models/kimi_k31.py` modified +3/-1 (4 lines); hunks: -45,7 +45,7; -1171,6 +1171,8 @@ def _sparse_attention(; symbols: _sparse_attention, KimiK31ForConditionalGeneration, __init__
- `test/runtime/test_kimi_k31.py` modified +29/-0 (29 lines); hunks: -64,6 +64,7; -135,6 +136,34 @@ def _load_k31_model_config(tmp_path: Path) -> ModelConfig:; symbols: _load_k31_model_config, test_k31_static_placement_preserves_logical_routes, test_config_parses_dsa_geometry_and_layer_map

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -5454,7 +5454,9 @@ def __init__(
-            partition = ExpertPartition(config.num_experts, group.rank(), group.size())
+            # Equal physical shards keep peer descriptors identical on all ranks.
+            slots = ceil_div(config.num_experts, group.size()) * group.size()
+            partition = ExpertPartition(slots, group.rank(), group.size())
@@ -5466,7 +5468,9 @@ def __init__(
-            self.peer_weights = MoEPeerWeights(partition=partition, store=store)
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -45,7 +45,7 @@
-from typing import TYPE_CHECKING
+from typing import TYPE_CHECKING, ClassVar
@@ -1171,6 +1171,8 @@ def _sparse_attention(
+    supports_expert_placement: ClassVar[bool] = True
diff -- test/runtime/test_kimi_k31.py
@@ -64,6 +64,7 @@
+from tokenspeed.runtime.moe.expert_location import build_expert_placement
@@ -135,6 +136,34 @@ def _load_k31_model_config(tmp_path: Path) -> ModelConfig:
```

### PR #4670 - perf(kimi): optimize attention-DP MoE communication and fix residual buffer reuse

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4670
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `aaeabd4ab9b3`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+176/-61，可读补丁 416 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +35/-23 (58 lines); hunks: -118,6 +118,7; -2751,11 +2752,8 @@ def __init__(; symbols: __init__, _forward_attn_dp
- `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +56/-30 (86 lines); hunks: -32,11 +32,13; -553,8 +555,10 @@ def test_attn_tp_route_slices_cover_each_replica_once(; symbols: test_attn_tp_route_slices_cover_each_replica_once, test_attn_tp_ranks_route_each_row_once_and_return_replica_outputs, reference, scope

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -118,6 +118,7 @@
+from tokenspeed_kernel.ops.tuning import is_warming_up
@@ -2751,11 +2752,8 @@ def __init__(
-        # Router (gate+topk) and shared experts run on this stream,
-        # overlapped with the main-stream routed chain
-        # (down_proj -> fused SiTU MoE -> up_proj). Collectives stay on the default
-        # stream (aux-stream collectives can deadlock across ranks), except the
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -32,11 +32,13 @@
+from tokenspeed_kernel.ops.tuning import kernel_warmup
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
@@ -553,8 +555,10 @@ def test_attn_tp_route_slices_cover_each_replica_once(
+@pytest.mark.parametrize("mega_moe", [False, True])
+@pytest.mark.parametrize("mode", ["eager", "tune", "warmup", "capture"])
-    monkeypatch, replica_rows: tuple[int, int]
```

### PR #4681 - perf(moe): tune Kimi MXFP4 MegaMoE for small batches

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4681
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py`；关联提交 `7fc13d4ea015`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+24/-11，可读补丁 101 行。

- `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py` modified +16/-5 (21 lines); hunks: -35,6 +35,7; -47,8 +48,7; symbols: __init__

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py
@@ -35,6 +35,7 @@
+from dataclasses import replace
@@ -47,8 +48,7 @@
-# Up to 128 rows the router is one CTA; smaller capacities gain nothing.
-_MIN_CAPACITY = 128
+_MIN_CAPACITY = 64
@@ -290,9 +290,18 @@ def __init__(
```

### PR #4672 - fix(kimi): tune the split up projection and keep serial graphs fused

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4672
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `f7a146eea85c`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+59/-18，可读补丁 158 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +18/-10 (28 lines); hunks: -239,7 +239,7; -3927,6 +3927,14 @@ def _forward_attn_dp(; symbols: _forward_attn_dp
- `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +33/-5 (38 lines); hunks: -556,7 +556,9 @@ def test_attn_tp_route_slices_cover_each_replica_once(; -581,15 +583,21 @@ def scope(*, enable, overlap):; symbols: test_attn_tp_route_slices_cover_each_replica_once, test_attn_tp_ranks_route_each_row_once_and_return_replica_outputs, scope, gather_rows

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -239,7 +239,7 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork
+from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
@@ -3927,6 +3927,14 @@ def _forward_attn_dp(
+        # Decode graphs split the routed up projection from add3 only where it
+        # can overlap the shared reduce-scatter. Serial captures keep the
+        # fused projection, which saves the add3 launch.
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -556,7 +556,9 @@ def test_attn_tp_route_slices_cover_each_replica_once(
-@pytest.mark.parametrize("mode", ["eager", "tune", "warmup", "capture"])
+@pytest.mark.parametrize(
+    "mode", ["eager", "tune", "extend_tune", "warmup", "capture", "serial_capture"]
+)
@@ -581,15 +583,21 @@ def scope(*, enable, overlap):
+        aux_stream=object(),
```

### PR #4679 - perf(dsa): optimize DCP indexer communication and fuse Kimi K3.1 input projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4679
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k31.py`, `python/tokenspeed/runtime/models/kimi_k3_projection.py`, `test/runtime/distributed/test_kimi_k31_dcp.py`, `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py` 等 9 个文件；关联提交 `716a2132735e`
- 自动提取（不是人工审计）: GitHub files API，44 个文件，+874/-374，可读补丁 2875 行。

- `python/tokenspeed/runtime/models/kimi_k31.py` modified +102/-46 (148 lines); hunks: -60,6 +60,7; -417,6 +418,7 @@ def __init__(; symbols: __init__, forward
- `python/tokenspeed/runtime/models/kimi_k3.py` modified +19/-28 (47 lines); hunks: -440,12 +440,14 @@ def __init__(; -516,6 +518,9 @@ def _make_qkv_a_projection(; symbols: __init__, _make_qkv_a_projection, decode_weights, decode_projection_parts
- `python/tokenspeed/runtime/models/kimi_k3_projection.py` modified +18/-4 (22 lines); hunks: -275,17 +275,22 @@ def __init__(; -295,6 +300,15 @@ def __init__(; symbols: __init__, _initialize_dummy_weight, weight_loader
- `test/runtime/test_kimi_k31.py` modified +28/-35 (63 lines); hunks: -948,7 +948,7 @@ def test_a_k31_decode_step_reads_its_query_and_index_project...; -1209,16 +1209,11 @@ def test_the_fused_key_and_head_weight_projection_matche...; symbols: test_a_k31_decode_step_reads_its_query_and_index_projections, test_the_fused_key_and_head_weight_projection_matches_the_two_gemms, test_the_decode_chain_projection_carries_the_index_keys_and_head_weights, test_the_input_projection_carries_the_index_keys_and_head_weights
- `test/runtime/distributed/test_kimi_k31_dsa_bf16_projection_output_lifetime.py` modified +12/-10 (22 lines); hunks: -85,7 +85,7 @@ def _worker(rank, rendezvous, kind):; -161,11 +161,19 @@ def _worker(rank, rendezvous, kind):; symbols: _worker, project
- `test/runtime/test_kimi_k3_decode_chain.py` modified +3/-3 (6 lines); hunks: -912,7 +912,7 @@ def weight(rows):; -929,12 +929,12 @@ def test_a_dsa_layer_binds_its_projection_packed_with_the_...; symbols: weight, test_a_dsa_layer_binds_its_projection_packed_with_the_index_keys
- `test/runtime/distributed/test_kimi_k31_dcp.py` modified +2/-2 (4 lines); hunks: -248,8 +248,8 @@ def _selection_case(; symbols: _selection_case
- `test/runtime/test_kimi_k3_moe_tail.py` modified +2/-2 (4 lines); hunks: -133,7 +133,7 @@ def _layer(*, attention=torch.bfloat16, gated=True, dense=to...; -142,7 +142,7 @@ def decode_projection_parts():; symbols: _layer, linear, decode_projection_parts, input_projection_parts

```diff
diff -- python/tokenspeed/runtime/models/kimi_k31.py
@@ -60,6 +60,7 @@
+    plan_dense_gemm,
@@ -417,6 +418,7 @@ def __init__(
+            indexer_output_size=config.index_head_dim + config.index_n_heads,
@@ -454,7 +456,7 @@ def __init__(
-        # A decode chain round's norms, q_b / wq_b projection and index-K write in one launch.
+        # Decode norms, q_b / wq_b projection and index-K write in one launch.
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -440,12 +440,14 @@ def __init__(
+        indexer_output_size: int = 0,
+        self._indexer_output_size = indexer_output_size
@@ -516,6 +518,9 @@ def _make_qkv_a_projection(
+                    indexer_output_size=(
+                        0 if self._fused_qkv_a_fp8_layout else self._indexer_output_size
+                    ),
diff -- python/tokenspeed/runtime/models/kimi_k3_projection.py
@@ -275,17 +275,22 @@ def __init__(
```

### PR #4756 - feat(kimi): support static expert placement with attention TP groups

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4756
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_expert_placement.py`；关联提交 `e0c34c816b55`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+37/-29，可读补丁 156 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-6 (10 lines); hunks: -2587,9 +2587,8 @@ def _check_k3_expert_placement(; -2608,13 +2607,12 @@ def _check_k3_expert_placement(; symbols: _check_k3_expert_placement
- `test/runtime/test_kimi_k3_expert_placement.py` modified +28/-22 (50 lines); hunks: -18,7 +18,7; -53,29 +53,30; symbols: _placement, test_k3_moe_builds_physical_slots_and_a_static_router_map, Experts, __init__

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -2587,9 +2587,8 @@ def _check_k3_expert_placement(
-    Attention DP with EP-only MoE consumes one: each rank routes its own tokens
-    to this rank's static replica choice, and the dispatch delivers each route
-    to the rank owning that physical slot.
+    Attention TP ranks route disjoint slices of each DP replica's rows.
+    Each rank maps its own routes to physical slots before EP dispatch.
@@ -2608,13 +2607,12 @@ def _check_k3_expert_placement(
diff -- test/runtime/test_kimi_k3_expert_placement.py
@@ -18,7 +18,7 @@
-"""Kimi-K3 expert placement: 896 routed experts on 900 slots at EP20."""
+"""Kimi-K3 static expert placement with and without local DCP groups."""
@@ -53,29 +53,30 @@
-def _placement(ep_rank: int, device: str) -> ExpertLocationMetadata:
-    # Trivial placement, four GPUs per node: experts 0..3 sit on rank 0 (node
-    # 0) and again in slots 896..899 on rank 19 (node 4).
```

### PR #4760 - perf(kimi): overlap MegaMoE input preparation with shared expert computation

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4760
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_latent_front.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py`；关联提交 `161261f3163a`
- 自动提取（不是人工审计）: GitHub files API，12 个文件，+186/-97，可读补丁 619 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +16/-17 (33 lines); hunks: -3282,6 +3282,7 @@ def _routed_experts(; -3306,6 +3307,7 @@ def _routed_experts(; symbols: _routed_experts, _forward_attn_dp
- `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py` modified +11/-12 (23 lines); hunks: -206,6 +206,10 @@ def __init__(self, group, config, fleet, kernel, buffers, q...; -332,7 +336,7 @@ def __init__(; symbols: __init__, compute, prepare_kimi_mega_moe_weights, input_buffers
- `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +6/-13 (19 lines); hunks: -348,6 +348,7 @@ def experts(; -673,6 +674,7 @@ def gather_rows(; symbols: experts, gather_rows, test_attn_dp_fused_moe_keeps_inputs_local_and_owns_combine, scope
- `test/runtime/test_kimi_k3_latent_front.py` modified +4/-0 (4 lines); hunks: -78,6 +78,9 @@ def input_buffers(self, tokens, capacity):; -88,6 +91,7 @@ def forward(; symbols: input_buffers, prepare_mega_moe_inputs, forward

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3282,6 +3282,7 @@ def _routed_experts(
+        routing_prepared: object | None = None,
@@ -3306,6 +3307,7 @@ def _routed_experts(
+            routing_prepared=routing_prepared,
@@ -3878,13 +3880,9 @@ def _forward_attn_dp(
-        quant_out = None
-            activation, scales, ids, weights = self.experts.input_buffers(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/kimi_mega_moe.py
@@ -206,6 +206,10 @@ def __init__(self, group, config, fleet, kernel, buffers, quantizer):
+    def compute(self, weights: object) -> torch.Tensor:
+        """Dispatch and compute after all other streams have joined."""
+        return self._compute(weights, output=None)
@@ -332,7 +336,7 @@ def __init__(
-            self.run(row, ids, scores, weights, capacity)
+            self.prepare_inputs(row, ids, scores, capacity, None).compute(weights)
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -348,6 +348,7 @@ def experts(
```

### PR #4744 - perf(k3.1): opt-in prefill graphs on a layerwise PD prefill server

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4744
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/kimi-k3-1-pro.md`, `test/runtime/test_kimi_k31.py`；关联提交 `eb8f015d50af`
- 自动提取（不是人工审计）: GitHub files API，14 个文件，+219/-14，可读补丁 391 行。

- `test/runtime/test_kimi_k31.py` modified +26/-0 (26 lines); hunks: -345,6 +345,32 @@ def test_dsa_padded_prefill_replay_is_admitted_on_the_prefi...; symbols: test_dsa_padded_prefill_replay_is_admitted_on_the_prefill_and_aggregated_rol, test_layerwise_prefill_graph_lifts_only_the_prefill_role_layerwise_veto, test_dsa_spec_carries_the_padded_prefill_replay_admission
- `docs/recipes/kimi-k3-1-pro.md` modified +15/-0 (15 lines); hunks: -145,6 +145,13 @@ The following defaults, limits, and tuning options apply to...; -178,6 +185,14 @@ The following constraints apply across deployment topologies:
- `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +16/-10 (26 lines); hunks: -279,18 +279,24 @@ def dsa_padded_prefill_replay(; symbols: dsa_padded_prefill_replay
- `python/tokenspeed/runtime/execution/model_executor.py` modified +5/-0 (5 lines); hunks: -553,6 +553,10 @@ class ModelExecutorConfig:; -627,6 +631,7 @@ def from_server_args(; symbols: ModelExecutorConfig, from_server_args
- `python/tokenspeed/runtime/utils/server_args.py` modified +38/-0 (38 lines); hunks: -1100,6 +1100,10 @@ class ServerArgs:; -2144,6 +2148,25 @@ def retracting_role(self) -> bool:; symbols: ServerArgs, retracting_role, streams_kv_layerwise, replays_layerwise_prefill_graphs
- `python/tokenspeed/runtime/execution/prefill_graph.py` modified +4/-2 (6 lines); hunks: -984,8 +984,10 @@ def capture_plan(self) -> dict[str, list[tuple[int, int | N...; symbols: capture_plan
- `python/tokenspeed/runtime/pd/utils.py` modified +3/-1 (4 lines); hunks: -60,5 +60,7 @@ def __init__(self, device: str, gpu_id: int):; symbols: __init__, record_cache

```diff
diff -- test/runtime/test_kimi_k31.py
@@ -345,6 +345,32 @@ def test_dsa_padded_prefill_replay_is_admitted_on_the_prefill_and_aggregated_rol
+@pytest.mark.parametrize("enable_layerwise_prefill_graph", [False, True])
+@pytest.mark.parametrize("layerwise_interval", [0, 1])
+@pytest.mark.parametrize("role", ["prefill", "decode"])
+def test_layerwise_prefill_graph_lifts_only_the_prefill_role_layerwise_veto(
+    tmp_path, role, layerwise_interval, enable_layerwise_prefill_graph
+) -> None:
diff -- docs/recipes/kimi-k3-1-pro.md
@@ -145,6 +145,13 @@ The following defaults, limits, and tuning options apply to the AMD launch:
+- A PD prefill server with layerwise KV transfer (the default
+  `--disaggregation-layerwise-interval 1`) replays these graphs only with
+  `--enable-layerwise-prefill-graph`. On MI355X with TP8 and KVP8, it cut
+  prefill steps of 800 to 2,048 new tokens by 23% to 48%. The graphs reserve
+  about 2.8 GB per GPU out of the KV cache, which was about 9% of a prefill
+  server's KV cache at `--gpu-memory-utilization 0.88`. See
diff -- python/tokenspeed/runtime/layers/attention/configs/dsa.py
@@ -279,18 +279,24 @@ def dsa_padded_prefill_replay(
```

### PR #4385 - perf(k3.1): faster routing and down projection in the gfx950 MoE-tail launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4385
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/down.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/mix.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/polls.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py` 等 7 个文件；关联提交 `4800811ff4e6`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+305/-108，可读补丁 617 行。

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py` modified +178/-72 (250 lines); hunks: -58,7 +58,10; -116,24 +119,6 @@ def wave_umax(value):; symbols: _batcher, wave_umax, route_parts, extract
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py` modified +54/-7 (61 lines); hunks: -25,9 +25,12; -61,6 +64,29 @@ def row_sum(red, row, token):; symbols: row_sum, row_rs, router, quantize_latent
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/mix.py` modified +29/-7 (36 lines); hunks: -244,8 +244,11 @@ def stage_mix(; -269,6 +272,30 @@ def stage_mix(; symbols: stage_mix
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/polls.py` modified +15/-6 (21 lines); hunks: -53,37 +53,46; symbols: poll_pairs, poll_pairs_masks
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` modified +13/-8 (21 lines); hunks: -282,11 +282,14 @@ def gluon_kimi_k3_moe_tail_gfx950(; -390,13 +393,8 @@ def gluon_kimi_k3_moe_tail_gfx950(; symbols: gluon_kimi_k3_moe_tail_gfx950
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/down.py` modified +10/-4 (14 lines); hunks: -101,6 +101,12 @@ def load_inter(inter, workspace, tag, S: gl.constexpr, guard):; -118,7 +124,7 @@ def down_loads(w2, w2s, experts, group, nu, b0):; symbols: load_inter, down_loads, stage_down
- `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` modified +6/-4 (10 lines); hunks: -88,10 +88,12

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py
@@ -58,7 +58,10 @@
-from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.polls import poll_pairs
+from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.polls import (
+    poll_pairs,
+    poll_pairs_masks,
+)
@@ -116,24 +119,6 @@ def wave_umax(value):
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py
@@ -25,9 +25,12 @@
-They read the tagged post-attention-norm rows, in quarters of 1792 columns,
-with zero-seeded wave sums and BF16 handoffs. The latent rows are quantized
-to MXFP4 with the ceil(amax / 6) E8M0 scale rule.
+They read the post-attention rows in quarters of 1792 columns, with
+zero-seeded wave sums and BF16 handoffs. The router takes the mixed rows
+times the norm weight before the norm's 1 / rms is known and scales its
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/mix.py
@@ -244,8 +244,11 @@ def stage_mix(
```

### PR #4386 - perf(k3.1): run two requests' decode steps in the gfx950 MoE-tail launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4386
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_moe_tail.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/common.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/down.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/experts.py` 等 16 个文件；关联提交 `63fe27b0e1c6`
- 自动提取（不是人工审计）: GitHub files API，20 个文件，+1166/-224，可读补丁 2085 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +22/-1 (23 lines); hunks: -60,6 +60,7; -100,6 +101,7; symbols: _MoeTailBinding, serves, KimiLinearDecoderLayer, _prepare_moe_tail
- `tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py` modified +241/-36 (277 lines); hunks: -21,7 +21,8; -45,6 +46,7; symbols: _inputs, _tail_mlp_input, _fake_quantize_mxfp4, _check
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py` modified +184/-74 (258 lines); hunks: -44,6 +44,7; -58,7 +59,10; symbols: _batcher, wave_umax, route_parts, extract
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/latent.py` modified +161/-0 (161 lines); hunks: -94,6 +94,167 @@ def stage_lnorm(; symbols: stage_lnorm, _stage_lnorm_wide, _stage_lnorm_rows
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/kernel.py` modified +70/-29 (99 lines); hunks: -43,7 +43,10; -102,23 +105,21; symbols: _launch_metadata, gluon_kimi_k3_moe_tail_gfx950
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/oproj.py` modified +91/-5 (96 lines); hunks: -210,6 +210,82 @@ def stage_reduce(; -257,8 +333,18 @@ def stage_reduce(; symbols: stage_reduce, _stage_reduce_wide, _stage_reduce_rows, rearm_ar
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/contract.py` modified +68/-24 (92 lines); hunks: -26,7 +26,7; -36,6 +36,11; symbols: KimiK3MoeTailBuild, __post_init__, _expert_scratch, layout_rows
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/projections.py` modified +73/-9 (82 lines); hunks: -25,9 +25,12; -38,6 +41,7; symbols: row_sum, row_rs, router, shared_gate_up

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -60,6 +60,7 @@
+from dataclasses import replace as dataclass_replace
@@ -100,6 +101,7 @@
+    kimi_k3_moe_tail_rows,
@@ -4281,17 +4283,22 @@ class _MoeTailBinding:
+        rows: The decode row counts the tail runs: one request's
+            (``_decode_verify_width``), and several requests' where the
diff -- tokenspeed-kernel/test/amd/gfx950/ops/model/test_kimi_k3_moe_tail_gfx950.py
@@ -21,7 +21,8 @@
-import socket
+import os
+import tempfile
@@ -45,6 +46,7 @@
+    kimi_k3_moe_tail_rows,
@@ -88,10 +90,12 @@
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/kimi_k3/moe_tail/_stages/route.py
@@ -44,6 +44,7 @@
```

### PR #4771 - perf(kimi): eliminate RSAG staging copies and fuse Add3 with all-gather

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4771
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_deepep.py`, `test/runtime/test_kimi_k3_deepep.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `dd1cd073d99f`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+542/-202，可读补丁 1272 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +20/-9 (29 lines); hunks: -127,6 +127,7; -3926,6 +3927,13 @@ def _forward_attn_dp(; symbols: _forward_attn_dp
- `python/tokenspeed/runtime/models/kimi_k3_deepep.py` modified +1/-2 (3 lines); hunks: -251,9 +251,8 @@ def compute_shared() -> None:; symbols: compute_shared
- `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +21/-20 (41 lines); hunks: -37,6 +37,7; -410,7 +411,9 @@ def up(value, residual, shared, *, norm_weight, eps):; symbols: up, dispatch, reduce_scatter_rows, gather_rows
- `test/runtime/test_kimi_k3_deepep.py` modified +1/-2 (3 lines); hunks: -120,8 +120,7 @@ def experts(; symbols: experts, gather

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -127,6 +127,7 @@
+    acquire_token_reduce_scatter_input,
@@ -3926,6 +3927,13 @@ def _forward_attn_dp(
+        split_projection = splits_up_proj_in_graphs and graph_phase
+        tp_group = self.mapping.attn.tp_group
+        shared_out = (
+            acquire_token_reduce_scatter_input(hidden_states, tp_group)
diff -- python/tokenspeed/runtime/models/kimi_k3_deepep.py
@@ -251,9 +251,8 @@ def compute_shared() -> None:
-            # Consumed immediately by routed_expert_norm and routed_expert_up_proj.
-                routed, group=tp.tp_group, scattered_num_tokens=counts, safe=False
+                routed, group=tp.tp_group, scattered_num_tokens=counts
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -37,6 +37,7 @@
+from tokenspeed.runtime.distributed.comm_backend import get_global_backend
@@ -410,7 +411,9 @@ def up(value, residual, shared, *, norm_weight, eps):
-            attn=SimpleNamespace(dp_rank=rank, dp_size=2, tp_rank=0, tp_size=1),
```

### PR #4830 - docs(recipes): use DeepSeek V4.1-Flash-1214, drop GLM5/5.2, share one Kimi K2 config

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4830
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/kimi-k2-5-k2-6.md`；关联提交 `735f6ec6065f`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+57/-148，可读补丁 317 行。

- `docs/recipes/kimi-k2-5-k2-6.md` modified +19/-15 (34 lines); hunks: -1,32 +1,36

```diff
diff -- docs/recipes/kimi-k2-5-k2-6.md
@@ -1,32 +1,36 @@
-# Kimi K2.5 / K2.6
+# Kimi K2.5 / K2.6 / K2.7
-Use this recipe to serve Kimi K2.5 or K2.6 with remote code, long context,
-reasoning and tool parsers, and explicit MLA and MoE backends. You can also add
-a compatible DFlash draft to Kimi K2.6.
+Use this recipe to serve Kimi K2.5, K2.6, or K2.7 with remote code, long
```

### PR #4891 - test(agentx): update Kimi K3.1 AgentX recipes for FP32 KDA and optimized PD serving

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4891
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/bench_agentx.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/agg_dcp8.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh`, `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/gateway.sh` 等 8 个文件；关联提交 `e92702fb20c6`
- 自动提取（不是人工审计）: GitHub files API，8 个文件，+47/-25，可读补丁 191 行。

- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2_services.sh` modified +5/-5 (10 lines); hunks: -46,16 +46,16 @@ PY
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh` modified +3/-2 (5 lines); hunks: -66,7 +66,8 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \; -99,7 +100,7 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh` modified +3/-1 (4 lines); hunks: -51,6 +51,7 @@ SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); -67,9 +68,10 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/agg_dcp8.sh` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ exec ts serve \
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/gateway.sh` modified +0/-2 (2 lines); hunks: -37,8 +37,6 @@ exec python3 -m smg launch \
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md` modified +21/-9 (30 lines); hunks: -6,7 +6,7 @@ domain.; -22,14 +22,15 @@ it is not a separate prefill engine plus multiple decode eng...
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/serve_dwdp16_dep16.sh` modified +13/-4 (17 lines); hunks: -37,12 +37,17 @@ export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?local Inferact/...; -61,7 +66,7 @@ SRUN_ARGS=(
- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/bench_agentx.sh` modified +1/-1 (2 lines); hunks: -48,7 +48,7 @@ export SHARED_L2_OWNER="${SHARED_L2_OWNER:-}"

```diff
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/shared_l2_services.sh
@@ -46,16 +46,16 @@ PY
-            --num-providers 16 --headroom-lcm-blocks 680 --client-timeout-s 600 \
+            --num-providers 16 --headroom-lcm-blocks 0 --client-timeout-s 600 \
-        : "${SHARED_L2_PROVIDER_BYTES:?}" "${SHARED_L2_HEAD_PROVIDER_BYTES:?}"
+        shift
+        provider_bytes=("$@")
+        : "${SLURM_NODEID:?}"
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/decode_dep16.sh
@@ -66,7 +66,8 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \
-    --mamba-ssm-dtype bfloat16 \
+    --mamba-ssm-dtype float32 \
+    --linear-attn-history-capacity 16 \
@@ -99,7 +100,7 @@ exec python3 -m tokenspeed.runtime.entrypoints.engine \
-    --retraction-snapshot-host-gb 20 \
+    --retraction-snapshot-host-gb 8 \
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/configs/prefill_dwdp16.sh
@@ -51,6 +51,7 @@ SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
```

### PR #4892 - docs(agentx): link Kimi K3.1 recipes and concurrency settings on InferenceX

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4892
- 状态/时间: merged / 2026-12-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md`；关联提交 `3ff8631b03b7`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+5/-0，可读补丁 12 行。

- `test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md` modified +5/-0 (5 lines); hunks: -9,6 +9,11 @@ domain.

```diff
diff -- test/agentic_benchmark/kimi_k3.1/tokenspeed_agentx/README.md
@@ -9,6 +9,11 @@ domain.
+For more deployment options and the latest performance-tuned configurations, see
+[TokenSpeed’s Kimi K3.1 AgentX recipes on InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokens
+For the corresponding concurrency settings, search for `kimik3.1-fp4-gb300-tokenspeed`
+in [`nvidia-master.yaml`](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/configs/nvidia-master.yaml).
```

### PR #5103 - perf(kimi-k3): keep the residual row-owned at wide decode through owner-mix AttnRes junctions

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5103
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/models/kimi_k3_comm.py`, `test/runtime/test_kimi_k3_comm_arming.py`, `test/runtime/test_kimi_k3_moe_fork_warmup.py`, `test/runtime/test_kimi_k3_row_windows.py` 等 6 个文件；关联提交 `22618cc3c183`
- 自动提取（不是人工审计）: GitHub files API，13 个文件，+1303/-34，可读补丁 1631 行。

- `python/tokenspeed/runtime/models/kimi_k3_comm.py` modified +153/-14 (167 lines); hunks: -86,6 +86,8; -309,6 +311,8 @@ class K3AttnComm:; symbols: K3AttnComm, __init__, row_windows, owns_rows
- `python/tokenspeed/runtime/models/kimi_k3.py` modified +9/-5 (14 lines); hunks: -4291,7 +4291,7 @@ def forward(; -4892,14 +4892,17 @@ def _forward_fused_attnres_graph(; symbols: forward, _forward_fused_attnres_graph, _dspark_capture_stream, _sharded_residual_stream
- `test/runtime/test_kimi_k3_comm_arming.py` modified +177/-0 (177 lines); hunks: -1118,6 +1118,183 @@ def test_the_row_junction_takes_every_windowed_partial(m...; symbols: test_the_row_junction_takes_every_windowed_partial, _recording_owned_junction, RecordingOwnedJunction, __init__
- `test/runtime/test_kimi_k3_row_windows.py` modified +52/-1 (53 lines); hunks: -535,8 +535,25 @@ def _ordinary_bytes() -> int:; -568,11 +585,33 @@ def _check_row_junction_survives_release() -> None:; symbols: _ordinary_bytes, _owned_rows_run, _check_row_junction_survives_release
- `test/runtime/test_kimi_k3_sharded_residual.py` modified +38/-0 (38 lines); hunks: -477,6 +477,44 @@ def gather(owned, total):; symbols: gather, test_stream_keeps_owned_junction_widths_in_captured_decode, stream, test_stream_is_limited_to_tp8_prefill_rows
- `test/runtime/test_kimi_k3_moe_fork_warmup.py` modified +2/-2 (4 lines); hunks: -1077,7 +1077,7 @@ def gather_prefix(*args, **kwargs):; -1112,7 +1112,7 @@ def up_proj_inject_ar(routed_latent, shared_partial, prefi...; symbols: gather_prefix, up_proj_inject_ar

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3_comm.py
@@ -86,6 +86,8 @@
+# Fewest rows whose AttnRes junctions keep each rank's residual rows (NVIDIA): a K3.1 step nets -293 us at 384, +37 at 512.
+_OWNED_JUNCTION_MIN_TOKENS = 512
@@ -309,6 +311,8 @@ class K3AttnComm:
+    # The parity of the next owned-row gather; consecutive gathers alternate.
+    owned_gather_parity: ClassVar[int] = _kept("K3AttnComm", "owned_gather_parity", 0)
@@ -468,6 +472,15 @@ def row_windows(
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -4291,7 +4291,7 @@ def forward(
-                elif prefix_is_sharded and self.comm.row_columns_ready:
+                elif prefix_is_sharded and self.comm.row_columns_ready(num_tokens):
@@ -4892,14 +4892,17 @@ def _forward_fused_attnres_graph(
-            projection_out is not None
+            (
+                projection_out is not None
diff -- test/runtime/test_kimi_k3_comm_arming.py
@@ -1118,6 +1118,183 @@ def test_the_row_junction_takes_every_windowed_partial(monkeypatch):
```

### PR #5169 - perf(kimi-k3): dispatch the experts' MXFP8 input and FP32 routing weights

- 链接: https://github.com/lightseekorg/tokenspeed/pull/5169
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/kimi_k3.py`, `test/runtime/test_kimi_k3_expert_placement.py`, `test/runtime/test_kimi_k3_moe_attn_dp.py`；关联提交 `899b837d336a`
- 自动提取（不是人工审计）: GitHub files API，15 个文件，+590/-41，可读补丁 931 行。

- `python/tokenspeed/runtime/models/kimi_k3.py` modified +15/-2 (17 lines); hunks: -3028,6 +3028,11 @@ def __init__(; -4006,6 +4011,12 @@ def _forward_attn_dp(; symbols: __init__, _forward_attn_dp
- `test/runtime/test_kimi_k3_moe_attn_dp.py` modified +147/-2 (149 lines); hunks: -32,6 +32,7; -103,6 +104,7 @@ def __init__(self, **kwargs):; symbols: __init__, dispatch, combine, up
- `test/runtime/test_kimi_k3_expert_placement.py` modified +1/-0 (1 lines); hunks: -89,6 +89,7 @@ def __init__(self, **kwargs):; symbols: __init__

```diff
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3028,6 +3028,11 @@ def __init__(
+                    dispatch_format=(
+                        None
+                        if self.experts.input_quantizer is None
+                        else self.experts.input_quantizer.format
+                    ),
@@ -4006,6 +4011,12 @@ def _forward_attn_dp(
diff -- test/runtime/test_kimi_k3_moe_attn_dp.py
@@ -32,6 +32,7 @@
+from tokenspeed_kernel.ops.moe.types import MoEInputQuantizer
@@ -103,6 +104,7 @@ def __init__(self, **kwargs):
+            self.input_quantizer = None
@@ -382,8 +384,9 @@ def dispatch(local_hidden, local_ids, local_weights, max_tokens):
-        torch.testing.assert_close(local_weights, weights[rank, :rows])
-        return received, ids.reshape(-1, 2), weights.reshape(-1, 2)
diff -- test/runtime/test_kimi_k3_expert_placement.py
@@ -89,6 +89,7 @@ def __init__(self, **kwargs):
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
