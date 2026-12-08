# TokenSpeed DeepSeek V4.1 模型 PR 优化历史

## 2026-10-05 人工 diff 复核

[四项 launch/JIT 优化的完整复核](README.en.md#2026-10-05-manual-diff-review)覆盖 #1663、
#1685、#1794 和 #1814，包含完整 diff 范围、动机、关键代码和验证要求。
下面其余机器提取条目仍是发现 PR 的索引，不能直接视为已核验优化结论。

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/design/deepseek-v41-context-parallelism.md` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3093](https://github.com/lightseekorg/tokenspeed/pull/3093), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) |
| `docs/guides/dsv41-adaptive-dspark.md` | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216), [#3479](https://github.com/lightseekorg/tokenspeed/pull/3479), [#3516](https://github.com/lightseekorg/tokenspeed/pull/3516), [#3539](https://github.com/lightseekorg/tokenspeed/pull/3539), [#3900](https://github.com/lightseekorg/tokenspeed/pull/3900), [#3924](https://github.com/lightseekorg/tokenspeed/pull/3924), [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) |
| `docs/recipes/deepseek-v4-1-flash.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) |
| `python/tokenspeed/runtime/configs/deepseek_v41_config.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#1953](https://github.com/lightseekorg/tokenspeed/pull/1953), [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512), [#2554](https://github.com/lightseekorg/tokenspeed/pull/2554), [#2867](https://github.com/lightseekorg/tokenspeed/pull/2867), [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216), [#3479](https://github.com/lightseekorg/tokenspeed/pull/3479), [#3516](https://github.com/lightseekorg/tokenspeed/pull/3516), ... (19 total) |
| `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1614](https://github.com/lightseekorg/tokenspeed/pull/1614), [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1663](https://github.com/lightseekorg/tokenspeed/pull/1663), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), ... (38 total) |
| `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3303](https://github.com/lightseekorg/tokenspeed/pull/3303), [#3371](https://github.com/lightseekorg/tokenspeed/pull/3371) |
| `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290), [#3135](https://github.com/lightseekorg/tokenspeed/pull/3135) |
| `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3093](https://github.com/lightseekorg/tokenspeed/pull/3093) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1870](https://github.com/lightseekorg/tokenspeed/pull/1870), [#3891](https://github.com/lightseekorg/tokenspeed/pull/3891) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611), [#1614](https://github.com/lightseekorg/tokenspeed/pull/1614), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2230](https://github.com/lightseekorg/tokenspeed/pull/2230), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290), [#2329](https://github.com/lightseekorg/tokenspeed/pull/2329), [#2741](https://github.com/lightseekorg/tokenspeed/pull/2741), [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830), ... (18 total) |
| `python/tokenspeed/runtime/models/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1640](https://github.com/lightseekorg/tokenspeed/pull/1640), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#1732](https://github.com/lightseekorg/tokenspeed/pull/1732), [#1767](https://github.com/lightseekorg/tokenspeed/pull/1767), ... (69 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1767](https://github.com/lightseekorg/tokenspeed/pull/1767), [#1979](https://github.com/lightseekorg/tokenspeed/pull/1979), [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), ... (31 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` | [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2554](https://github.com/lightseekorg/tokenspeed/pull/2554), [#3898](https://github.com/lightseekorg/tokenspeed/pull/3898), [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224) |
| `python/tokenspeed/runtime/models/deepseek_v41_engram.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3005](https://github.com/lightseekorg/tokenspeed/pull/3005), [#3067](https://github.com/lightseekorg/tokenspeed/pull/3067), [#3161](https://github.com/lightseekorg/tokenspeed/pull/3161), [#3165](https://github.com/lightseekorg/tokenspeed/pull/3165), ... (15 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_moe.py` | [#1770](https://github.com/lightseekorg/tokenspeed/pull/1770), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#3028](https://github.com/lightseekorg/tokenspeed/pull/3028), [#3912](https://github.com/lightseekorg/tokenspeed/pull/3912) |
| `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `python/tokenspeed/runtime/models/deepseek_v41_vision.py` | [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844) |
| `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748), [#1815](https://github.com/lightseekorg/tokenspeed/pull/1815), [#1885](https://github.com/lightseekorg/tokenspeed/pull/1885), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466), [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209), [#3241](https://github.com/lightseekorg/tokenspeed/pull/3241) |
| `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748), [#1885](https://github.com/lightseekorg/tokenspeed/pull/1885), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466), [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209), [#3241](https://github.com/lightseekorg/tokenspeed/pull/3241) |
| `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466), [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718), [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209), [#3241](https://github.com/lightseekorg/tokenspeed/pull/3241) |
| `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) |
| `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` | [#3516](https://github.com/lightseekorg/tokenspeed/pull/3516), [#3638](https://github.com/lightseekorg/tokenspeed/pull/3638), [#3706](https://github.com/lightseekorg/tokenspeed/pull/3706) |
| `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#1715](https://github.com/lightseekorg/tokenspeed/pull/1715), [#1885](https://github.com/lightseekorg/tokenspeed/pull/1885), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718) |
| `test/ci_system/test_deepseek_v41_pd_launcher.py` | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#1715](https://github.com/lightseekorg/tokenspeed/pull/1715), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718) |
| `test/cli/test_serve_smg_deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) |
| `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718), [#3405](https://github.com/lightseekorg/tokenspeed/pull/3405) |
| `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` | [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224), [#4268](https://github.com/lightseekorg/tokenspeed/pull/4268), [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334) |
| `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224), [#4308](https://github.com/lightseekorg/tokenspeed/pull/4308), [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334) |
| `test/runtime/run_deepseek_v41_eval.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552) |
| `test/runtime/test_deepseek_v41_attention.py` | [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3093](https://github.com/lightseekorg/tokenspeed/pull/3093), [#3826](https://github.com/lightseekorg/tokenspeed/pull/3826), [#3872](https://github.com/lightseekorg/tokenspeed/pull/3872) |
| `test/runtime/test_deepseek_v41_cache.py` | [#1498](https://github.com/lightseekorg/tokenspeed/pull/1498), [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509), [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611), [#1614](https://github.com/lightseekorg/tokenspeed/pull/1614), [#1618](https://github.com/lightseekorg/tokenspeed/pull/1618), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), ... (54 total) |
| `test/runtime/test_deepseek_v41_config.py` | [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509), [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1640](https://github.com/lightseekorg/tokenspeed/pull/1640), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1940](https://github.com/lightseekorg/tokenspeed/pull/1940), [#1978](https://github.com/lightseekorg/tokenspeed/pull/1978), [#2329](https://github.com/lightseekorg/tokenspeed/pull/2329), [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830), ... (13 total) |
| `test/runtime/test_deepseek_v41_dp_collectives.py` | [#3492](https://github.com/lightseekorg/tokenspeed/pull/3492), [#3504](https://github.com/lightseekorg/tokenspeed/pull/3504), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334) |
| `test/runtime/test_deepseek_v41_dp_service.py` | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216) |
| `test/runtime/test_deepseek_v41_dspark.py` | [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509), [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1698](https://github.com/lightseekorg/tokenspeed/pull/1698), [#1767](https://github.com/lightseekorg/tokenspeed/pull/1767), ... (46 total) |
| `test/runtime/test_deepseek_v41_dspark_sampling.py` | [#2554](https://github.com/lightseekorg/tokenspeed/pull/2554), [#3898](https://github.com/lightseekorg/tokenspeed/pull/3898), [#3900](https://github.com/lightseekorg/tokenspeed/pull/3900) |
| `test/runtime/test_deepseek_v41_engram.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#1979](https://github.com/lightseekorg/tokenspeed/pull/1979), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2483](https://github.com/lightseekorg/tokenspeed/pull/2483), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3005](https://github.com/lightseekorg/tokenspeed/pull/3005), ... (19 total) |
| `test/runtime/test_deepseek_v41_eval.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) |
| `test/runtime/test_deepseek_v41_fused_decode.py` | [#3102](https://github.com/lightseekorg/tokenspeed/pull/3102), [#3139](https://github.com/lightseekorg/tokenspeed/pull/3139), [#3642](https://github.com/lightseekorg/tokenspeed/pull/3642), [#3826](https://github.com/lightseekorg/tokenspeed/pull/3826) |
| `test/runtime/test_deepseek_v41_inputs.py` | [#1421](https://github.com/lightseekorg/tokenspeed/pull/1421), [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509), [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1569](https://github.com/lightseekorg/tokenspeed/pull/1569), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1640](https://github.com/lightseekorg/tokenspeed/pull/1640), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1774](https://github.com/lightseekorg/tokenspeed/pull/1774), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#1916](https://github.com/lightseekorg/tokenspeed/pull/1916), [#1956](https://github.com/lightseekorg/tokenspeed/pull/1956), ... (48 total) |
| `test/runtime/test_deepseek_v41_kvp.py` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3093](https://github.com/lightseekorg/tokenspeed/pull/3093) |
| `test/runtime/test_deepseek_v41_model.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1640](https://github.com/lightseekorg/tokenspeed/pull/1640), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#1767](https://github.com/lightseekorg/tokenspeed/pull/1767), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), ... (55 total) |
| `test/runtime/test_deepseek_v41_packed_attention.py` | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216), [#3479](https://github.com/lightseekorg/tokenspeed/pull/3479), [#3516](https://github.com/lightseekorg/tokenspeed/pull/3516), [#3618](https://github.com/lightseekorg/tokenspeed/pull/3618), [#3667](https://github.com/lightseekorg/tokenspeed/pull/3667) |
| `test/runtime/test_deepseek_v41_tokenizer.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835), [#3230](https://github.com/lightseekorg/tokenspeed/pull/3230) |
| `test/runtime/test_deepseek_v41_vision.py` | [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2680](https://github.com/lightseekorg/tokenspeed/pull/2680) |
| `test/runtime/test_deepseek_v4_config.py` | [#1498](https://github.com/lightseekorg/tokenspeed/pull/1498), [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509), [#1571](https://github.com/lightseekorg/tokenspeed/pull/1571), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1618](https://github.com/lightseekorg/tokenspeed/pull/1618), [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#1770](https://github.com/lightseekorg/tokenspeed/pull/1770), [#1774](https://github.com/lightseekorg/tokenspeed/pull/1774), [#1950](https://github.com/lightseekorg/tokenspeed/pull/1950), ... (36 total) |
| `test/runtime/test_deepseek_v4_mega_moe.py` | [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#2326](https://github.com/lightseekorg/tokenspeed/pull/2326), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) |
| `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` | [#1953](https://github.com/lightseekorg/tokenspeed/pull/1953), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py` | [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619), [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#2079](https://github.com/lightseekorg/tokenspeed/pull/2079), [#2269](https://github.com/lightseekorg/tokenspeed/pull/2269), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/dense_prefill.py` | [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` | [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#1842](https://github.com/lightseekorg/tokenspeed/pull/1842), [#2079](https://github.com/lightseekorg/tokenspeed/pull/2079), [#2191](https://github.com/lightseekorg/tokenspeed/pull/2191), [#2278](https://github.com/lightseekorg/tokenspeed/pull/2278), [#2559](https://github.com/lightseekorg/tokenspeed/pull/2559), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835), [#2858](https://github.com/lightseekorg/tokenspeed/pull/2858) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` | [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619), [#1627](https://github.com/lightseekorg/tokenspeed/pull/1627), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#2269](https://github.com/lightseekorg/tokenspeed/pull/2269), [#2713](https://github.com/lightseekorg/tokenspeed/pull/2713), [#2817](https://github.com/lightseekorg/tokenspeed/pull/2817), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` | [#2079](https://github.com/lightseekorg/tokenspeed/pull/2079), [#2269](https://github.com/lightseekorg/tokenspeed/pull/2269), [#2559](https://github.com/lightseekorg/tokenspeed/pull/2559), [#2688](https://github.com/lightseekorg/tokenspeed/pull/2688), [#2846](https://github.com/lightseekorg/tokenspeed/pull/2846) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` | [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619), [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#2169](https://github.com/lightseekorg/tokenspeed/pull/2169), [#2700](https://github.com/lightseekorg/tokenspeed/pull/2700), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/dense_prefill.py` | [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/dense_prefill_sparse.py` | [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` | [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#1842](https://github.com/lightseekorg/tokenspeed/pull/1842), [#2169](https://github.com/lightseekorg/tokenspeed/pull/2169), [#2559](https://github.com/lightseekorg/tokenspeed/pull/2559), [#2688](https://github.com/lightseekorg/tokenspeed/pull/2688), [#2700](https://github.com/lightseekorg/tokenspeed/pull/2700), [#2785](https://github.com/lightseekorg/tokenspeed/pull/2785), [#2789](https://github.com/lightseekorg/tokenspeed/pull/2789), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835), [#2846](https://github.com/lightseekorg/tokenspeed/pull/2846), [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` | [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619), [#1627](https://github.com/lightseekorg/tokenspeed/pull/1627), [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678), [#2125](https://github.com/lightseekorg/tokenspeed/pull/2125), [#2197](https://github.com/lightseekorg/tokenspeed/pull/2197), [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/__init__.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/dims.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/moe_input.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/router.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/seam.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` | [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167), [#2189](https://github.com/lightseekorg/tokenspeed/pull/2189), [#2192](https://github.com/lightseekorg/tokenspeed/pull/2192), [#2700](https://github.com/lightseekorg/tokenspeed/pull/2700), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` | [#1742](https://github.com/lightseekorg/tokenspeed/pull/1742), [#1969](https://github.com/lightseekorg/tokenspeed/pull/1969), [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167), [#2171](https://github.com/lightseekorg/tokenspeed/pull/2171), [#2189](https://github.com/lightseekorg/tokenspeed/pull/2189), [#2192](https://github.com/lightseekorg/tokenspeed/pull/2192), [#2194](https://github.com/lightseekorg/tokenspeed/pull/2194) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json` | [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167), [#2189](https://github.com/lightseekorg/tokenspeed/pull/2189) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json` | [#2202](https://github.com/lightseekorg/tokenspeed/pull/2202) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` | [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167), [#2189](https://github.com/lightseekorg/tokenspeed/pull/2189), [#2204](https://github.com/lightseekorg/tokenspeed/pull/2204) |
| `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` | [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167), [#2377](https://github.com/lightseekorg/tokenspeed/pull/2377), [#2700](https://github.com/lightseekorg/tokenspeed/pull/2700), [#3126](https://github.com/lightseekorg/tokenspeed/pull/3126), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211), [#4226](https://github.com/lightseekorg/tokenspeed/pull/4226) |
| `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` | [#2494](https://github.com/lightseekorg/tokenspeed/pull/2494), [#3949](https://github.com/lightseekorg/tokenspeed/pull/3949), [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` | [#2964](https://github.com/lightseekorg/tokenspeed/pull/2964), [#2996](https://github.com/lightseekorg/tokenspeed/pull/2996), [#3126](https://github.com/lightseekorg/tokenspeed/pull/3126), [#3386](https://github.com/lightseekorg/tokenspeed/pull/3386), [#3504](https://github.com/lightseekorg/tokenspeed/pull/3504), [#3508](https://github.com/lightseekorg/tokenspeed/pull/3508), [#3872](https://github.com/lightseekorg/tokenspeed/pull/3872), [#3900](https://github.com/lightseekorg/tokenspeed/pull/3900), [#3969](https://github.com/lightseekorg/tokenspeed/pull/3969), [#4226](https://github.com/lightseekorg/tokenspeed/pull/4226) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619), [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1654](https://github.com/lightseekorg/tokenspeed/pull/1654), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1699](https://github.com/lightseekorg/tokenspeed/pull/1699), [#1737](https://github.com/lightseekorg/tokenspeed/pull/1737), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), ... (36 total) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/__init__.py` | [#1689](https://github.com/lightseekorg/tokenspeed/pull/1689) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py` | [#1689](https://github.com/lightseekorg/tokenspeed/pull/1689) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/__init__.py` | [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290) |
| ... | 46 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [8573652c428e](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c)（2026-12-08）
- git 追溯 PR 数: 256
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 256
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-09-15 | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549) | merged | feat(model): support basic deepseek v4.1 flash | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-09-15 | [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552) | merged | feat(model): support basic deepseek v4.1 flash for amd | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_eval.py` |
| 2026-09-15 | [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565) | merged | feat: enable pcg for DeepSeek V4.1 Flash | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-09-15 | [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567) | merged | feat(dsv41): support vision inputs | `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/configs/deepseek_v41_config.py` |
| 2026-09-15 | [#1556](https://github.com/lightseekorg/tokenspeed/pull/1556) | merged | kernel(refactor): clean up thirdparty kernels part 2 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-09-15 | [#1498](https://github.com/lightseekorg/tokenspeed/pull/1498) | merged | feat(dcp): Add DeepSeek V4 decode context parallelism | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` |
| 2026-09-15 | [#1571](https://github.com/lightseekorg/tokenspeed/pull/1571) | merged | chore: replace deprecated collective APIs | `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-09-16 | [#1580](https://github.com/lightseekorg/tokenspeed/pull/1580) | merged | ci(dsv41): add deepseek v4.1 flash eval | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py` |
| 2026-09-16 | [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594) | merged | feat(v41): SWA bounded replay and CED decoder narrowing | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` |
| 2026-09-16 | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595) | merged | feat(dsv41): support basic prefill/decode disaggregation with DSpark for DeepSeek V4.1 Flash | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-17 | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603) | merged | ci: cover DeepSeek V4.1 Flash PD on GB300 | `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-09-17 | [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611) | merged | refactor(dsv41): retain exactly the attention window and the compressor pair | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-17 | [#1619](https://github.com/lightseekorg/tokenspeed/pull/1619) | merged | feat(amd): add gluon DSV4.1 selected attention and dense prefill | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` |
| 2026-09-17 | [#1614](https://github.com/lightseekorg/tokenspeed/pull/1614) | merged | refactor(cache): declare replayable groups with a flag instead of a second window | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-17 | [#1618](https://github.com/lightseekorg/tokenspeed/pull/1618) | merged | refactor(cache): own the pool-sizing capacity model in the C++ scheduler | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` |
| 2026-09-18 | [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636) | merged | perf(dsv41): Optimize DeepSeek V4.1-flash on H20 | `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-18 | [#1569](https://github.com/lightseekorg/tokenspeed/pull/1569) | merged | perf: capture KDA prefill in CUDA graphs and fix NVFP4 MoE routing padding | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/backends/state/kda_prefill_metadata.py`, `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` |
| 2026-09-18 | [#1634](https://github.com/lightseekorg/tokenspeed/pull/1634) | merged | feat(kimi-k3): support Hopper PD with DeepEP and DSpark | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-09-19 | [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623) | merged | feat(amd): add gluon DSV4.1 CSA2 indexer | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` |
| 2026-09-19 | [#1640](https://github.com/lightseekorg/tokenspeed/pull/1640) | merged | refactor: establish coding guidelines and simplify attribute access | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_config.py` |
| 2026-09-19 | [#1627](https://github.com/lightseekorg/tokenspeed/pull/1627) | merged | perf(kernel-amd): drop gl.barrier() calls the compiler already emits | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` |
| 2026-09-20 | [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660) | merged | perf(dsv41): run the DSpark draft window attention on selected_attention | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-20 | [#1663](https://github.com/lightseekorg/tokenspeed/pull/1663) | merged | perf(dsv41): share the native decode schedule across layers in a forward | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-20 | [#1654](https://github.com/lightseekorg/tokenspeed/pull/1654) | merged | refactor(kernel): drop tags and SelectionObjective from kernel selection | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/gluon.py` |
| 2026-09-21 | [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664) | merged | perf(moe): FlashInfer CUTLASS MXFP4 experts on Hopper (W4A16 auto, W4A8 opt-in) + V4.1 log fixes | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-09-21 | [#1683](https://github.com/lightseekorg/tokenspeed/pull/1683) | merged | perf(dsv41): select Reindex rows from the compacted candidate pool | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py` |
| 2026-09-21 | [#1685](https://github.com/lightseekorg/tokenspeed/pull/1685) | merged | perf(dsv41): fuse the FP8 index-query quantization into one kernel | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-09-21 | [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686) | merged | perf(dsv41): fuse the DSpark decode prologue, draft tail and sampler sync into a handful of launches | `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` |
| 2026-09-21 | [#1698](https://github.com/lightseekorg/tokenspeed/pull/1698) | merged | test(dspark): drafts must follow their rows when the decode batch is permuted | `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-09-21 | [#1678](https://github.com/lightseekorg/tokenspeed/pull/1678) | merged | refactor(kernel): name Gluon kernels after their registration | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py` |
| 2026-09-22 | [#1689](https://github.com/lightseekorg/tokenspeed/pull/1689) | merged | perf(dsv41): score only the candidate pool on Hopper with a CuTe DSL sparse indexer | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` |
| 2026-09-22 | [#1719](https://github.com/lightseekorg/tokenspeed/pull/1719) | merged | fix(dsv41): stop recompiling the sparse index scorer per prefill chunk | `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` |
| 2026-09-22 | [#1702](https://github.com/lightseekorg/tokenspeed/pull/1702) | merged | fix(kernel): remove deepgemm BF16 JIT patch | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-09-22 | [#1699](https://github.com/lightseekorg/tokenspeed/pull/1699) | merged | refactor(kernel): consolidate attention selection traits | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` |
| 2026-09-22 | [#1715](https://github.com/lightseekorg/tokenspeed/pull/1715) | merged | feat(pd): capture prefill CUDA graphs on the prefill role | `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-09-22 | [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701) | merged | refactor(kernel): clean up dsv4 mega moe apis | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py` |
| 2026-09-23 | [#1742](https://github.com/lightseekorg/tokenspeed/pull/1742) | merged | ci(amd-kernel): Group DeepSeek V4.1 MXFP8 GEMM benchmarks by model | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` |
| 2026-09-25 | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748) | merged | ci: turn on dspark for dsv4.1 ci | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` |
| 2026-09-25 | [#1794](https://github.com/lightseekorg/tokenspeed/pull/1794) | merged | perf(dsv41): stop recompiling compressor_metadata on every prefill chunk | `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-09-25 | [#1737](https://github.com/lightseekorg/tokenspeed/pull/1737) | merged | feat(dsa): select top-k rows on Hopper with a CuTe DSL DeepSelect kernel | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_cute_dsl/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` |
| 2026-09-25 | [#1509](https://github.com/lightseekorg/tokenspeed/pull/1509) | merged | feat(memory): reserve the CUDA-graph pools in the KV cache budget | `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-09-26 | [#1774](https://github.com/lightseekorg/tokenspeed/pull/1774) | merged | feat(plugins): load out-of-tree models through entry points and model profiles (RFC 0001) | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-09-27 | [#1814](https://github.com/lightseekorg/tokenspeed/pull/1814) | merged | perf(dsv41): stop recompiling compressor_pool for every prefill length | `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-09-27 | [#1815](https://github.com/lightseekorg/tokenspeed/pull/1815) | merged | ci(amd): reuse cached model weights and tokenizers | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` |
| 2026-09-28 | [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844) | merged | feat(dsv41): support vit batching | `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py` |
| 2026-09-28 | [#1821](https://github.com/lightseekorg/tokenspeed/pull/1821) | merged | perf(kernel): stop recompiling kernels on per-batch compile-time parameters | `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton.py` |
| 2026-09-28 | [#1842](https://github.com/lightseekorg/tokenspeed/pull/1842) | merged | fix(kernel): pass the remaining per-batch kernel parameters at runtime | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` |
| 2026-09-29 | [#1868](https://github.com/lightseekorg/tokenspeed/pull/1868) | merged | fix(kernel): stop dsv41 address kernels recompiling on page-table geometry | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-09-29 | [#1870](https://github.com/lightseekorg/tokenspeed/pull/1870) | merged | perf(cache): expand page x field zero ranges on the device | `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-30 | [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863) | merged | perf(dsv41): skip decoder work for incomplete prefill chunks | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-01 | [#1421](https://github.com/lightseekorg/tokenspeed/pull/1421) | merged | perf(autotune): tune exact decode shapes and refresh GEMM routes | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/layers/dense/unquant.py` |
| 2026-10-03 | [#1885](https://github.com/lightseekorg/tokenspeed/pull/1885) | merged | chore(server-args): default gpu_memory_utilization to 0.95 at every world size | `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` |
| 2026-10-04 | [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971) | merged | refactor(linear): select V4.1 FP8 methods during construction | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-04 | [#1916](https://github.com/lightseekorg/tokenspeed/pull/1916) | merged | feat(spec): draft-tree speculative decoding | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/linear/causal_conv1d.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` |
| 2026-10-04 | [#1969](https://github.com/lightseekorg/tokenspeed/pull/1969) | merged | ci(amd-kernel): Retune gfx950 kernel benchmark regression budgets | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` |
| 2026-10-04 | [#1953](https://github.com/lightseekorg/tokenspeed/pull/1953) | merged | feat(drafter): multi-depth MTP under attention DP, layerwise PD and DSA k-row draft metadata | `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-04 | [#1956](https://github.com/lightseekorg/tokenspeed/pull/1956) | merged | feat(pp): MTP speculation on a pipeline prefill server | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/models/kimi_k3_nextn.py` |
| 2026-10-04 | [#1958](https://github.com/lightseekorg/tokenspeed/pull/1958) | merged | feat(logprobs): SGLang-dialect prompt (input) logprobs | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/logits_processor.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-10-04 | [#1978](https://github.com/lightseekorg/tokenspeed/pull/1978) | merged | feat(numerics): rl-bitwise reproduces the trainer's operation order; in-switch all-reduce | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_config.py`, `python/tokenspeed/runtime/layers/moe/topk.py` |
| 2026-10-04 | [#1976](https://github.com/lightseekorg/tokenspeed/pull/1976) | merged | feat(mla): head-TP, LM-head TP and TP-batch-invariant layouts for attention-DP decode | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-04 | [#1979](https://github.com/lightseekorg/tokenspeed/pull/1979) | merged | feat(qcp): query-context-parallel prefill | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-04 | [#1990](https://github.com/lightseekorg/tokenspeed/pull/1990) | merged | fix(ci): reconcile today's merges (unit tests, native libraries) | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/execution/runtime_states.py` |
| 2026-10-05 | [#1972](https://github.com/lightseekorg/tokenspeed/pull/1972) | merged | fix(test): restore loading dtype on failure and update V4.1 runtime tests | `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/model_loader/utils.py` |
| 2026-10-05 | [#1998](https://github.com/lightseekorg/tokenspeed/pull/1998) | merged | fix(epd): leave the receive pool out of the KV cache budget | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/utils.py`, `python/tokenspeed/runtime/layers/attention/registry.py` |
| 2026-10-05 | [#2002](https://github.com/lightseekorg/tokenspeed/pull/2002) | merged | test(amd-kernel): trim duplicate and low-value AMD kernel tests | `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` |
| 2026-10-06 | [#2030](https://github.com/lightseekorg/tokenspeed/pull/2030) | merged | feat(amd): support DeepSeek V4.1 Flash with Gluon Petit | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-07 | [#1940](https://github.com/lightseekorg/tokenspeed/pull/1940) | merged | perf(memory): reserve the startup residue, restore the tuning stack limit, drop the multimodal 0.9 clamp | `test/runtime/test_deepseek_v41_config.py`, `python/tokenspeed/runtime/configs/model_config.py`, `python/tokenspeed/runtime/layers/attention/utils.py` |
| 2026-10-08 | [#2004](https://github.com/lightseekorg/tokenspeed/pull/2004) | merged | refactor(kernel): remove top-level operator exports | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-10-08 | [#1732](https://github.com/lightseekorg/tokenspeed/pull/1732) | merged | refactor(kernel): clean up fp8 quant and linear ops | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-10 | [#2150](https://github.com/lightseekorg/tokenspeed/pull/2150) | merged | feat(scheduler,cache): snapshot-based retraction — suspend with an image, restore by copy, abort when nothing fits; pre-admission L3 prefetch | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/backends/base.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-10-10 | [#2167](https://github.com/lightseekorg/tokenspeed/pull/2167) | merged | ci(amd-kernel): Benchmark various DeepSeek V4.1 Flash kernels | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` |
| 2026-10-10 | [#2171](https://github.com/lightseekorg/tokenspeed/pull/2171) | merged | ci(amd-kernel): Benchmark DSv4.1 Flash drafter and Engram decode GEMMs | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` |
| 2026-10-10 | [#2170](https://github.com/lightseekorg/tokenspeed/pull/2170) | merged | refactor(parallelism): rename decode context parallel to KV parallelism (KVP); keep DCP for the decode compute | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-10-11 | [#2125](https://github.com/lightseekorg/tokenspeed/pull/2125) | merged | perf(dsv41): split KV tiles in gfx950 DSV4.1 selected attention for small grids | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` |
| 2026-10-11 | [#2189](https://github.com/lightseekorg/tokenspeed/pull/2189) | merged | ci(amd-kernel): Re-measure flagged kernel benchmarks before failing | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` |
| 2026-10-11 | [#2169](https://github.com/lightseekorg/tokenspeed/pull/2169) | merged | perf(amd): select DSv4.1 CSA2 index rows in one gfx950 kernel | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` |
| 2026-10-11 | [#2191](https://github.com/lightseekorg/tokenspeed/pull/2191) | merged | perf(amd): split and vectorize gfx1250 DSV4.1 indexer key loads | `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` |
| 2026-10-11 | [#2192](https://github.com/lightseekorg/tokenspeed/pull/2192) | merged | bench(amd): cover DSv4.1 Flash production shapes on gfx950 | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` |
| 2026-10-11 | [#2194](https://github.com/lightseekorg/tokenspeed/pull/2194) | merged | bench(kernel): benchmark grouped BF16 projections | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` |
| 2026-10-12 | [#2202](https://github.com/lightseekorg/tokenspeed/pull/2202) | merged | bench(kernel): benchmark FP8 activation quantization | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json` |
| 2026-10-12 | [#2196](https://github.com/lightseekorg/tokenspeed/pull/2196) | merged | perf(amd): move DSv4.1 mHC and FP8 activation quantization to Gluon | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-12 | [#2197](https://github.com/lightseekorg/tokenspeed/pull/2197) | merged | perf(amd): rewrite gfx950 DSv4.1 selected attention for decode | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` |
| 2026-10-12 | [#2204](https://github.com/lightseekorg/tokenspeed/pull/2204) | merged | bench(kernel): benchmark the mHC pre-norm layer input | `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` |
| 2026-10-12 | [#1857](https://github.com/lightseekorg/tokenspeed/pull/1857) | merged | perf(dsv41): fuse block maxima and bound candidate selection | `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-10-13 | [#2238](https://github.com/lightseekorg/tokenspeed/pull/2238) | merged | perf(runtime): gather a decode's input ids in place | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/input_buffer.py` |
| 2026-10-13 | [#1950](https://github.com/lightseekorg/tokenspeed/pull/1950) | merged | feat(cache): add sparse KV offloading with fixed GPU hot pools and cross-layer prefetch | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/offload.py` |
| 2026-10-13 | [#2284](https://github.com/lightseekorg/tokenspeed/pull/2284) | merged | test: improve Kimi-K3 P/D benchmarks and decode measurements | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-10-13 | [#2230](https://github.com/lightseekorg/tokenspeed/pull/2230) | merged | feat(cache): token-level prefix hits; state checkpoints at natural points on a two-slot table | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-10-13 | [#2278](https://github.com/lightseekorg/tokenspeed/pull/2278) | merged | kernel: remove unreferenced wrappers, kernels and helpers | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` |
| 2026-10-13 | [#2275](https://github.com/lightseekorg/tokenspeed/pull/2275) | merged | test: drop unused imports and placeholder-free f-strings | `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-14 | [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310) | merged | refactor: remove deepseek v4 attention state and dependent runtime paths | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-14 | [#2329](https://github.com/lightseekorg/tokenspeed/pull/2329) | merged | refactor(cache): fold cache-group retention and family into one attn_kind | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-10-14 | [#2287](https://github.com/lightseekorg/tokenspeed/pull/2287) | merged | test: enforce behavior-focused unit tests and clean up the suite | `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py`, `python/tokenspeed/runtime/models/kimi_k3.py` |
| 2026-10-15 | [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359) | merged | chore(dsv41): drop explicit reasoning parser for dsv41 | `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` |
| 2026-10-15 | [#2326](https://github.com/lightseekorg/tokenspeed/pull/2326) | merged | refactor(test): standardize tests with pytest | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_mega_moe.py` |
| 2026-10-15 | [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352) | merged | refactor: remove deepseek v4 runtime leftovers | `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-15 | [#2218](https://github.com/lightseekorg/tokenspeed/pull/2218) | merged | feat(logprobs): return top-k alternatives for prompt rows and prefill samples | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/layers/logits_processor.py` |
| 2026-10-15 | [#2079](https://github.com/lightseekorg/tokenspeed/pull/2079) | merged | perf(amd): speed up DeepSeek-V4.1-Flash on gfx1250 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` |
| 2026-10-15 | [#2381](https://github.com/lightseekorg/tokenspeed/pull/2381) | merged | fix(runtime): publish a finish checkpoint that matches its key under speculation | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/layers/attention/backends/state/checkpoint.py` |
| 2026-10-15 | [#2126](https://github.com/lightseekorg/tokenspeed/pull/2126) | merged | perf(dsv41): select DSV4.1 CSA2 candidate blocks in one gfx950 kernel | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` |
| 2026-10-17 | [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) | merged | ci: switch DeepSeek V4.1 Flash to the 1017 checkpoint | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-10-17 | [#2292](https://github.com/lightseekorg/tokenspeed/pull/2292) | merged | fix(fp8): restore cached MXFP8 scales for DSV41 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-17 | [#1687](https://github.com/lightseekorg/tokenspeed/pull/1687) | merged | perf(engram): Fuse input preparation and n-gram hashing | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-10-17 | [#1770](https://github.com/lightseekorg/tokenspeed/pull/1770) | merged | perf(moe): Optimize DeepSeek-V4/V4.1 routing and expert execution | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-17 | [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219) | merged | perf(dsv41): Fuse attention preprocessing and share Q quantization | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-10-17 | [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290) | merged | perf(dsv41): Optimize sparse indexer scoring and Top-K preparation | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` |
| 2026-10-17 | [#2377](https://github.com/lightseekorg/tokenspeed/pull/2377) | merged | perf(dsv41): Reuse indexer metadata across attention layers | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` |
| 2026-10-17 | [#2378](https://github.com/lightseekorg/tokenspeed/pull/2378) | merged | fix(dsv41): derive image routing masks from multimodal spans | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-10-18 | [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477) | merged | fix(dsv41): address the post-merge review of the DSV4.1 performance PRs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-10-18 | [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) | merged | test(dsv41): run the V4.1 runtime tests in the per-commit CI suite | `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-10-18 | [#2494](https://github.com/lightseekorg/tokenspeed/pull/2494) | merged | test(kernel): consolidate torch references under numerics/torch | `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py` |
| 2026-10-19 | [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480) | merged | perf(dsv41): apply various fusion optimizations | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` |
| 2026-10-19 | [#2511](https://github.com/lightseekorg/tokenspeed/pull/2511) | merged | fix(dsv41): post-process weights after the loader frame releases them | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-20 | [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512) | merged | fix(dspark): support dsv41 DSpark with TP1 attention and fused EP | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-10-20 | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274) | merged | feat(dsv41): context parallelism with QCP, KVP and DCP | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` |
| 2026-10-20 | [#2529](https://github.com/lightseekorg/tokenspeed/pull/2529) | merged | feat(numerics): plan batch-invariant kernels by capability | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-20 | [#2269](https://github.com/lightseekorg/tokenspeed/pull/2269) | merged | perf(amd): port recent gfx950 optimizations to gfx1250 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` |
| 2026-10-21 | [#2595](https://github.com/lightseekorg/tokenspeed/pull/2595) | merged | Fix(test): add timeout diagnostics for DSV4.1 registration | `tokenspeed-kernel/test/test_dsv41_registration.py` |
| 2026-10-21 | [#2483](https://github.com/lightseekorg/tokenspeed/pull/2483) | merged | feat(l3): make the global L3 cache asynchronous with a Host-only executor | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_engram.py`, `python/tokenspeed/runtime/layers/logits_processor.py` |
| 2026-10-22 | [#2491](https://github.com/lightseekorg/tokenspeed/pull/2491) | merged | perf(dsv41): speed up decode MoE experts and router on gfx950 | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-22 | [#2547](https://github.com/lightseekorg/tokenspeed/pull/2547) | merged | feat(spec): add EAGLE-4 speculative decoding | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-10-23 | [#2652](https://github.com/lightseekorg/tokenspeed/pull/2652) | merged | fix: align GDN benchmark and executor test checkpoint settings | `test/runtime/test_deepseek_v41_inputs.py`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/gdn.py` |
| 2026-10-24 | [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552) | merged | perf(dsv41): gather Engram embeddings from strided hash IDs | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-10-24 | [#1767](https://github.com/lightseekorg/tokenspeed/pull/1767) | merged | perf(mhc): Optimize prefill with MegaMHC and decode with fused all-reduce | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-24 | [#2554](https://github.com/lightseekorg/tokenspeed/pull/2554) | merged | perf(dspark): resolve proposals into the final token table | `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark_sampling.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-10-25 | [#2555](https://github.com/lightseekorg/tokenspeed/pull/2555) | merged | perf(dspark): build attention workspace in its final layout | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` |
| 2026-10-25 | [#2603](https://github.com/lightseekorg/tokenspeed/pull/2603) | merged | feat(engine): run every engine rank on the Rust control plane (RFC 0002) | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/entrypoints/engine.py` |
| 2026-10-25 | [#2557](https://github.com/lightseekorg/tokenspeed/pull/2557) | merged | perf(dsv41): fuse indexer RoPE and projection-weight scaling | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` |
| 2026-10-25 | [#2680](https://github.com/lightseekorg/tokenspeed/pull/2680) | merged | test(runtime): trim duplicated and low-value runtime-1gpu tests | `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-25 | [#2558](https://github.com/lightseekorg/tokenspeed/pull/2558) | merged | perf(dsv41): pack index queries directly into scorer layouts | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` |
| 2026-10-25 | [#2559](https://github.com/lightseekorg/tokenspeed/pull/2559) | merged | perf(dsv41): bound index lengths inside existing consumers | `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` |
| 2026-10-25 | [#2688](https://github.com/lightseekorg/tokenspeed/pull/2688) | merged | refactor(kernel): drop alignment hints already covered by do_not_specialize | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/triton.py` |
| 2026-10-26 | [#2713](https://github.com/lightseekorg/tokenspeed/pull/2713) | merged | perf(amd): speed up DeepSeek-V4.1 sparse attention on gfx1250 | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` |
| 2026-10-27 | [#2700](https://github.com/lightseekorg/tokenspeed/pull/2700) | merged | perf(dsv41): optimize gfx950 gluon DSV4.1 indexer | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` |
| 2026-10-27 | [#2733](https://github.com/lightseekorg/tokenspeed/pull/2733) | merged | test(dsv41): exit the registration subprocess after its checks | `tokenspeed-kernel/test/test_dsv41_registration.py` |
| 2026-10-27 | [#2608](https://github.com/lightseekorg/tokenspeed/pull/2608) | merged | fix(pd): honor explicit attention-DP rank pins | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-10-27 | [#2718](https://github.com/lightseekorg/tokenspeed/pull/2718) | merged | feat(engine): serve every role on SMG's direct lane and remove AsyncLLM | `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/cli/test_serve_smg_deepseek_v41.py`, `test/ci_system/test_deepseek_v41_pd_launcher.py` |
| 2026-10-27 | [#2741](https://github.com/lightseekorg/tokenspeed/pull/2741) | merged | fix(cache): resolve the PP and QCP KV cache logical-capacity issue | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` |
| 2026-10-27 | [#2743](https://github.com/lightseekorg/tokenspeed/pull/2743) | merged | ci(amd): organize architecture tests and scope MI350/MI450 coverage | `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`, `tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` |
| 2026-10-28 | [#2749](https://github.com/lightseekorg/tokenspeed/pull/2749) | merged | perf(mhc): stream large gfx950 post calls | `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` |
| 2026-10-29 | [#2785](https://github.com/lightseekorg/tokenspeed/pull/2785) | merged | deps: update Triton dependency to 3.9.10.post20261028 | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` |
| 2026-10-29 | [#2789](https://github.com/lightseekorg/tokenspeed/pull/2789) | merged | perf(amd): load paged KV through per-page buffer descriptors | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` |
| 2026-10-29 | [#2719](https://github.com/lightseekorg/tokenspeed/pull/2719) | merged | perf(amd): port gfx950 optimizations through 2026-10-26 to gfx1250 | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-30 | [#2832](https://github.com/lightseekorg/tokenspeed/pull/2832) | merged | feat(runtime): support weight discard with complete live updates | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`, `python/tokenspeed/runtime/models/base/causal_lm.py` |
| 2026-10-30 | [#2817](https://github.com/lightseekorg/tokenspeed/pull/2817) | merged | perf(dsv41): speed up gfx1250 decode sparse attention and Q/KV projection | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` |
| 2026-10-31 | [#2830](https://github.com/lightseekorg/tokenspeed/pull/2830) | merged | refactor(cache): let each cache recipe declare its prefix granularity | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-31 | [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) | merged | refactor: remove DeepSeek V4 support | `test/runtime/test_deepseek_v41_tokenizer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` |
| 2026-10-31 | [#2846](https://github.com/lightseekorg/tokenspeed/pull/2846) | merged | perf(amd): loop the DSv4.1 top-k select rank sort at runtime | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py` |
| 2026-10-31 | [#2843](https://github.com/lightseekorg/tokenspeed/pull/2843) | merged | cleanup(models): remove dead code from the model definitions | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-10-31 | [#2867](https://github.com/lightseekorg/tokenspeed/pull/2867) | merged | refactor(runtime): declare state instead of probing it with getattr | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-11-01 | [#2852](https://github.com/lightseekorg/tokenspeed/pull/2852) | merged | perf(dsv41): reduce Triton specialization and warmup gaps | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` |
| 2026-11-02 | [#2918](https://github.com/lightseekorg/tokenspeed/pull/2918) | merged | perf(dsv41): rotate the decode query tail in place, 8 heads per program | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-11-02 | [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686) | merged | feat(dsv41): support model-wide QCP and KVP/DCP for PD serving | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-04 | [#2984](https://github.com/lightseekorg/tokenspeed/pull/2984) | merged | perf(fp8): extend MXFP8 weight scales to Fp8LinearMethod | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-11-04 | [#2813](https://github.com/lightseekorg/tokenspeed/pull/2813) | merged | fix(kernel): defer missing CUDA package errors until use | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-11-04 | [#2964](https://github.com/lightseekorg/tokenspeed/pull/2964) | merged | perf(dsv41): batch native BF16 indexer scoring | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` |
| 2026-11-05 | [#2858](https://github.com/lightseekorg/tokenspeed/pull/2858) | merged | perf(dsv41): retile gfx1250 indexer scoring and mHC projection | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` |
| 2026-11-05 | [#3005](https://github.com/lightseekorg/tokenspeed/pull/3005) | merged | feat(kda): add cuDNN prefill and CUDA graph support | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-11-05 | [#3026](https://github.com/lightseekorg/tokenspeed/pull/3026) | merged | perf(execution): hoist input-fill list casts and cache sampling route | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/input_buffer.py`, `tokenspeed-scheduler/bindings/python_module.cpp` |
| 2026-11-05 | [#2996](https://github.com/lightseekorg/tokenspeed/pull/2996) | merged | perf(dsv41): group paged queries and prepare native scores once | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` |
| 2026-11-06 | [#3007](https://github.com/lightseekorg/tokenspeed/pull/3007) | merged | refactor(layers): table-driven rope scaling construction in get_rope | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-11-06 | [#3010](https://github.com/lightseekorg/tokenspeed/pull/3010) | merged | perf(dsv41): speed up the decode attention projections | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` |
| 2026-11-06 | [#3028](https://github.com/lightseekorg/tokenspeed/pull/3028) | merged | perf(moe): run the DSV4.1 shared expert inside the MegaMoE launch | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-06 | [#3067](https://github.com/lightseekorg/tokenspeed/pull/3067) | merged | perf(dsv41): gather Engram host rows straight into wkv's MXFP8 input | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-11-06 | [#3094](https://github.com/lightseekorg/tokenspeed/pull/3094) | merged | test(dsv41): give the mega-MoE stand-in a shared_expert_fused field | `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-06 | [#3075](https://github.com/lightseekorg/tokenspeed/pull/3075) | merged | perf(dsv41): clean only the live tiles of each indexer score row | `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-11-06 | [#3104](https://github.com/lightseekorg/tokenspeed/pull/3104) | merged | fix(runtime): separate input token bounds from output vocabulary | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/configs/model_config.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-11-06 | [#2662](https://github.com/lightseekorg/tokenspeed/pull/2662) | merged | feat(monokernel): opt-in decode monokernels on gfx950 for Qwen3.8-Flash-Next-Quark-MXFP4 | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py`, `python/tokenspeed/runtime/models/monokernel.py` |
| 2026-11-06 | [#3006](https://github.com/lightseekorg/tokenspeed/pull/3006) | merged | refactor(kernel): centralize optional-package probes in tokenspeed_kernel._optional | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` |
| 2026-11-07 | [#3102](https://github.com/lightseekorg/tokenspeed/pull/3102) | merged | perf: fuse V4.1 decode attention with FP8 output | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-07 | [#3126](https://github.com/lightseekorg/tokenspeed/pull/3126) | merged | perf(dsv41): batch prefill indexer requests into one call | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` |
| 2026-11-07 | [#3135](https://github.com/lightseekorg/tokenspeed/pull/3135) | merged | perf(dsv41): batch prefill attention requests into one call | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` |
| 2026-11-07 | [#3093](https://github.com/lightseekorg/tokenspeed/pull/3093) | merged | feat(rl): support rl | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` |
| 2026-11-07 | [#3149](https://github.com/lightseekorg/tokenspeed/pull/3149) | merged | fix(test): pass fused_decode_groups in the V4.1 batched-prefill tests | `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-08 | [#3122](https://github.com/lightseekorg/tokenspeed/pull/3122) | merged | perf(spec): shorten the dflash2 draft step and keep sampling vocab-sharded | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/logits_processor.py`, `python/tokenspeed/runtime/layers/sampled_vocab_shard.py` |
| 2026-11-08 | [#3139](https://github.com/lightseekorg/tokenspeed/pull/3139) | merged | perf(dsv41): fuse prefill attention FP8 output, DeepGEMM front GEMMs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-08 | [#3178](https://github.com/lightseekorg/tokenspeed/pull/3178) | merged | feat(model): mask DeepSeek V4.1 control tokens | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-09 | [#3168](https://github.com/lightseekorg/tokenspeed/pull/3168) | merged | feat(dev): reload edited forward code into a running engine | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` |
| 2026-11-09 | [#3202](https://github.com/lightseekorg/tokenspeed/pull/3202) | merged | test: match grouped FP8 projection hardware support | `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` |
| 2026-11-09 | [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209) | merged | ci: skip a model's tasks when a pull request changes only other models | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-11-10 | [#3230](https://github.com/lightseekorg/tokenspeed/pull/3230) | merged | fix(runtime): read HF metadata from the local cache in offline mode | `test/runtime/test_deepseek_v41_tokenizer.py`, `python/tokenspeed/runtime/utils/hf_transformers_utils.py` |
| 2026-11-10 | [#3241](https://github.com/lightseekorg/tokenspeed/pull/3241) | merged | ci: run every model task when a pull request changes a speculative-decoding model module | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-11-10 | [#3247](https://github.com/lightseekorg/tokenspeed/pull/3247) | merged | fix(dsv41): keep cache gather output offsets 64-bit | `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-11-10 | [#3252](https://github.com/lightseekorg/tokenspeed/pull/3252) | merged | fix(dsv41): compute the remaining cache and query copy offsets in int64 | `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-11-11 | [#3303](https://github.com/lightseekorg/tokenspeed/pull/3303) | merged | feat(dflash): support dflash for PD | `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-12 | [#3320](https://github.com/lightseekorg/tokenspeed/pull/3320) | merged | test: isolate DSV4.1 copy offsets and update index expectations | `tokenspeed-kernel/test/ops/test_attention_dsv41.py` |
| 2026-11-12 | [#3367](https://github.com/lightseekorg/tokenspeed/pull/3367) | merged | test(runtime): give the autotune executor doubles a serving stream | `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-11-13 | [#3371](https://github.com/lightseekorg/tokenspeed/pull/3371) | merged | feat(model): day 0 support for Inkling 2 Small | `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` |
| 2026-11-14 | [#3161](https://github.com/lightseekorg/tokenspeed/pull/3161) | merged | perf(dsv41): gather each packed Engram host row once on the BF16 path | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-11-14 | [#3405](https://github.com/lightseekorg/tokenspeed/pull/3405) | merged | build: upgrade FlashInfer to 0.7.4 | `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.patch`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/trtllm_moe.py` |
| 2026-11-14 | [#3407](https://github.com/lightseekorg/tokenspeed/pull/3407) | merged | fix(runtime): release persistent buffers during memory-saver sleep | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/registry.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-11-14 | [#3165](https://github.com/lightseekorg/tokenspeed/pull/3165) | merged | perf(dsv41): keep shared Engram host tables in 2 MiB-page host-NUMA memory | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-15 | [#3361](https://github.com/lightseekorg/tokenspeed/pull/3361) | merged | fix(scheduler): identify slot state by request admission | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/backends/base.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-11-15 | [#3184](https://github.com/lightseekorg/tokenspeed/pull/3184) | merged | feat(k3.1): mxfp4 DSA index keys and a faster top-k on gfx950 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` |
| 2026-11-15 | [#3455](https://github.com/lightseekorg/tokenspeed/pull/3455) | merged | fix(kernel): break Hopper KV cache import cycle | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` |
| 2026-11-16 | [#3452](https://github.com/lightseekorg/tokenspeed/pull/3452) | merged | build(deps): upgrade tokenspeed-deepgemm to 2.8.2 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-11-16 | [#3386](https://github.com/lightseekorg/tokenspeed/pull/3386) | merged | fix(dsv41): reduce prefill indexer workspace on Hopper | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-16 | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216) | merged | perf(dsv41): add adaptive DSpark verification | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-11-16 | [#3492](https://github.com/lightseekorg/tokenspeed/pull/3492) | merged | fix(dsv41): guard ordinary DP/EP layouts and add collective CI coverage | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-16 | [#3362](https://github.com/lightseekorg/tokenspeed/pull/3362) | merged | feat(pd): decode-extra-slots | `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py`, `python/tokenspeed/runtime/layers/attention/configs/base.py` |
| 2026-11-16 | [#3508](https://github.com/lightseekorg/tokenspeed/pull/3508) | merged | fix(dsv41): keep the native indexer on every Blackwell part | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` |
| 2026-11-16 | [#3504](https://github.com/lightseekorg/tokenspeed/pull/3504) | merged | perf(dsv41): exact decode indexer fast paths | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py` |
| 2026-11-17 | [#3479](https://github.com/lightseekorg/tokenspeed/pull/3479) | merged | feat(dspark): support sampled adaptive verification | `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_packed_attention.py` |
| 2026-11-17 | [#3516](https://github.com/lightseekorg/tokenspeed/pull/3516) | merged | feat(dspark): select decode graphs per attention-DP rank | `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `docs/guides/dsv41-adaptive-dspark.md`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-11-18 | [#3539](https://github.com/lightseekorg/tokenspeed/pull/3539) | merged | feat(dspark): support grammar and logprobs in adaptive verify | `test/runtime/test_deepseek_v41_dspark.py`, `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-11-19 | [#3630](https://github.com/lightseekorg/tokenspeed/pull/3630) | merged | test(runtime): give synthetic cache fixtures the memory saver adapter | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-11-19 | [#3626](https://github.com/lightseekorg/tokenspeed/pull/3626) | merged | feat(dwdp): share MXFP4 SiTU expert weights across prefill ranks | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/moe/expert.py` |
| 2026-11-19 | [#3575](https://github.com/lightseekorg/tokenspeed/pull/3575) | merged | feat(qwen4-exp): use per-tensor FP8 for online PLE quantization | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-11-19 | [#3638](https://github.com/lightseekorg/tokenspeed/pull/3638) | merged | fix: prepare Iris all-reduce before short prefills | `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`, `python/tokenspeed/runtime/distributed/comm_ops.py`, `python/tokenspeed/runtime/distributed/mapping.py` |
| 2026-11-19 | [#3618](https://github.com/lightseekorg/tokenspeed/pull/3618) | merged | refactor(npu): rework Ascend attention metadata, Prefill workspaces and MoE execution contracts | `test/runtime/test_deepseek_v41_packed_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-11-20 | [#3381](https://github.com/lightseekorg/tokenspeed/pull/3381) | merged | perf(ple): optimize rank-local host gather and verify state writes | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/ple_lookup.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` |
| 2026-11-21 | [#3682](https://github.com/lightseekorg/tokenspeed/pull/3682) | merged | feat(model): day 0 support for Inkling 2 Mini | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/inkling2_monokernel.py`, `python/tokenspeed/runtime/models/inkling2.py` |
| 2026-11-22 | [#3706](https://github.com/lightseekorg/tokenspeed/pull/3706) | merged | fix(ci): avoid unused multicast setup in MegaMoE graph UT | `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` |
| 2026-11-24 | [#3755](https://github.com/lightseekorg/tokenspeed/pull/3755) | merged | perf(k3.1): fuse and speed up the c1 decode's small DSA and KDA kernels on gfx950 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` |
| 2026-11-26 | [#3656](https://github.com/lightseekorg/tokenspeed/pull/3656) | merged | feat(qwen4-exp): support configurable PLE table layouts and NUMA-aware host allocation | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/ple_shared_table.py`, `python/tokenspeed/runtime/layers/ple_lookup.py` |
| 2026-11-26 | [#3667](https://github.com/lightseekorg/tokenspeed/pull/3667) | merged | feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_packed_attention.py` |
| 2026-11-27 | [#3810](https://github.com/lightseekorg/tokenspeed/pull/3810) | merged | feat(model-loader): add Run:ai Model Streamer support for local and object-store safetensors | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-11-28 | [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908) | merged | test(amd): trim low-value AMD kernel tests | `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` |
| 2026-11-29 | [#3856](https://github.com/lightseekorg/tokenspeed/pull/3856) | merged | feat(plugins): add post-model-init startup hooks | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/model_loader/loader.py`, `python/tokenspeed/runtime/execution/weight_loader.py` |
| 2026-11-29 | [#3949](https://github.com/lightseekorg/tokenspeed/pull/3949) | merged | test(kernel): unify duplicated torch references under numerics/torch | `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` |
| 2026-11-30 | [#3989](https://github.com/lightseekorg/tokenspeed/pull/3989) | merged | feat: add opt-in full-vocabulary binary output | `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/model_executor.py` |
| 2026-11-30 | [#3939](https://github.com/lightseekorg/tokenspeed/pull/3939) | merged | refactor(plugins): unify registration with lazy implementation references | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py` |
| 2026-11-30 | [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986) | merged | refactor(cache): use int64 token write slots across backends | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-30 | [#3591](https://github.com/lightseekorg/tokenspeed/pull/3591) | merged | perf(graph): reduce CUDA graph memory across DeepSeek V4.1 capture buckets | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-30 | [#3969](https://github.com/lightseekorg/tokenspeed/pull/3969) | merged | perf(dsv41): add opt-in BF16 head reduction for the Blackwell MQA indexer | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-11-30 | [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892) | merged | feat(dsv41): read Engram shards directly over NVLink within and across engines | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-01 | [#3599](https://github.com/lightseekorg/tokenspeed/pull/3599) | merged | perf(graph): enable DeepSeek V4.1 CED prefill graph replay under attention DP | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-01 | [#3642](https://github.com/lightseekorg/tokenspeed/pull/3642) | merged | perf(attention): keep DeepSeek V4.1 mixed-batch outputs in FP8 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-02 | [#3980](https://github.com/lightseekorg/tokenspeed/pull/3980) | merged | perf(k3.1): faster DSA prefill top-k and MXFP4 MoE prefill stage 1 on gfx950 | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/models/glm5.py` |
| 2026-12-02 | [#3821](https://github.com/lightseekorg/tokenspeed/pull/3821) | merged | feat(kda): index retained decode records by execution slot | `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/layers/attention/backends/state/kda.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kda.py` |
| 2026-12-02 | [#3872](https://github.com/lightseekorg/tokenspeed/pull/3872) | merged | perf(attention): capture DeepSeek V4.1 prefill projections and KV writes | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py` |
| 2026-12-02 | [#3917](https://github.com/lightseekorg/tokenspeed/pull/3917) | merged | perf(dsv41,kernel): eliminate serving-time Triton JIT specializations and warmup gaps | `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` |
| 2026-12-03 | [#3922](https://github.com/lightseekorg/tokenspeed/pull/3922) | merged | perf(v41,cache): eliminate layerwise L2 transfer, compressor, and MegaMHC serving JITs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-03 | [#3891](https://github.com/lightseekorg/tokenspeed/pull/3891) | merged | perf(dsv41): declare layer_accesses_wait_for_load on DeepseekV41CachePool | `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-03 | [#3877](https://github.com/lightseekorg/tokenspeed/pull/3877) | merged | perf(engram): canonicalize host MXFP8 table in place to skip per-step requantization | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-12-03 | [#3912](https://github.com/lightseekorg/tokenspeed/pull/3912) | merged | feat(moe): support online EPLB for DeepSeek V4.1 and DSpark | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-03 | [#4081](https://github.com/lightseekorg/tokenspeed/pull/4081) | merged | perf(deepseek-v41): fuse decode mHC boundaries with packed CuTe | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-12-04 | [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094) | merged | perf(gfx950): faster GLM-5.3 DSA decode attention and MLA prologue | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py` |
| 2026-12-04 | [#3844](https://github.com/lightseekorg/tokenspeed/pull/3844) | merged | fix(l2): fence pending L2 transfer streams before MegaMoE forwards | `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`, `python/tokenspeed/runtime/cache/l2/executor.py` |
| 2026-12-04 | [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) | merged | refactor(kernel): remove the legacy dsv4 attention package | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` |
| 2026-12-04 | [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224) | merged | perf(dsv41): keep gfx950 decode collectives on Iris | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` |
| 2026-12-05 | [#4226](https://github.com/lightseekorg/tokenspeed/pull/4226) | merged | perf(dsv41): size gfx950 Gluon index logits tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` |
| 2026-12-05 | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) | merged | feat(dsv41): gfx950 decode monokernel for DeepSeek V4.1's FFN half | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-06 | [#3898](https://github.com/lightseekorg/tokenspeed/pull/3898) | merged | perf(dspark): fuse sampled DSpark Markov softmax, renorm, scatter, and sampling | `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark_sampling.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-12-06 | [#3924](https://github.com/lightseekorg/tokenspeed/pull/3924) | merged | perf(v41,dspark): enable fixed-width sampled Markov drafting on Sonic backend | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `docs/guides/dsv41-adaptive-dspark.md` |
| 2026-12-06 | [#3900](https://github.com/lightseekorg/tokenspeed/pull/3900) | merged | feat: support Sonic DP-local graphs and device adaptive budget selection | `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `tokenspeed-kernel/test/test_dsv41_verify_layout.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/guides/dsv41-adaptive-dspark.md`, `docs/recipes/deepseek-v4-1-flash.md`, `docs/design/deepseek-v41-context-parallelism.md` |
| 2026-12-06 | [#3923](https://github.com/lightseekorg/tokenspeed/pull/3923) | merged | perf(dsv41): enable decode PDL, fuse final mHC norm, and scatter blacklist | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` |
| 2026-12-06 | [#4280](https://github.com/lightseekorg/tokenspeed/pull/4280) | merged | perf(gfx950): extend absorbing MLA prologue and FP8 value projection to prefill | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` |
| 2026-12-07 | [#4268](https://github.com/lightseekorg/tokenspeed/pull/4268) | merged | perf(dsv41): keep gfx950 all-reduces on Iris | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/deepseek-v4-1-flash.md` |
| 2026-12-07 | [#4308](https://github.com/lightseekorg/tokenspeed/pull/4308) | merged | test(dsv41): release captured graphs before the Iris greedy test's teardown | `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` |
| 2026-12-07 | [#3826](https://github.com/lightseekorg/tokenspeed/pull/3826) | merged | fix(runtime): manage breakable graph storage across memory release | `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_fused_decode.py` |
| 2026-12-07 | [#4071](https://github.com/lightseekorg/tokenspeed/pull/4071) | merged | perf(amd): size Gluon Petit's per-rank token capacity from the server | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-12-07 | [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334) | merged | ci: run multi-process runtime tests one at a time | `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py`, `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py`, `test/runtime/test_deepseek_v41_dp_collectives.py` |

## 逐 PR diff 审计卡

### PR #1549 - feat(model): support basic deepseek v4.1 flash

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1549
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` 等 29 个文件；关联提交 `eaa58e30be06`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 87 个文件，+18837/-99，可读 patch 19915 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0 (1645 lines); hunks: -0,0 +1,1645; symbols: v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod, apply，涉及 `v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0 (1413 lines); hunks: -0,0 +1,1413; symbols: V41CompressorPlan, allocate, window, V41Metadata，涉及 `V41CompressorPlan, allocate, window`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0 (892 lines); hunks: -0,0 +1,892; symbols: is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers, EngramLayout，涉及 `is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers`；`test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding，涉及 `base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0 (1645 lines); hunks: -0,0 +1,1645; symbols: v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod, apply
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0 (1413 lines); hunks: -0,0 +1,1413; symbols: V41CompressorPlan, allocate, window, V41Metadata
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0 (892 lines); hunks: -0,0 +1,892; symbols: is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers, EngramLayout
  - `test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` added +353/-0 (353 lines); hunks: -0,0 +1,353; symbols: _quantized_kv, _WindowAttention, __init__, query_metadata
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -0,0 +1,1645 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -0,0 +1,1413 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -0,0 +1,892 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` added +353/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` added +280/-0; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` added +126/-0
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0
- 验证与风险: diff 自带测试面 `test/cli/test_logprefix.py`, `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_cache_pd_shutdown.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1552 - feat(model): support basic deepseek v4.1 flash for amd

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1552
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py` 等 7 个文件；关联提交 `df3fe8aefef7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+61/-21，可读 patch 228 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1 (7 lines); hunks: -34,6 +34,7; -95,11 +96,14 @@ def forward_v41(; symbols: forward_v41, _main_input, _main_kv，涉及 `forward_v41, _main_input, _main_kv`；`test/runtime/run_deepseek_v41_eval.py` modified +8/-3 (11 lines); hunks: -21,8 +21,9; -131,6 +132,8 @@ def main():; symbols: main，涉及 `main`；`test/runtime/test_deepseek_v41_eval.py` modified +8/-0 (8 lines); hunks: -258,6 +258,10 @@ def main_env(tmp_path, report, monkeypatch):; -347,6 +351,10 @@ def test_full_eval_writes_result_only_after_completion(; symbols: main_env, test_full_eval_writes_result_only_after_completion，涉及 `main_env, test_full_eval_writes_result_only_after_completion`；`test/runtime/test_deepseek_v41_config.py` modified +3/-2 (5 lines); hunks: -213,6 +213,7 @@ def test_registry_and_wrapper_roundtrip(config_dir, tmp_path):; -343,7 +344,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend，涉及 `test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1 (7 lines); hunks: -34,6 +34,7; -95,11 +96,14 @@ def forward_v41(; symbols: forward_v41, _main_input, _main_kv
  - `test/runtime/run_deepseek_v41_eval.py` modified +8/-3 (11 lines); hunks: -21,8 +21,9; -131,6 +132,8 @@ def main():; symbols: main
  - `test/runtime/test_deepseek_v41_eval.py` modified +8/-0 (8 lines); hunks: -258,6 +258,10 @@ def main_env(tmp_path, report, monkeypatch):; -347,6 +351,10 @@ def test_full_eval_writes_result_only_after_completion(; symbols: main_env, test_full_eval_writes_result_only_after_completion
  - `test/runtime/test_deepseek_v41_config.py` modified +3/-2 (5 lines); hunks: -213,6 +213,7 @@ def test_registry_and_wrapper_roundtrip(config_dir, tmp_path):; -343,7 +344,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend
  - `test/runtime/test_deepseek_v41_cache.py` modified +3/-1 (4 lines); hunks: -892,6 +892,7 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; -901,7 +902,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_recipe_exact_geometry_capacity_and_dispatch, test_owner_topology_and_reject_invalid_recipes
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -34,6 +34,7 @@
+from tokenspeed_kernel.ops.attention.dsv41 import rope_inplace
@@ -95,11 +96,14 @@ def forward_v41(
+        swa_rope_cache,
+        if swa_rope_cache is not None:
+            swa = rope_inplace(swa.clone(), positions, swa_rope_cache, None)
@@ -221,7 +225,8 @@ def _main_input(self, captured):
diff -- test/runtime/run_deepseek_v41_eval.py
@@ -21,8 +21,9 @@
-All paths/ports/time limits, --execution-mode eager|graph, --batch-size,
+All paths/ports/time limits, --execution-mode eager|graph, --moe-backend,
+--reasoning-parser, --batch-size, --max-total-tokens, --max-model-len and
+--chunked-prefill-size are explicit;
@@ -131,6 +132,8 @@ def main():
+    parser.add_argument("--moe-backend", required=True)
diff -- test/runtime/test_deepseek_v41_eval.py
@@ -258,6 +258,10 @@ def main_env(tmp_path, report, monkeypatch):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1
  - tests: `test/runtime/run_deepseek_v41_eval.py` modified +8/-3; `test/runtime/test_deepseek_v41_eval.py` modified +8/-0; `test/runtime/test_deepseek_v41_config.py` modified +3/-2; `test/runtime/test_deepseek_v41_cache.py` modified +3/-1; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- 验证与风险: diff 自带测试面 `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1565 - feat: enable pcg for DeepSeek V4.1 Flash

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1565
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py` 等 7 个文件；关联提交 `fcbfd6467d89`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+328/-27，可读 patch 531 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0 (12 lines); hunks: -68,6 +68,11; -707,13 +712,20 @@ def _kernel_attn_sink(self):; symbols: _kernel_attn_sink, forward，涉及 `_kernel_attn_sink, forward`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -149,8 +149,8 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__，涉及 `V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__`；`test/runtime/test_deepseek_v41_model.py` modified +119/-3 (122 lines); hunks: -774,8 +774,8 @@ def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):; -840,14 +840,130 @@ def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, t...; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager，涉及 `test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager`；`python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15 (95 lines); hunks: -34,6 +34,7; -44,6 +45,9; symbols: _dspark_decode_position_plan, __init__, _bonus_tokens_from_output, capture_prefill_graph，涉及 `_dspark_decode_position_plan, __init__, _bonus_tokens_from_output`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0 (12 lines); hunks: -68,6 +68,11; -707,13 +712,20 @@ def _kernel_attn_sink(self):; symbols: _kernel_attn_sink, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -149,8 +149,8 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +119/-3 (122 lines); hunks: -774,8 +774,8 @@ def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):; -840,14 +840,130 @@ def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, t...; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15 (95 lines); hunks: -34,6 +34,7; -44,6 +45,9; symbols: _dspark_decode_position_plan, __init__, _bonus_tokens_from_output, capture_prefill_graph
  - `test/runtime/test_deepseek_v41_dspark.py` modified +68/-0 (68 lines); hunks: -260,6 +260,7 @@ def test_window_attention_matches_dense_reference():; -304,6 +305,7 @@ def test_draft_forward_graph_and_context_seeding(monkeypatch):; symbols: test_window_attention_matches_dense_reference, test_draft_forward_graph_and_context_seeding, forward, _assert_prefill_graph_matches_eager
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -68,6 +68,11 @@
+from tokenspeed.runtime.execution.breakable_cuda_graph import (
+    break_point,
+    current_forward_ctx,
+    slice_to_real_tokens,
+)
@@ -707,13 +712,20 @@ def _kernel_attn_sink(self):
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -149,8 +149,8 @@ class V41SWAQueryPlan:
-    # Arbitrary-chunk/mixed prefill still needs host-side dependency checks.
-    cuda_graph_support = CudaGraphSupport(decode_graph=True, prefill_graph=False)
+    # Breakable prefill keeps attention and its host-side checks eager.
+    cuda_graph_support = CudaGraphSupport(decode_graph=True, prefill_graph=True)
diff -- test/runtime/test_deepseek_v41_model.py
@@ -774,8 +774,8 @@ def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):
-@pytest.mark.parametrize("capture_decode", [False, True])
-def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, tmp_path, capture_decode):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2; `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +119/-3; `test/runtime/test_deepseek_v41_dspark.py` modified +68/-0; `test/runtime/test_deepseek_v41_cache.py` modified +1/-1; `test/runtime/test_deepseek_v41_config.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1567 - feat(dsv41): support vision inputs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1567
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/cli/test_serve_smg_deepseek_v41.py` 等 8 个文件；关联提交 `cb05b7cf2574`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+811/-276，可读 patch 1658 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0 (300 lines); hunks: -0,0 +1,300; symbols: get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed, __init__，涉及 `get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26 (198 lines); hunks: -18,7 +18,7; -64,6 +64,7; symbols: __init__, _select_experts，涉及 `__init__, _select_experts`；`python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14 (67 lines); hunks: -18,7 +18,7; -64,13 +64,55 @@ def ngram_context_len(self):; symbols: ngram_context_len, DeepseekV41VisionConfig, __init__, DeepseekV41Config，涉及 `ngram_context_len, DeepseekV41VisionConfig, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7 (23 lines); hunks: -278,8 +278,8 @@ def forward_backbone(; -289,20 +289,29 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, __init__, resolve_model，涉及 `forward_backbone, DeepseekV41ForCausalLMDSpark, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0 (300 lines); hunks: -0,0 +1,300; symbols: get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26 (198 lines); hunks: -18,7 +18,7; -64,6 +64,7; symbols: __init__, _select_experts
  - `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14 (67 lines); hunks: -18,7 +18,7; -64,13 +64,55 @@ def ngram_context_len(self):; symbols: ngram_context_len, DeepseekV41VisionConfig, __init__, DeepseekV41Config
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7 (23 lines); hunks: -278,8 +278,8 @@ def forward_backbone(; -289,20 +289,29 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, __init__, resolve_model
  - `test/cli/test_serve_smg_deepseek_v41.py` modified +88/-82 (170 lines); hunks: -77,8 +77,9 @@ def GetModelInfo(self, request, context):; -91,6 +92,7 @@ def GetLoads(self, request, context):; symbols: GetModelInfo, HealthCheck, GetLoads, Generate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_vision.py
@@ -0,0 +1,300 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -18,7 +18,7 @@
-"""V4.1 full-prompt backbone: FlatKV attention and single-pass hyperconnections.
+"""V4.1 multimodal model with FlatKV attention and single-pass hyperconnections.
@@ -64,6 +64,7 @@
+from tokenspeed.runtime.configs.deepseek_v41_config import DeepseekV41Config
@@ -87,6 +88,7 @@
+from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
diff -- python/tokenspeed/runtime/configs/deepseek_v41_config.py
@@ -18,7 +18,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7
  - tests: `test/cli/test_serve_smg_deepseek_v41.py` modified +88/-82; `test/runtime/test_deepseek_v41_model.py` modified +112/-8; `test/runtime/test_deepseek_v41_config.py` modified +49/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +5/-2
- 验证与风险: diff 自带测试面 `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1556 - kernel(refactor): clean up thirdparty kernels part 2

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1556
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；关联提交 `08d11a155d18`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 58 个文件，+1093/-1442，可读 patch 3453 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +252/-7 (259 lines); hunks: -20,19 +20,31; -41,8 +53,8; symbols: _prefill_topk, _trtllm_decode_topk, _decode_topk, _register，涉及 `_prefill_topk, _trtllm_decode_topk, _decode_topk`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +71/-26 (97 lines); hunks: -20,8 +20,16; -39,34 +47,29; symbols: _warmup_deep_gemm_fp8_linears, _warmup_m_values, _warmup_fp8_gemm_nt，涉及 `_warmup_deep_gemm_fp8_linears, _warmup_m_values, _warmup_fp8_gemm_nt`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +28/-17 (45 lines); hunks: -23,7 +23,10; -37,30 +40,40; symbols: is_native_indexer_available, _warmup_indexer, _api, _paged_scores，涉及 `is_native_indexer_available, _warmup_indexer, _api`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +16/-11 (27 lines); hunks: -22,26 +22,31。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +252/-7 (259 lines); hunks: -20,19 +20,31; -41,8 +53,8; symbols: _prefill_topk, _trtllm_decode_topk, _decode_topk, _register
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +71/-26 (97 lines); hunks: -20,8 +20,16; -39,34 +47,29; symbols: _warmup_deep_gemm_fp8_linears, _warmup_m_values, _warmup_fp8_gemm_nt
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +28/-17 (45 lines); hunks: -23,7 +23,10; -37,30 +40,40; symbols: is_native_indexer_available, _warmup_indexer, _api, _paged_scores
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +16/-11 (27 lines); hunks: -22,26 +22,31
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +11/-3 (14 lines); hunks: -24,6 +24,7; -115,9 +116,16 @@ def _resolve_prefill_tile_max_seqlen_k(; symbols: _resolve_prefill_tile_max_seqlen_k, _deep_gemm_paged_mqa_plan
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py
@@ -20,19 +20,31 @@
+import logging
+from math import ceil
+    prepare_cuda_toolkit_env,
-_IS_NVIDIA = current_platform().is_nvidia
+_IS_HOPPER_PLUS = current_platform().is_hopper_plus
+logger = logging.getLogger(__name__)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py
@@ -20,8 +20,16 @@
+import logging
-from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, pdl_enabled
+from tokenspeed_kernel.platform import (
+    ArchVersion,
+    CapabilityRequirement,
+    current_platform,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -23,7 +23,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +252/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +71/-26; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +28/-17; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +16/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +11/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1498 - feat(dcp): Add DeepSeek V4 decode context parallelism

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1498
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `9fb644168384`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 61 个文件，+4232/-575，可读 patch 7317 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +245/-84 (329 lines); hunks: -21,6 +21,7; -73,6 +74,7; symbols: _v4_backend, _contract_pool, _bind_cache_groups, _extend_kwargs，涉及 `_v4_backend, _contract_pool, _bind_cache_groups`；`test/runtime/test_deepseek_v41_cache.py` modified +5/-1 (6 lines); hunks: -797,7 +797,11 @@ def test_packed_config_and_recipe_capacity(verify_width, ov...; symbols: test_packed_config_and_recipe_capacity，涉及 `test_packed_config_and_recipe_capacity`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104 (480 lines); hunks: -7,9 +7,16; -24,6 +31,7; symbols: _refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract, _init_cache_group_latches，涉及 `_refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract`；`python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19 (199 lines); hunks: -7,9 +7,16; -21,19 +28,26; symbols: _compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables，涉及 `_compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +245/-84 (329 lines); hunks: -21,6 +21,7; -73,6 +74,7; symbols: _v4_backend, _contract_pool, _bind_cache_groups, _extend_kwargs
  - `test/runtime/test_deepseek_v41_cache.py` modified +5/-1 (6 lines); hunks: -797,7 +797,11 @@ def test_packed_config_and_recipe_capacity(verify_width, ov...; symbols: test_packed_config_and_recipe_capacity
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104 (480 lines); hunks: -7,9 +7,16; -24,6 +31,7; symbols: _refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract, _init_cache_group_latches
  - `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19 (199 lines); hunks: -7,9 +7,16; -21,19 +28,26; symbols: _compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables
  - `python/tokenspeed/runtime/layers/attention/kv_cache/virtual_blocks.py` added +108/-0 (108 lines); hunks: -0,0 +1,108; symbols: local_pages, local_pages_by_group
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -21,6 +21,7 @@
+from tokenspeed_kernel.ops.attention.dsv4 import dsv4_padded_heads
@@ -73,6 +74,7 @@
+    V4_INDEXER_KV_GROUP_ID,
@@ -97,6 +99,7 @@
+    v4_indexer_kv_spec,
@@ -196,9 +199,41 @@ def _v4_backend(flat: SimpleNamespace) -> DeepseekV4AttentionBackend:
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -797,7 +797,11 @@ def test_packed_config_and_recipe_capacity(verify_width, overlap_depth):
-        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1, dp_size=2)),
+        mapping=SimpleNamespace(
+            attn=SimpleNamespace(
+                tp_size=1, dp_size=2, dcp_size=1, dcp_rank=0, dcp_group=(0,)
+            )
+        ),
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py
@@ -7,9 +7,16 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +245/-84; `test/runtime/test_deepseek_v41_cache.py` modified +5/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/virtual_blocks.py` added +108/-0; `python/tokenspeed/runtime/layers/attention/dcp/comm.py` added +85/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +32/-8; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +21/-14
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1571 - chore: replace deprecated collective APIs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1571
- 状态/时间: merged / 2026-09-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；关联提交 `c7c20a95ea3e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 27 个文件，+71/-71，可读 patch 566 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +3/-3 (6 lines); hunks: -107,7 +107,7 @@ def gather(output, tensor, group):; -286,8 +286,8 @@ def run():; symbols: gather, run，涉及 `gather, run`；`test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -2054,7 +2054,7 @@ def fake_all_gather(output, input_, group):; -2091,7 +2091,7 @@ def test_dspark_single_rank_argmax_bypasses_collective_wor...; symbols: fake_all_gather, test_dspark_single_rank_argmax_bypasses_collective_workspaces，涉及 `fake_all_gather, test_dspark_single_rank_argmax_bypasses_collective_workspaces`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +1/-1 (2 lines); hunks: -818,7 +818,7 @@ def _index_gather_heads(q, weights, process_group):; symbols: _index_gather_heads，涉及 `_index_gather_heads`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +3/-3 (6 lines); hunks: -107,7 +107,7 @@ def gather(output, tensor, group):; -286,8 +286,8 @@ def run():; symbols: gather, run
  - `test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -2054,7 +2054,7 @@ def fake_all_gather(output, input_, group):; -2091,7 +2091,7 @@ def test_dspark_single_rank_argmax_bypasses_collective_wor...; symbols: fake_all_gather, test_dspark_single_rank_argmax_bypasses_collective_workspaces
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +1/-1 (2 lines); hunks: -818,7 +818,7 @@ def _index_gather_heads(q, weights, process_group):; symbols: _index_gather_heads
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py
@@ -107,7 +107,7 @@ def gather(output, tensor, group):
-        torch.distributed, "all_gather_into_tensor", side_effect=gather
+        torch.distributed, "all_gather_single", side_effect=gather
@@ -286,8 +286,8 @@ def run():
-                "all_gather_into_tensor",
-                wraps=torch.distributed.all_gather_into_tensor,
+                "all_gather_single",
diff -- test/runtime/test_deepseek_v4_config.py
@@ -2054,7 +2054,7 @@ def fake_all_gather(output, input_, group):
-            "tokenspeed.runtime.models.deepseek_v4_dspark_ops.heads.all_gather_into_tensor",
+            "tokenspeed.runtime.models.deepseek_v4_dspark_ops.heads.all_gather_single",
@@ -2091,7 +2091,7 @@ def test_dspark_single_rank_argmax_bypasses_collective_workspaces(self):
-            "tokenspeed.runtime.models.deepseek_v4_dspark_ops.heads.all_gather_into_tensor"
+            "tokenspeed.runtime.models.deepseek_v4_dspark_ops.heads.all_gather_single"
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -818,7 +818,7 @@ def _index_gather_heads(q, weights, process_group):
-    torch.distributed.all_gather_into_tensor(gathered, packed, group=process_group)
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +3/-3; `test/runtime/test_deepseek_v4_config.py` modified +2/-2
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1580 - ci(dsv41): add deepseek v4.1 flash eval

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1580
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `688bbb04f5b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+189/-56，可读 patch 359 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-9 (11 lines); hunks: -1075,15 +1075,8 @@ def _compressor_pool(; symbols: _compressor_pool，涉及 `_compressor_pool`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-0 (8 lines); hunks: -730,6 +730,14 @@ def test_compressor_fused_norm_preserves_pooled_bf16_bounda...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary，涉及 `test_compressor_fused_norm_preserves_pooled_bf16_boundary`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-9 (11 lines); hunks: -1075,15 +1075,8 @@ def _compressor_pool(; symbols: _compressor_pool
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-0 (8 lines); hunks: -730,6 +730,14 @@ def test_compressor_fused_norm_preserves_pooled_bf16_bounda...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -1075,15 +1075,8 @@ def _compressor_pool(
-    # Preserve separate FP32 products/addition before the caller's BF16 cast.
-    pooled = tl.inline_asm_elementwise(
-        "{ .reg .f32 a, b; mul.rn.f32 a, $1, $2; mul.rn.f32 b, $3, $4; add.rn.f32 $0, a, b; }",
-        constraints="=f,f,f,f,f",
-        args=[old_content, old_weight, current, new_weight],
-        dtype=tl.float32,
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -730,6 +730,14 @@ def test_compressor_fused_norm_preserves_pooled_bf16_boundary(device):
+    maximum = torch.maximum(scores[previous], scores)
+    old_exp = torch.exp(scores[previous] - maximum)
+    new_exp = torch.exp(scores - maximum)
+    expected_raw = (content[previous] * old_exp + content * new_exp) / (
+        old_exp + new_exp
+    )
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-9
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/deepseek-v4.1-flash-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1594 - feat(v41): SWA bounded replay and CED decoder narrowing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1594
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` 等 11 个文件；关联提交 `4986d149784c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+1508/-290，可读 patch 3246 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57 (353 lines); hunks: -29,10 +29,17; -108,6 +115,52 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillSpan, V41RowPlan, V41DecoderView，涉及 `V41Metadata, V41PrefillSpan, V41RowPlan`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19 (144 lines); hunks: -37,9 +37,14; -51,6 +56,7; symbols: _kernel_attn_sink, forward, __init__，涉及 `_kernel_attn_sink, forward, __init__`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -22,8 +22,12; -168,6 +172,21 @@ def add(; symbols: add，涉及 `add`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -47,7 +47,10; -910,13 +913,17 @@ def init_forward_metadata(; symbols: init_forward_metadata，涉及 `init_forward_metadata`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57 (353 lines); hunks: -29,10 +29,17; -108,6 +115,52 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillSpan, V41RowPlan, V41DecoderView
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19 (144 lines); hunks: -37,9 +37,14; -51,6 +56,7; symbols: _kernel_attn_sink, forward, __init__
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -22,8 +22,12; -168,6 +172,21 @@ def add(; symbols: add
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -47,7 +47,10; -910,13 +913,17 @@ def init_forward_metadata(; symbols: init_forward_metadata
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -37,6 +37,9; -280,6 +283,7 @@ def forward_backbone(; symbols: forward_backbone
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -29,10 +29,17 @@
-ordinary full-query inputs from query_metadata(mode); CED may explicitly subset
-those positions. A source must select every query needed by its Reuse consumers.
-Compressor projections cover the full canonical query window: request spans have
-consecutive positions, so pair metadata is prepared once by direct row lookup.
+ordinary full-query inputs from query_metadata(mode); the CED decoder layers use
+decoder_view() instead, the per-request tail of the same rows. A source must
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -37,9 +37,14 @@
-This baseline executes every scheduled token through every backbone layer. CED
-shortening, PP and CP are not implemented. DSpark captures layer inputs. Attention
-and MoE TPxEP widths must match to keep the HC stream replicated on attention TP.
+Every scheduled token runs through the encoder layers; the CED decoder (from
+the candidate source on) runs on the rows the backend's ``decoder_view()``
+keeps -- each prompt's last window (one row for a chunk that leaves its prompt
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -22,8 +22,12 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +213/-111; `test/runtime/test_deepseek_v41_cache.py` modified +306/-17; `test/runtime/test_deepseek_v41_inputs.py` modified +53/-23
- 验证与风险: diff 自带测试面 `test/runtime/test_cache_group_router.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1595 - feat(dsv41): support basic prefill/decode disaggregation with DSpark for DeepSeek V4.1 Flash

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1595
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` 等 13 个文件；关联提交 `2dfc2c4dc468`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1318/-240，可读 patch 2005 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27 (100 lines); hunks: -37,6 +37,8; -45,10 +47,12; symbols: DeepseekV41Recipe, layer_types, max_padding_fraction, dspark_stages，涉及 `DeepseekV41Recipe, layer_types, max_padding_fraction`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32 (87 lines); hunks: -67,19 +67,45 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; -103,19 +129,16 @@ def forward_v41(; symbols: _quantized_kv, _window_rows, _write_window_rows, _WindowAttention，涉及 `_quantized_kv, _window_rows, _write_window_rows`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4 (21 lines); hunks: -447,15 +447,28 @@ def _prepare_compressor(self, metadata: V41Metadata) -> None:; -1534,7 +1547,7 @@ def forward_v41(; symbols: _prepare_compressor, _decode_window, window_slots, forward_v41，涉及 `_prepare_compressor, _decode_window, window_slots`；`python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0 (18 lines); hunks: -59,6 +59,24; symbols: v41_dspark_field_name, v41_layer_mapping，涉及 `v41_dspark_field_name, v41_layer_mapping`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27 (100 lines); hunks: -37,6 +37,8; -45,10 +47,12; symbols: DeepseekV41Recipe, layer_types, max_padding_fraction, dspark_stages
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32 (87 lines); hunks: -67,19 +67,45 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; -103,19 +129,16 @@ def forward_v41(; symbols: _quantized_kv, _window_rows, _write_window_rows, _WindowAttention
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4 (21 lines); hunks: -447,15 +447,28 @@ def _prepare_compressor(self, metadata: V41Metadata) -> None:; -1534,7 +1547,7 @@ def forward_v41(; symbols: _prepare_compressor, _decode_window, window_slots, forward_v41
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0 (18 lines); hunks: -59,6 +59,24; symbols: v41_dspark_field_name, v41_layer_mapping
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -23,6 +23,9; -95,6 +98,18 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, zero_new_blocks, dspark_kv, get_key_buffer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -37,6 +37,8 @@
+    V41_DSPARK_GROUP_PACKING,
+    V41_DSPARK_LCM_BLOCK_BYTES,
@@ -45,10 +47,12 @@
+    V41_LCM_BLOCK_BYTES,
+    v41_dspark_field_name,
@@ -60,14 +64,18 @@
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -67,19 +67,45 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:
+def _window_rows(window: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
+    """Gather ``[..., head_dim]`` rows of a paged window field by SWA slots.
+    Negative slots resolve to the null page's first row; callers mask them.
+    """
+    rows_per_page = window.shape[1]
+    slots = slots.clamp_min(0).long()
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -447,15 +447,28 @@ def _prepare_compressor(self, metadata: V41Metadata) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +15/-0; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +10/-0
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` added +242/-0
- 验证与风险: diff 自带测试面 `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1603 - ci: cover DeepSeek V4.1 Flash PD on GB300

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1603
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`；关联提交 `4438b65134fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+468/-19，可读 patch 650 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0 (235 lines); hunks: -0,0 +1,235; symbols: launcher, start, calls, wait_for，涉及 `launcher, start, calls`；`test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17 (146 lines); hunks: -1,7 +1,8; -24,6 +25,10 @@ MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}; symbols: main，涉及 `main`；`test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57。
- 代码 diff 细节:
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0 (235 lines); hunks: -0,0 +1,235; symbols: launcher, start, calls, wait_for
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17 (146 lines); hunks: -1,7 +1,8; -24,6 +25,10 @@ MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}; symbols: main
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57
- 关键代码摘录:

```diff
diff -- test/ci_system/test_deepseek_v41_pd_launcher.py
@@ -0,0 +1,235 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh
@@ -1,7 +1,8 @@
-# DeepSeek V4.1 Flash PD (prefill-decode) 1P-1D topology on a single node, with
+# DeepSeek V4.1 Flash PD (prefill-decode) 1P-1D topology, with
+# PD_SLURM=1 places prefill + gateway on Slurm node 0 and decode on node 1.
@@ -24,6 +25,10 @@ MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
+MAX_CUDAGRAPH_CAPTURE_SIZE=${MAX_CUDAGRAPH_CAPTURE_SIZE:-16}
+REASONING_PARSER=${REASONING_PARSER:-passthrough}
diff -- test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml
@@ -0,0 +1,57 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0; `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0
- 验证与风险: diff 自带测试面 `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci_system/test_dispatch_workflows.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1611 - refactor(dsv41): retain exactly the attention window and the compressor pair

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1611
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `fff486b06521`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+26/-27，可读 patch 93 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17 (32 lines); hunks: -193,28 +193,26 @@ def add(; symbols: add，涉及 `add`；`test/runtime/test_deepseek_v41_cache.py` modified +8/-8 (16 lines); hunks: -1041,10 +1041,10 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -1248,8 +1248,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups，涉及 `test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17 (32 lines); hunks: -193,28 +193,26 @@ def add(; symbols: add
  - `test/runtime/test_deepseek_v41_cache.py` modified +8/-8 (16 lines); hunks: -1041,10 +1041,10 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -1248,8 +1248,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -193,28 +193,26 @@ def add(
-        # Admission can be ahead of the completed forward. Retain its input
-        # window as well as the unfinished pair; the allocator also reserves
-        # in-flight pages through the shared scheduler_limits demand formula.
-        # The window is part of the PD peer contract, so size it for the
-        # deepest schedule (depth 1) on every role: a prefill node runs without
-        # overlap, and its pages must land in a decode node's retention.
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1041,10 +1041,10 @@ def test_packed_config_and_recipe_capacity(verify_width, overlap_depth):
-    # Retention is sized for the deepest schedule on every role so that a
-    # prefill node (no overlap) and a decode node agree on the PD contract.
-    assert specs[SWA].sliding_window_tokens == 128 + 2 * verify_width
-    assert specs[TAIL].sliding_window_tokens == 2 + 2 * verify_width
+    # Retention is the attention window (or the pair) whatever the verify
+    # width or schedule depth: the scheduled rows are reserved, not retained.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +8/-8
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1619 - feat(amd): add gluon DSV4.1 selected attention and dense prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1619
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 7 个文件；关联提交 `fbb3265cdd7e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+2021/-85，可读 patch 2161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` added +594/-0 (594 lines); hunks: -0,0 +1,594; symbols: _e2m1_decode, _planar_offset, _load_segment_slot, _load_v41_tile，涉及 `_e2m1_decode, _planar_offset, _load_segment_slot`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` added +571/-0 (571 lines); hunks: -0,0 +1,571; symbols: _e2m1_decode, _planar_offset, _load_segment_slot, _load_v41_tile，涉及 `_e2m1_decode, _planar_offset, _load_segment_slot`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _selected_name, test_fused_gluon_is_selected_on_supported_amd, _make_cache, test_fused_selected_attention_matches_gather_softmax，涉及 `_selected_name, test_fused_gluon_is_selected_on_supported_amd, _make_cache`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: gluon_dsv41_selected_attention_gfx950, gluon_dsv41_selected_attention_gfx1250，涉及 `gluon_dsv41_selected_attention_gfx950, gluon_dsv41_selected_attention_gfx1250`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` added +594/-0 (594 lines); hunks: -0,0 +1,594; symbols: _e2m1_decode, _planar_offset, _load_segment_slot, _load_v41_tile
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` added +571/-0 (571 lines); hunks: -0,0 +1,571; symbols: _e2m1_decode, _planar_offset, _load_segment_slot, _load_v41_tile
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: _selected_name, test_fused_gluon_is_selected_on_supported_amd, _make_cache, test_fused_selected_attention_matches_gather_softmax
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` added +76/-0 (76 lines); hunks: -0,0 +1,76; symbols: gluon_dsv41_selected_attention_gfx950, gluon_dsv41_selected_attention_gfx1250
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +35/-1 (36 lines); hunks: -47,6 +47,9; -177,10 +180,41 @@ def gluon_dsv4_decode_split_gfx950(*args, **kwargs):; symbols: gluon_dsv4_decode_split_gfx950, gluon_dsv4_prefill_gfx950, gluon_dsv4_prefill_gfx1250
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py
@@ -0,0 +1,594 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py
@@ -0,0 +1,571 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py
@@ -0,0 +1,131 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` added +594/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` added +571/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` added +76/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +35/-1; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py` added +27/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py` added +27/-0
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` added +131/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv4_prefill.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv4_prefill_static.py`, `tokenspeed-kernel/test/test_kernel_api_selection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1614 - refactor(cache): declare replayable groups with a flag instead of a second window

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1614
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `b685183e724b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 26 个文件，+167/-227，可读 patch 815 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +5/-11 (16 lines); hunks: -24,10 +24,10; -213,12 +213,6 @@ def add(; symbols: add，涉及 `add`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -260,11 +260,8 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:; symbols: validate_cache_pool, _publish_cache_pool，涉及 `validate_cache_pool, _publish_cache_pool`；`test/runtime/test_deepseek_v41_cache.py` modified +23/-24 (47 lines); hunks: -1155,22 +1155,18 @@ def test_pd_contract_plan_and_manifest():; -1282,28 +1278,31 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_pd_contract_plan_and_manifest, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups, test_recipe_declares_the_private_groups_replayable，涉及 `test_pd_contract_plan_and_manifest, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +5/-11 (16 lines); hunks: -24,10 +24,10; -213,12 +213,6 @@ def add(; symbols: add
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -260,11 +260,8 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:; symbols: validate_cache_pool, _publish_cache_pool
  - `test/runtime/test_deepseek_v41_cache.py` modified +23/-24 (47 lines); hunks: -1155,22 +1155,18 @@ def test_pd_contract_plan_and_manifest():; -1282,28 +1278,31 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_pd_contract_plan_and_manifest, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups, test_recipe_declares_the_private_groups_replayable
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -24,10 +24,10 @@
-global groups only: the SWA and compressor-tail groups declare
-``replay_window_tokens`` and are regenerated by bounded replay -- the
-scheduler re-feeds the cached prefix's last window ahead of a hit and the
-backend rebuilds their rows there, never publishing them.
+global groups only: the SWA and compressor-tail groups are ``replayable``,
+regenerated by bounded replay -- the scheduler re-feeds the cached prefix's
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -260,11 +260,8 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:
-            if specs[gid].replay_window_tokens != specs[gid].sliding_window_tokens:
-                raise ValueError(
-                    f"V4.1 {gid} must declare replay_window_tokens equal to its "
-                    "sliding_window_tokens"
-                )
+            if not specs[gid].replayable:
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1155,22 +1155,18 @@ def test_pd_contract_plan_and_manifest():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +5/-11; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-5
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +23/-24
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1618 - refactor(cache): own the pool-sizing capacity model in the C++ scheduler

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1618
- 状态/时间: merged / 2026-09-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `13df932f5e53`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 35 个文件，+1466/-655，可读 patch 2809 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +4/-0 (4 lines); hunks: -280,6 +280,8 @@ def _v4_recipe(; -6849,6 +6851,8 @@ def test_v4_pd_recipe_and_readiness_follow_cache_producers():; symbols: _v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers，涉及 `_v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers`；`test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -114,6 +114,8 @@ def _recipe(device):; symbols: _recipe，涉及 `_recipe`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: scheduler_role, cache_group_config, SchedulerLimits, capacity_model，涉及 `scheduler_role, cache_group_config, SchedulerLimits`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py` modified +0/-78 (78 lines); hunks: -154,11 +154,6 @@ def block_granularity(self) -> int:; -213,78 +208,6 @@ def validate_scheduler_config(; symbols: block_granularity, validate_scheduler_config, compute_cache_group_page_counts, compute_max_logical_pages_for_capture，涉及 `block_granularity, validate_scheduler_config, compute_cache_group_page_counts`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +4/-0 (4 lines); hunks: -280,6 +280,8 @@ def _v4_recipe(; -6849,6 +6851,8 @@ def test_v4_pd_recipe_and_readiness_follow_cache_producers():; symbols: _v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -114,6 +114,8 @@ def _recipe(device):; symbols: _recipe
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` added +202/-0 (202 lines); hunks: -0,0 +1,202; symbols: scheduler_role, cache_group_config, SchedulerLimits, capacity_model
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py` modified +0/-78 (78 lines); hunks: -154,11 +154,6 @@ def block_granularity(self) -> int:; -213,78 +208,6 @@ def validate_scheduler_config(; symbols: block_granularity, validate_scheduler_config, compute_cache_group_page_counts, compute_max_logical_pages_for_capture
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +33/-23 (56 lines); hunks: -38,11 +38,14; -317,39 +320,46 @@ def token_capacity(self, layout: CacheLayout, num_lcm_bloc...; symbols: token_capacity, scheduler_limits, parents_needed, _capacity_from_parents
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -280,6 +280,8 @@ def _v4_recipe(
+            disaggregation_mode="null",
+            enable_prefix_caching=True,
@@ -6849,6 +6851,8 @@ def test_v4_pd_recipe_and_readiness_follow_cache_producers():
+            disaggregation_mode="prefill",
+            enable_prefix_caching=True,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -114,6 +114,8 @@ def _recipe(device):
+            disaggregation_mode="null",
+            enable_prefix_caching=True,
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py
@@ -0,0 +1,202 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +4/-0; `test/runtime/test_deepseek_v41_cache.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` added +202/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py` modified +0/-78; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +33/-23; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +0/-54; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +0/-43; `tokenspeed-scheduler/csrc/scheduler/capacity_model.cpp` added +242/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1636 - perf(dsv41): Optimize DeepSeek V4.1-flash on H20

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1636
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` 等 14 个文件；关联提交 `7c70d5805e68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1258/-220，可读 patch 2297 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21 (118 lines); hunks: -18,14 +18,21; -37,9 +44,6; symbols: V41CacheFormat, v41_dspark_field_name，涉及 `V41CacheFormat, v41_dspark_field_name`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20 (46 lines); hunks: -18,7 +18,7; -37,20 +37,13; symbols: DeepseekV41Recipe, _row_layout, layer_types, add，涉及 `DeepseekV41Recipe, _row_layout, layer_types`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9 (43 lines); hunks: -231,6 +231,12 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -1034,8 +1040,12 @@ def write_global(; symbols: __init__, write_global, _selection_rows, forward_v41，涉及 `__init__, write_global, _selection_rows`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2 (43 lines); hunks: -23,6 +23,8; -68,6 +70,7; symbols: v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__, process_weights_after_loading，涉及 `v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21 (118 lines); hunks: -18,14 +18,21; -37,9 +44,6; symbols: V41CacheFormat, v41_dspark_field_name
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20 (46 lines); hunks: -18,7 +18,7; -37,20 +37,13; symbols: DeepseekV41Recipe, _row_layout, layer_types, add
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9 (43 lines); hunks: -231,6 +231,12 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -1034,8 +1040,12 @@ def write_global(; symbols: __init__, write_global, _selection_rows, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2 (43 lines); hunks: -23,6 +23,8; -68,6 +70,7; symbols: v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__, process_weights_after_loading
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -21,14 +21,18; -50,6 +54,7 @@ class DeepseekV41Config(SoftmaxAttnConfig):; symbols: is_deepseek_v41_config, DeepseekV41Config, generate, row_layout
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py
@@ -18,14 +18,21 @@
-"""DeepSeek V4.1 FlatKV geometry; independent of V4's FP8/RoPE layout.
+"""DeepSeek V4.1 FlatKV geometry.
-by scales (SWA: E4M3/E8M0, global: E2M1/E4M3, index: E2M1/E8M0).
+by scales.
+Every row width is a property of the cache format the caller selects through
+``V41_CACHE_FORMATS``; this module knows nothing about which hardware wants
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -18,7 +18,7 @@
-"""V4.1 Flash: four history groups sharing one 1,382,400-byte LCM plane.
+"""V4.1 Flash: four history groups sharing one LCM plane.
@@ -37,20 +37,13 @@
-    V41_DSPARK_GROUP_PACKING,
-    V41_DSPARK_LCM_BLOCK_BYTES,
-    V41_GLOBAL_ROW_BYTES,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -231,6 +231,12 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +22/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +2/-2
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1569 - perf: capture KDA prefill in CUDA graphs and fix NVFP4 MoE routing padding

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1569
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `71c319ec9bc7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 43 个文件，+4036/-180，可读 patch 5205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +9/-7 (16 lines); hunks: -689,14 +689,16 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -715,10 +717,10 @@ def tuner():; symbols: forward, test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner, init_metadata，涉及 `forward, test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner`；`python/tokenspeed/runtime/layers/attention/backends/state/kda_prefill_metadata.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: KdaPrefillMetadata, prefill_token_extent, _CheckpointCapacityBatch, output_sources，涉及 `KdaPrefillMetadata, prefill_token_extent, _CheckpointCapacityBatch`；`python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +125/-16 (141 lines); hunks: -30,6 +30,7; -52,6 +53,11; symbols: __init__, init_prefill_graph_state, prefill_metadata_is_capture_ready, prepare_prefill_metadata，涉及 `__init__, init_prefill_graph_state, prefill_metadata_is_capture_ready`；`python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +105/-29 (134 lines); hunks: -31,6 +31,7; -122,7 +123,14 @@ def _packed_qkv_views(; symbols: _packed_qkv_views, _PrefillCheckpointBatch, use_token_views, token_extent，涉及 `_packed_qkv_views, _PrefillCheckpointBatch, use_token_views`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +9/-7 (16 lines); hunks: -689,14 +689,16 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -715,10 +717,10 @@ def tuner():; symbols: forward, test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner, init_metadata
  - `python/tokenspeed/runtime/layers/attention/backends/state/kda_prefill_metadata.py` added +361/-0 (361 lines); hunks: -0,0 +1,361; symbols: KdaPrefillMetadata, prefill_token_extent, _CheckpointCapacityBatch, output_sources
  - `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +125/-16 (141 lines); hunks: -30,6 +30,7; -52,6 +53,11; symbols: __init__, init_prefill_graph_state, prefill_metadata_is_capture_ready, prepare_prefill_metadata
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +105/-29 (134 lines); hunks: -31,6 +31,7; -122,7 +123,14 @@ def _packed_qkv_views(; symbols: _packed_qkv_views, _PrefillCheckpointBatch, use_token_views, token_extent
  - `python/tokenspeed/runtime/layers/attention/backends/hybrid/linear.py` modified +54/-3 (57 lines); hunks: -150,6 +150,10 @@ def init_cuda_graph_state(self, max_bs: int, **kwargs):; -175,7 +179,15 @@ def support_kv_cache_prewrite(; symbols: init_cuda_graph_state, init_prefill_graph_state, register_step_counter, support_kv_cache_prewrite
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -689,14 +689,16 @@ def forward(self, ctx, input_ids, positions, **kwargs):
-@pytest.mark.parametrize("context_len", [3, 4])
+@pytest.mark.parametrize(
+    ("context_len", "lengths"), [(3, [3, 3]), (4, [4, 3]), (5, [4, 3]), (8, [7])]
+)
-    buffers, monkeypatch, context_len
+    buffers, monkeypatch, context_len, lengths
diff -- python/tokenspeed/runtime/layers/attention/backends/state/kda_prefill_metadata.py
@@ -0,0 +1,361 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/backends/state/kda.py
@@ -30,6 +30,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +9/-7
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/state/kda_prefill_metadata.py` added +361/-0; `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +125/-16; `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +105/-29; `python/tokenspeed/runtime/layers/attention/backends/hybrid/linear.py` modified +54/-3; `python/tokenspeed/runtime/execution/model_executor.py` modified +18/-3; `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +18/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1634 - feat(kimi-k3): support Hopper PD with DeepEP and DSpark

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1634
- 状态/时间: merged / 2026-09-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `f5b45743f06c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 89 个文件，+4254/-712，可读 patch 7073 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -56,6 +56,7; -313,9 +314,14 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target, __init__，涉及 `forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target`；`test/runtime/test_deepseek_v4_config.py` modified +13/-3 (16 lines); hunks: -2180,7 +2180,6 @@ def test_dspark_wire_target_uses_draft_head(self):; -2189,9 +2188,12 @@ def test_dspark_wire_target_uses_draft_head(self):; symbols: test_dspark_wire_target_uses_draft_head, test_dspark_tp_only_contract_uses_resolved_mapping, test_v4_pd_recipe_and_readiness_follow_cache_producers，涉及 `test_dspark_wire_target_uses_draft_head, test_dspark_tp_only_contract_uses_resolved_mapping, test_v4_pd_recipe_and_readiness_follow_cache_producers`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-6 (7 lines); hunks: -119,15 +119,10 @@ def __init__(; symbols: __init__, wire_target, prepare_request_state，涉及 `__init__, wire_target, prepare_request_state`；`test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1190,6 +1190,8 @@ def test_pd_contract_plan_and_manifest():; symbols: test_pd_contract_plan_and_manifest，涉及 `test_pd_contract_plan_and_manifest`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -56,6 +56,7; -313,9 +314,14 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target, __init__
  - `test/runtime/test_deepseek_v4_config.py` modified +13/-3 (16 lines); hunks: -2180,7 +2180,6 @@ def test_dspark_wire_target_uses_draft_head(self):; -2189,9 +2188,12 @@ def test_dspark_wire_target_uses_draft_head(self):; symbols: test_dspark_wire_target_uses_draft_head, test_dspark_tp_only_contract_uses_resolved_mapping, test_v4_pd_recipe_and_readiness_follow_cache_producers
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-6 (7 lines); hunks: -119,15 +119,10 @@ def __init__(; symbols: __init__, wire_target, prepare_request_state
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1190,6 +1190,8 @@ def test_pd_contract_plan_and_manifest():; symbols: test_pd_contract_plan_and_manifest
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -56,6 +56,7 @@
+from tokenspeed.runtime.models.target_capture import TargetCaptureConfigurator
@@ -313,9 +314,14 @@ def forward_backbone(
-class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM):
+class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, TargetCaptureConfigurator):
+    def configure_target(self, target_model, target_config) -> None:
+        """Install the checkpoint's target taps before draft execution exists."""
diff -- test/runtime/test_deepseek_v4_config.py
@@ -2180,7 +2180,6 @@ def test_dspark_wire_target_uses_draft_head(self):
-        drafter.target_layer_ids = [1, 3]
@@ -2189,9 +2188,12 @@ def test_dspark_wire_target_uses_draft_head(self):
+        self.assertIs(drafter.target_model, target_model)
-        target_model.set_dspark_layers_to_capture.assert_called_once_with([1, 3])
+        # The draft model's configure_target installs the capture layers
+        # before any drafter exists; wiring only binds execution resources.
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -119,15 +119,10 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-6
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +13/-3; `test/runtime/test_deepseek_v41_cache.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1623 - feat(amd): add gluon DSV4.1 CSA2 indexer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1623
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` 等 13 个文件；关联提交 `547b317ef089`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+2001/-33，可读 patch 2359 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0 (1 lines); hunks: -1247,6 +1247,7 @@ def select_global(; symbols: select_global，涉及 `select_global`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: _csa2_page_rows, _score_csa2_group, _index_launch_metadata, _dsv41_mxfp4_logits_kernel，涉及 `_csa2_page_rows, _score_csa2_group, _index_launch_metadata`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` added +424/-0 (424 lines); hunks: -0,0 +1,424; symbols: _index_name, test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits, device，涉及 `_index_name, test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: _e2m1_decode, _wmma_layout, _csa2_page_rows, _load_query，涉及 `_e2m1_decode, _wmma_layout, _csa2_page_rows`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0 (1 lines); hunks: -1247,6 +1247,7 @@ def select_global(; symbols: select_global
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: _csa2_page_rows, _score_csa2_group, _index_launch_metadata, _dsv41_mxfp4_logits_kernel
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` added +424/-0 (424 lines); hunks: -0,0 +1,424; symbols: _index_name, test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits, device
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` added +358/-0 (358 lines); hunks: -0,0 +1,358; symbols: _e2m1_decode, _wmma_layout, _csa2_page_rows, _load_query
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` added +291/-0 (291 lines); hunks: -0,0 +1,291; symbols: _score_query_tile, _pack_index_q, _pad_query, _select_sorted
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1247,6 +1247,7 @@ def select_global(
+                None,
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py
@@ -0,0 +1,438 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -0,0 +1,424 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` added +438/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` added +358/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` added +291/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +52/-1
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` added +424/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +152/-14; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +40/-10
- 验证与风险: diff 自带测试面 `test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1640 - refactor: establish coding guidelines and simplify attribute access

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1640
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `8ee62dfad3b7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 140 个文件，+888/-1124，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines)；`test/runtime/test_deepseek_v41_inputs.py` modified +9/-3 (12 lines)；`test/runtime/test_deepseek_v41_config.py` modified +6/-5 (11 lines)；`test/runtime/test_deepseek_v41_model.py` modified +3/-4 (7 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines)
  - `test/runtime/test_deepseek_v41_inputs.py` modified +9/-3 (12 lines)
  - `test/runtime/test_deepseek_v41_config.py` modified +6/-5 (11 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +3/-4 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +9/-3; `test/runtime/test_deepseek_v41_config.py` modified +6/-5; `test/runtime/test_deepseek_v41_model.py` modified +3/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1627 - perf(kernel-amd): drop gl.barrier() calls the compiler already emits

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1627
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`；关联提交 `ca0e23140090`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 17 个文件，+56/-79，可读 patch 548 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +0/-3 (3 lines); hunks: -251,7 +251,6 @@ def _dsv41_fused_selected_kernel(; -332,7 +331,6 @@ def _dsv41_fused_selected_kernel(; symbols: _dsv41_fused_selected_kernel，涉及 `_dsv41_fused_selected_kernel`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +0/-3 (3 lines); hunks: -269,7 +269,6 @@ def _dsv41_fused_selected_kernel(; -356,7 +355,6 @@ def _dsv41_fused_selected_kernel(; symbols: _dsv41_fused_selected_kernel，涉及 `_dsv41_fused_selected_kernel`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +0/-3 (3 lines); hunks: -251,7 +251,6 @@ def _dsv41_fused_selected_kernel(; -332,7 +331,6 @@ def _dsv41_fused_selected_kernel(; symbols: _dsv41_fused_selected_kernel
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +0/-3 (3 lines); hunks: -269,7 +269,6 @@ def _dsv41_fused_selected_kernel(; -356,7 +355,6 @@ def _dsv41_fused_selected_kernel(; symbols: _dsv41_fused_selected_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py
@@ -251,7 +251,6 @@ def _dsv41_fused_selected_kernel(
-    gl.barrier()
@@ -332,7 +331,6 @@ def _dsv41_fused_selected_kernel(
-        gl.barrier()
@@ -360,7 +358,6 @@ def _dsv41_fused_selected_kernel(
-        gl.barrier()
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py
@@ -269,7 +269,6 @@ def _dsv41_fused_selected_kernel(
-    gl.barrier()
@@ -356,7 +355,6 @@ def _dsv41_fused_selected_kernel(
-        gl.barrier()
@@ -382,7 +380,6 @@ def _dsv41_fused_selected_kernel(
-        gl.barrier()
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +0/-3; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +0/-3
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1660 - perf(dsv41): run the DSpark draft window attention on selected_attention

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1660
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py` 等 7 个文件；关联提交 `13657d1d6762`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1644/-138，可读 patch 2410 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54 (356 lines); hunks: -47,6 +47,17; -58,8 +69,8; symbols: key, _row_plan, DeepseekV41Attention, __init__，涉及 `key, _row_plan, DeepseekV41Attention`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18 (109 lines); hunks: -23,22 +23,26; -68,14 +72,35 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; symbols: _quantized_kv, _window_rows, _WindowSelection, build，涉及 `_quantized_kv, _window_rows, _WindowSelection`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4 (9 lines); hunks: -202,10 +202,11 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__，涉及 `V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__`；`test/runtime/test_deepseek_v41_model.py` modified +417/-17 (434 lines); hunks: -32,6 +32,7; -57,7 +58,6; symbols: _config, query_metadata, decoder_view, rows，涉及 `_config, query_metadata, decoder_view`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54 (356 lines); hunks: -47,6 +47,17; -58,8 +69,8; symbols: key, _row_plan, DeepseekV41Attention, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18 (109 lines); hunks: -23,22 +23,26; -68,14 +72,35 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; symbols: _quantized_kv, _window_rows, _WindowSelection, build
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4 (9 lines); hunks: -202,10 +202,11 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +417/-17 (434 lines); hunks: -32,6 +32,7; -57,7 +58,6; symbols: _config, query_metadata, decoder_view, rows
  - `test/runtime/test_deepseek_v41_dspark.py` modified +121/-2 (123 lines); hunks: -58,6 +58,7; -66,6 +67,7; symbols: __init__, forward, test_window_attention_matches_dense_reference
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -47,6 +47,17 @@
+The forward is four stages on one path -- ``encoder_forward`` (embedding and
+the layers below the candidate source, one row per token), ``narrowing_forward``
+(the candidate source layer: all rows in, the decoder view's rows out),
+``decoder_forward`` (the remaining layers and the final norm on the narrowed
+rows) and ``finish_forward`` (the sampled-row gather and the DSpark row
+report). ``forward`` composes them; the prefill graph replays the first and
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -23,22 +23,26 @@
-within its small context window plus the entire non-causal proposal block.
+within its small context window plus the entire non-causal proposal block, and
+runs through the same ``selected_attention`` workspace kernel as the target's
+prefill (FlashMLA on sm90+, Triton elsewhere); the fp32 arithmetic stays as the
+CPU reference.
-from dataclasses import replace
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -202,10 +202,11 @@ class V41SWAQueryPlan:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +417/-17; `test/runtime/test_deepseek_v41_dspark.py` modified +121/-2; `test/runtime/test_deepseek_v41_cache.py` modified +3/-2; `test/runtime/test_deepseek_v41_config.py` modified +3/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/deepseek-v4.1-flash-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`, `test/runtime/execution/test_kda_prefill_graph_cache.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1663 - perf(dsv41): share the native decode schedule across layers in a forward

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1663
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `3cfd377de881`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+69/-6，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6 (29 lines); hunks: -249,6 +249,11 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -282,6 +287,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, validate_cache_pool, _publish_cache_pool, init_cuda_graph_state，涉及 `__init__, validate_cache_pool, _publish_cache_pool`；`test/runtime/test_deepseek_v41_cache.py` modified +46/-0 (46 lines); hunks: -208,6 +208,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -224,6 +225,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward, refresh，涉及 `test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6 (29 lines); hunks: -249,6 +249,11 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -282,6 +287,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, validate_cache_pool, _publish_cache_pool, init_cuda_graph_state
  - `test/runtime/test_deepseek_v41_cache.py` modified +46/-0 (46 lines); hunks: -208,6 +208,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -224,6 +225,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward, refresh
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -249,6 +249,11 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
+        # One native decode schedule per distinct (SWA lengths, global lengths)
+        # pair within a forward; layers reusing a selection share it.
+        self._decode_schedules: dict[
+            tuple[int, int], tuple[torch.Tensor, torch.Tensor | None, object]
+        ] = {}
@@ -282,6 +287,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -208,6 +208,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():
+    backend._decode_schedules[(0, 0)] = (torch.empty(1), None, object())
@@ -224,6 +225,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():
+    assert not backend._decode_schedules
@@ -2045,6 +2047,50 @@ def selected(*args):
+def test_native_decode_schedule_shared_per_length_pair_within_a_forward(
+    monkeypatch,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +46/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1654 - refactor(kernel): drop tags and SelectionObjective from kernel selection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1654
- 状态/时间: merged / 2026-09-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`；关联提交 `ebe7e45bf344`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 64 个文件，+39/-478，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py` modified +0/-44 (44 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +0/-18 (18 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/gluon.py` modified +0/-9 (9 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +0/-7 (7 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py` modified +0/-44 (44 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +0/-18 (18 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/gluon.py` modified +0/-9 (9 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +0/-7 (7 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-4 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py` modified +0/-44; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +0/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/gluon.py` modified +0/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +0/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +0/-4
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/gluon.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1664 - perf(moe): FlashInfer CUTLASS MXFP4 experts on Hopper (W4A16 auto, W4A8 opt-in) + V4.1 log fixes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1664
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` 等 11 个文件；关联提交 `f93145609230`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 55 个文件，+2411/-307，可读 patch 4046 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80 (118 lines); hunks: -68,6 +68,7; -244,7 +245,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41CompressorPlan, __init__, _publish_cache_pool, init_cuda_graph_state，涉及 `V41CompressorPlan, __init__, _publish_cache_pool`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3 (46 lines); hunks: -66,13 +66,16; -721,12 +724,20 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward, _load_projection_scale, engram_reduce_lane_width, DeepseekV41Engram，涉及 `forward, _load_projection_scale, engram_reduce_lane_width`；`python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -1963,6 +1963,11 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0 (4 lines); hunks: -98,6 +98,10 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, get_kv_size_bytes, zero_new_blocks，涉及 `compressor_tail, get_kv_size_bytes, zero_new_blocks`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80 (118 lines); hunks: -68,6 +68,7; -244,7 +245,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41CompressorPlan, __init__, _publish_cache_pool, init_cuda_graph_state
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3 (46 lines); hunks: -66,13 +66,16; -721,12 +724,20 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward, _load_projection_scale, engram_reduce_lane_width, DeepseekV41Engram
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -1963,6 +1963,11 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0 (4 lines); hunks: -98,6 +98,10 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, get_kv_size_bytes, zero_new_blocks
  - `test/runtime/test_deepseek_v41_cache.py` modified +9/-104 (113 lines); hunks: -220,7 +220,6 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -290,29 +289,6 @@ def _final(lengths, prefixes):; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _final, test_refresh_rejects_missing_history_before_execution, test_packed_refresh_positions_padding_and_token_count
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -68,6 +68,7 @@
+from tokenspeed.runtime.utils.host_sync import allow_host_sync
@@ -244,7 +245,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
-        self._decode_history_status: torch.Tensor | None = None
@@ -282,7 +282,6 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:
-        self._decode_history_status = None
@@ -315,9 +314,6 @@ def init_cuda_graph_state(
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -66,13 +66,16 @@
-from tokenspeed.runtime.distributed.comm_ops import all_reduce
+from tokenspeed.runtime.distributed.comm_ops import all_reduce, prepare_all_reduce_lane
+from tokenspeed.runtime.utils import get_colorful_logger
+logger = get_colorful_logger(__name__)
@@ -721,12 +724,20 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:
+            # The workspace all-reduce sizes itself on rows x trailing width.
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -1963,6 +1963,11 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +3/-35; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +38/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +9/-104; `test/runtime/test_deepseek_v41_inputs.py` modified +58/-0
- 验证与风险: diff 自带测试面 `test/runtime/layers/test_moe_layer_activation_flag.py`, `test/runtime/layers/test_moe_layer_plan_traits.py`, `test/runtime/test_batch_log.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1683 - perf(dsv41): select Reindex rows from the compacted candidate pool

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1683
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `97c0066e6c63`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+198/-36，可读 patch 304 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +126/-7 (133 lines); hunks: -1019,13 +1019,76 @@ def _index_finish_parts(scores, ids, k, output, lengths):; -1877,6 +1940,62 @@ def dense_ranges(lengths, capacity):; symbols: _index_finish_parts, _finish_topk, _finish_topk_kernel, _index_topk_outputs，涉及 `_index_finish_parts, _finish_topk, _finish_topk_kernel`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +23/-29 (52 lines); hunks: -35,6 +35,7; -443,26 +444,6 @@ def _hopper_paged_scores(queries, cache, weights, block_tab...; symbols: _hopper_paged_scores, _restrict_to_candidates, _block_maxima, _select，涉及 `_hopper_paged_scores, _restrict_to_candidates, _block_maxima`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +49/-0 (49 lines); hunks: -633,6 +633,55 @@ def test_index_topk_selects_top_scores_on_every_index_forma...; symbols: test_index_topk_selects_top_scores_on_every_index_format, test_reindex_maps_every_candidate_block_order_back_to_row_ids, test_candidate_block_max_not_sum，涉及 `test_index_topk_selects_top_scores_on_every_index_format, test_reindex_maps_every_candidate_block_order_back_to_row_ids, test_candidate_block_max_not_sum`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +126/-7 (133 lines); hunks: -1019,13 +1019,76 @@ def _index_finish_parts(scores, ids, k, output, lengths):; -1877,6 +1940,62 @@ def dense_ranges(lengths, capacity):; symbols: _index_finish_parts, _finish_topk, _finish_topk_kernel, _index_topk_outputs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +23/-29 (52 lines); hunks: -35,6 +35,7; -443,26 +444,6 @@ def _hopper_paged_scores(queries, cache, weights, block_tab...; symbols: _hopper_paged_scores, _restrict_to_candidates, _block_maxima, _select
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +49/-0 (49 lines); hunks: -633,6 +633,55 @@ def test_index_topk_selects_top_scores_on_every_index_forma...; symbols: test_index_topk_selects_top_scores_on_every_index_format, test_reindex_maps_every_candidate_block_order_back_to_row_ids, test_candidate_block_max_not_sum
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -1019,13 +1019,76 @@ def _index_finish_parts(scores, ids, k, output, lengths):
-def _finish_topk(scores, ids, output, lengths):
-    valid = scores > -torch.inf
-    ids = ids.masked_fill(~valid, torch.iinfo(torch.int64).max).sort(dim=1).values
-    ids = ids.masked_fill(ids == torch.iinfo(torch.int64).max, -1)
-    output.fill_(-1)
-    output[:, : ids.shape[1]].copy_(ids)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -35,6 +35,7 @@
+    candidate_scores,
@@ -443,26 +444,6 @@ def _hopper_paged_scores(queries, cache, weights, block_table, valid_lengths, ca
-def _restrict_to_candidates(logits, candidates):
-    """Mask every row outside the candidate blocks, keeping the row addressing.
-    Null blocks are routed to a sentinel column instead of being scattered as
-    False: a scatter writes duplicate indices in an undefined order, so a null
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -633,6 +633,55 @@ def test_index_topk_selects_top_scores_on_every_index_format(device, fmt, shared
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +126/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +23/-29
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +49/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1685 - perf(dsv41): fuse the FP8 index-query quantization into one kernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1685
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `927bf1a844ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+92/-14，可读 patch 142 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +65/-0 (65 lines); hunks: -1741,6 +1741,71 @@ def _pack_index_queries(X, V, S, X0, X1):; symbols: _pack_index_queries, _quantize_index_queries_kernel, quantize_index_queries, pack_index_queries，涉及 `_pack_index_queries, _quantize_index_queries_kernel, quantize_index_queries`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +25/-0 (25 lines); hunks: -633,6 +633,31 @@ def test_index_topk_selects_top_scores_on_every_index_forma...; symbols: test_index_topk_selects_top_scores_on_every_index_format, test_index_query_quantization_matches_the_reference_codec, test_reindex_maps_every_candidate_block_order_back_to_row_ids，涉及 `test_index_topk_selects_top_scores_on_every_index_format, test_index_query_quantization_matches_the_reference_codec, test_reindex_maps_every_candidate_block_order_back_to_row_ids`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +2/-14 (16 lines); hunks: -40,6 +40,7; -343,18 +344,6 @@ def _hopper_api(queries):; symbols: _hopper_api, _quantize_index_queries, _index_pages, hopper_index_topk，涉及 `_hopper_api, _quantize_index_queries, _index_pages`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +65/-0 (65 lines); hunks: -1741,6 +1741,71 @@ def _pack_index_queries(X, V, S, X0, X1):; symbols: _pack_index_queries, _quantize_index_queries_kernel, quantize_index_queries, pack_index_queries
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +25/-0 (25 lines); hunks: -633,6 +633,31 @@ def test_index_topk_selects_top_scores_on_every_index_forma...; symbols: test_index_topk_selects_top_scores_on_every_index_format, test_index_query_quantization_matches_the_reference_codec, test_reindex_maps_every_candidate_block_order_back_to_row_ids
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +2/-14 (16 lines); hunks: -40,6 +40,7; -343,18 +344,6 @@ def _hopper_api(queries):; symbols: _hopper_api, _quantize_index_queries, _index_pages, hopper_index_topk
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -1741,6 +1741,71 @@ def _pack_index_queries(X, V, S, X0, X1):
+@triton.jit
+def _quantize_index_queries_kernel(
+    Q,
+    W,
+    QOut,
+    WOut,
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -633,6 +633,31 @@ def test_index_topk_selects_top_scores_on_every_index_format(device, fmt, shared
+@pytest.mark.parametrize("contiguous", [True, False])
+def test_index_query_quantization_matches_the_reference_codec(device, contiguous):
+    # The fused quantizer replaces a chain of eager ops, so it has to reproduce
+    # them bit for bit: the E4M3 payload decides which rows a pass scores, and
+    # the folded weight carries the query scale the logits kernels never apply.
+    # A head-major view is the shape a projection hands over before any copy.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -40,6 +40,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +65/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +2/-14
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +25/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1686 - perf(dsv41): fuse the DSpark decode prologue, draft tail and sampler sync into a handful of launches

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1686
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` 等 15 个文件；关联提交 `e87f7267c0b3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+3759/-607，可读 patch 5117 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115 (235 lines); hunks: -2,122 +2,45; -144,27 +67,109 @@ def forward(; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias，涉及 `_local_vocab_argmax, DSparkVanillaMarkov, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62 (158 lines); hunks: -54,6 +54,7; -81,27 +82,14 @@ class _WindowSelection:; symbols: _WindowSelection, build, _write_window_rows, _WindowAttention，涉及 `_WindowSelection, build, _write_window_rows`；`python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64 (81 lines); hunks: -336,17 +336,18 @@ def __init__(; -364,9 +365,6 @@ def __init__(; symbols: __init__, forward_backbone, local_base_logits, refresh_local_base_logits_head，涉及 `__init__, forward_backbone, local_base_logits`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10 (30 lines); hunks: -468,17 +468,27 @@ def window_slots(; symbols: window_slots, _refresh_decode_window，涉及 `window_slots, _refresh_decode_window`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115 (235 lines); hunks: -2,122 +2,45; -144,27 +67,109 @@ def forward(; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62 (158 lines); hunks: -54,6 +54,7; -81,27 +82,14 @@ class _WindowSelection:; symbols: _WindowSelection, build, _write_window_rows, _WindowAttention
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64 (81 lines); hunks: -336,17 +336,18 @@ def __init__(; -364,9 +365,6 @@ def __init__(; symbols: __init__, forward_backbone, local_base_logits, refresh_local_base_logits_head
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10 (30 lines); hunks: -468,17 +468,27 @@ def window_slots(; symbols: window_slots, _refresh_decode_window
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +15/-0 (15 lines); hunks: -290,6 +290,21 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py
@@ -2,122 +2,45 @@
-"""Tensor-parallel DSpark Markov and confidence heads."""
+"""Tensor-parallel DSpark Markov and confidence heads.
+The Markov head keeps the checkpoint's BF16 dtypes: its bigram table is
+replicated on every rank so a lookup is a plain gather, and its rank-``R``
+projection is sharded over the vocabulary exactly like the LM head, so the
+bias of a shard column lands on the rank that owns that column's base logit.
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -54,6 +54,7 @@
+    _merged,
@@ -81,27 +82,14 @@ class _WindowSelection:
-    rows are always visible. All three are shared by every stage.
+    rows are always visible. All three come from ``dsv41.dspark_block`` and
+    are shared by every stage.
-    @classmethod
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -336,17 +336,18 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +15/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +95/-142
- 验证与风险: diff 自带测试面 `test/runtime/execution/test_draft_target_wiring.py`, `test/runtime/layers/test_vocab_parallel_embedding.py`, `test/runtime/sampling/test_verify_output_pack.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1698 - test(dspark): drafts must follow their rows when the decode batch is permuted

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1698
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `7d255a29840e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+92/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +92/-0 (92 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +92/-0 (92 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +92/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1678 - refactor(kernel): name Gluon kernels after their registration

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1678
- 状态/时间: merged / 2026-09-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` 等 8 个文件；关联提交 `53b1a5f418e8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 97 个文件，+582/-512，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +16/-16 (32 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +12/-12 (24 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py` modified +10/-10 (20 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/__init__.py` modified +10/-10 (20 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +16/-16 (32 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +12/-12 (24 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py` modified +10/-10 (20 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/__init__.py` modified +10/-10 (20 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +10/-10 (20 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +16/-16; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +12/-12; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py` modified +10/-10; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/__init__.py` modified +10/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` modified +10/-10; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py` modified +8/-8
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1689 - perf(dsv41): score only the candidate pool on Hopper with a CuTe DSL sparse indexer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1689
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`；关联提交 `9263c4a34630`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1093/-3，可读 patch 1154 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py` added +469/-0 (469 lines); hunks: -0,0 +1,469; symbols: SparseIndexScoreKernel, __init__, __call__, kernel，涉及 `SparseIndexScoreKernel, __init__, __call__`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +298/-0 (298 lines); hunks: -18,6 +18,8; -86,3 +88,299 @@ def run():; symbols: run, _hopper_index_case, test_sparse_index_scores_match_the_dense_scorer, dense，涉及 `run, _hopper_index_case, test_sparse_index_scores_match_the_dense_scorer`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` added +238/-0 (238 lines); hunks: -0,0 +1,238; symbols: _GraphSafeDLPack, __init__, __dlpack__, __dlpack_device__，涉及 `_GraphSafeDLPack, __init__, __dlpack__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +49/-2 (51 lines); hunks: -27,6 +27,10; -477,13 +481,20 @@ def _select(scores, k, graph_safe, destination, lengths, c...; symbols: _select, _flashinfer_select, hopper_index_topk，涉及 `_select, _flashinfer_select, hopper_index_topk`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py` added +469/-0 (469 lines); hunks: -0,0 +1,469; symbols: SparseIndexScoreKernel, __init__, __call__, kernel
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +298/-0 (298 lines); hunks: -18,6 +18,8; -86,3 +88,299 @@ def run():; symbols: run, _hopper_index_case, test_sparse_index_scores_match_the_dense_scorer, dense
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` added +238/-0 (238 lines); hunks: -0,0 +1,238; symbols: _GraphSafeDLPack, __init__, __dlpack__, __dlpack_device__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +49/-2 (51 lines); hunks: -27,6 +27,10; -477,13 +481,20 @@ def _select(scores, k, graph_safe, destination, lengths, c...; symbols: _select, _flashinfer_select, hopper_index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/_cute_dsl/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py
@@ -0,0 +1,469 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py
@@ -18,6 +18,8 @@
+from unittest.mock import patch
@@ -86,3 +88,299 @@ def run():
+def _hopper_index_case(device, tokens, heads, blocks, pages, table_width, seed):
+    """An FP8 index cache, quantized queries and a candidate pool for the Hopper scorers.
+    The page table is a permutation with a null and an out-of-range page, so a
+    scorer that addressed pages by block id instead of through the table, or
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py
@@ -0,0 +1,238 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/sparse_index_scores.py` added +469/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` added +238/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +49/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/_cute_dsl/__init__.py` added +19/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_cute_dsl/__init__.py` added +19/-0
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +298/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1719 - fix(dsv41): stop recompiling the sparse index scorer per prefill chunk

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1719
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`；关联提交 `c2c0730670b8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+153/-32，可读 patch 252 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +102/-3 (105 lines); hunks: -155,12 +155,13 @@ def test_sparse_index_scores_match_the_dense_scorer(blocks...; -218,6 +219,104 @@ def sparse(field):; symbols: test_sparse_index_scores_match_the_dense_scorer, sparse, test_sparse_index_scores_compile_once_across_table_and_pool_widths, one_row，涉及 `test_sparse_index_scores_match_the_dense_scorer, sparse, test_sparse_index_scores_compile_once_across_table_and_pool_widths`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` modified +51/-29 (80 lines); hunks: -49,26 +49,52 @@ def __dlpack_device__(self):; -87,11 +113,11 @@ def sparse_index_scores_supported(queries, weights, table,...; symbols: __dlpack_device__, _to_cute, _specialised, _kernel，涉及 `__dlpack_device__, _to_cute, _specialised`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +102/-3 (105 lines); hunks: -155,12 +155,13 @@ def test_sparse_index_scores_match_the_dense_scorer(blocks...; -218,6 +219,104 @@ def sparse(field):; symbols: test_sparse_index_scores_match_the_dense_scorer, sparse, test_sparse_index_scores_compile_once_across_table_and_pool_widths, one_row
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` modified +51/-29 (80 lines); hunks: -49,26 +49,52 @@ def __dlpack_device__(self):; -87,11 +113,11 @@ def sparse_index_scores_supported(queries, weights, table,...; symbols: __dlpack_device__, _to_cute, _specialised, _kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py
@@ -155,12 +155,13 @@ def test_sparse_index_scores_match_the_dense_scorer(blocks, pages, table_width):
-    # The op contract admits noncontiguous table and candidate views; the
-    # scorer compiles compact layouts, so those stay on the dense path.
+    # The op contract admits any table and candidate view. The scorer's
+    # dynamic layouts express a row stride but not a column one, so a view
+    # sliced to fewer columns is served and one striding along the row is not.
-    assert not cute_dsl.sparse_index_scores_supported(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py
@@ -49,26 +49,52 @@ def __dlpack_device__(self):
-def _to_cute(tensor, dynamic_rows, align):
-    """Wrap a torch tensor for CuTe, leaving only the row count dynamic.
+def _to_cute(tensor, dynamic, align):
+    """Wrap a torch tensor for CuTe with the requested specialisation.
-    Every other extent stays static so the candidate width and table width
-    become compile-time tile counts, and every stride is compiled in as well;
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py` modified +102/-3
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/cute_dsl.py` modified +51/-29
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1702 - fix(kernel): remove deepgemm BF16 JIT patch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1702
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；关联提交 `e513e9274c67`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+1/-352，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +0/-5 (5 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +0/-5 (5 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5 (5 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +0/-5 (5 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +0/-5 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +0/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +0/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deep_gemm.py` modified +0/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +0/-5
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1699 - refactor(kernel): consolidate attention selection traits

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1699
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`；关联提交 `e863a93685a5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 49 个文件，+585/-459，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +48/-48 (96 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +38/-40 (78 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` modified +28/-29 (57 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` modified +23/-21 (44 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +48/-48 (96 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +38/-40 (78 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` modified +28/-29 (57 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` modified +23/-21 (44 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py` modified +18/-18 (36 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py` modified +48/-48; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py` modified +38/-40; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py` modified +28/-29; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` modified +23/-21; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kda/gluon.py` modified +18/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mha/gluon.py` modified +17/-17
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1715 - feat(pd): capture prefill CUDA graphs on the prefill role

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1715
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`；关联提交 `7123b850a2f2`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+191/-18，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2 (6 lines)；`test/ci_system/test_deepseek_v41_pd_launcher.py` modified +3/-0 (3 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +5/-3 (8 lines)；`python/tokenspeed/runtime/utils/server_args.py` modified +11/-7 (18 lines)。
- 代码 diff 细节:
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2 (6 lines)
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +3/-0 (3 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +5/-3 (8 lines)
  - `python/tokenspeed/runtime/utils/server_args.py` modified +11/-7 (18 lines)
  - `python/tokenspeed/runtime/execution/forward_step.py` modified +10/-4 (14 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2; `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +5/-3; `python/tokenspeed/runtime/utils/server_args.py` modified +11/-7; `python/tokenspeed/runtime/execution/forward_step.py` modified +10/-4
- 验证与风险: 选中的变更文件包含测试 `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1701 - refactor(kernel): clean up dsv4 mega moe apis

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1701
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`；关联提交 `828b34272a20`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 40 个文件，+952/-991，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16 (28 lines)；`test/runtime/test_deepseek_v4_config.py` modified +126/-73 (199 lines)；`test/runtime/test_deepseek_v4_mega_moe.py` modified +34/-39 (73 lines)；`test/runtime/test_deepseek_v41_model.py` modified +38/-10 (48 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16 (28 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +126/-73 (199 lines)
  - `test/runtime/test_deepseek_v4_mega_moe.py` modified +34/-39 (73 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +38/-10 (48 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +126/-73; `test/runtime/test_deepseek_v4_mega_moe.py` modified +34/-39; `test/runtime/test_deepseek_v41_model.py` modified +38/-10
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1742 - ci(amd-kernel): Group DeepSeek V4.1 MXFP8 GEMM benchmarks by model

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1742
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；关联提交 `e60df80f69bd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+297/-224，可读 patch 543 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` added +295/-0 (295 lines); hunks: -0,0 +1,295。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` added +295/-0 (295 lines); hunks: -0,0 +1,295
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json
@@ -0,0 +1,295 @@
+{
+  "schema_version": 1,
+  "cases": [
+    {
+      "id": "dsv41_flash.gemm.mm/gluon_mm_mxfp8_gfx950/wq_a_wkv-m1024-n1792-k5120-mxfp8-bfloat16",
+      "comparison_epoch": 1,
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` added +295/-0
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/test_benchmark_ci.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1748 - ci: turn on dspark for dsv4.1 ci

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1748
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`；关联提交 `162de66c7166`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+15/-8，可读 patch 76 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:。
- 代码 diff 细节:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:
- 关键代码摘录:

```diff
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -1,5 +1,5 @@
-name: eval-deepseek-v4.1-flash-gsm8k-amd
+name: eval-deepseek-v4.1-flash-dspark-gsm8k-amd
@@ -16,6 +16,7 @@ server:
+    --speculative-algorithm DSPARK
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml
@@ -1,5 +1,5 @@
-name: eval-deepseek-v4.1-flash-gsm8k
+name: eval-deepseek-v4.1-flash-dspark-gsm8k
@@ -16,6 +16,7 @@ server:
+    --speculative-algorithm DSPARK
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1
- 验证与风险: diff 自带测试面 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1794 - perf(dsv41): stop recompiling compressor_metadata on every prefill chunk

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1794
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `6cb384bef40e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+48/-4，可读 patch 66 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +42/-0 (42 lines); hunks: -1250,6 +1250,48 @@ def prepare():; symbols: prepare, test_compressor_metadata_table_width_does_not_recompile, run，涉及 `prepare, test_compressor_metadata_table_width_does_not_recompile, run`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +6/-4 (10 lines); hunks: -3046,10 +3046,12 @@ def _compressor_metadata(; symbols: _compressor_metadata，涉及 `_compressor_metadata`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +42/-0 (42 lines); hunks: -1250,6 +1250,48 @@ def prepare():; symbols: prepare, test_compressor_metadata_table_width_does_not_recompile, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +6/-4 (10 lines); hunks: -3046,10 +3046,12 @@ def _compressor_metadata(; symbols: _compressor_metadata
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -1250,6 +1250,48 @@ def prepare():
+def test_compressor_metadata_table_width_does_not_recompile():
+    """Chunked prefill widens the tail table every chunk; the kernel must not
+    key its compile cache on the table geometry."""
+    if not torch.cuda.is_available():
+        pytest.skip("requires CUDA/ROCm")
+    def run(rows, width):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3046,10 +3046,12 @@ def _compressor_metadata(
-    TR: tl.constexpr,
-    TC: tl.constexpr,
-    TS0: tl.constexpr,
-    TS1: tl.constexpr,
+    # Table geometry grows with every prefill chunk; a constexpr here would
+    # recompile the kernel once per chunk.
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +42/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +6/-4
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1737 - feat(dsa): select top-k rows on Hopper with a CuTe DSL DeepSelect kernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1737
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；关联提交 `44784d5394a4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+1646/-59，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +39/-44 (83 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_cute_dsl/__init__.py` added +21/-0 (21 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +4/-3 (7 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +39/-44 (83 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_cute_dsl/__init__.py` added +21/-0 (21 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +4/-3 (7 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +39/-44; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_cute_dsl/__init__.py` added +21/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +4/-3
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_cute_dsl/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1509 - feat(memory): reserve the CUDA-graph pools in the KV cache budget

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1509
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `b121eb089097`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 49 个文件，+3559/-240，可读 patch 4927 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -854,6 +854,11 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_checkpoint_model_config_and_no_draft_paged_attention，涉及 `test_checkpoint_model_config_and_no_draft_paged_attention`；`test/runtime/test_deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -400,6 +400,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; -447,6 +448,7 @@ def test_real_server_args_prepare_cache_pool_and_backend(run...; symbols: test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend，涉及 `test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend`；`test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -830,7 +830,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`test/runtime/test_deepseek_v4_config.py` modified +2/-0 (2 lines); hunks: -299,6 +299,7 @@ def _v4_recipe(; -6865,6 +6866,7 @@ def test_v4_pd_recipe_and_readiness_follow_cache_producers():; symbols: _v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers，涉及 `_v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -854,6 +854,11 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_checkpoint_model_config_and_no_draft_paged_attention
  - `test/runtime/test_deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -400,6 +400,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; -447,6 +448,7 @@ def test_real_server_args_prepare_cache_pool_and_backend(run...; symbols: test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -830,7 +830,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `test/runtime/test_deepseek_v4_config.py` modified +2/-0 (2 lines); hunks: -299,6 +299,7 @@ def _v4_recipe(; -6865,6 +6866,7 @@ def test_v4_pd_recipe_and_readiness_follow_cache_producers():; symbols: _v4_recipe, test_v4_pd_recipe_and_readiness_follow_cache_producers
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines); hunks: -142,6 +142,7 @@ def _recipe(device):; symbols: _recipe
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -854,6 +854,11 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(
+            graph_reserve_bytes=0,
+            probe_batch_rows=None,
+            profiled_cache_bytes=None,
+            reuse_target_backend=None,
+            reuse_draft_backend=None,
diff -- test/runtime/test_deepseek_v41_config.py
@@ -400,6 +400,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(runtime_config, overlap
+        probe_batch_rows=None,
@@ -447,6 +448,7 @@ def test_real_server_args_prepare_cache_pool_and_backend(runtime_config, overlap
+        probe_batch_rows=None,
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -830,7 +830,7 @@ def forward(ctx, input_ids, positions, **kwargs):
-    executor._autotune()
+    executor.autotune()
diff -- test/runtime/test_deepseek_v4_config.py
@@ -299,6 +299,7 @@ def _v4_recipe(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +5/-0; `test/runtime/test_deepseek_v41_config.py` modified +2/-0; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1; `test/runtime/test_deepseek_v4_config.py` modified +2/-0; `test/runtime/test_deepseek_v41_cache.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +164/-74; `python/tokenspeed/runtime/layers/attention/registry.py` modified +84/-10; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +78/-6
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1774 - feat(plugins): load out-of-tree models through entry points and model profiles (RFC 0001)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1774
- 状态/时间: merged / 2026-09-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `f96e7e02c01c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 69 个文件，+3674/-362，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +10/-3 (13 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +4/-1 (5 lines)；`test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/layers/attention/kv_cache/factory.py` modified +269/-161 (430 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +10/-3 (13 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +4/-1 (5 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/layers/attention/kv_cache/factory.py` modified +269/-161 (430 lines)
  - `python/tokenspeed/runtime/layers/attention/registry.py` modified +183/-53 (236 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +10/-3; `test/runtime/test_deepseek_v41_cache.py` modified +4/-1; `test/runtime/test_deepseek_v4_config.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/factory.py` modified +269/-161; `python/tokenspeed/runtime/layers/attention/registry.py` modified +183/-53; `python/tokenspeed/runtime/configs/model_config.py` modified +85/-14; `python/tokenspeed/runtime/configs/model_profile.py` added +98/-0; `python/tokenspeed/runtime/execution/model_executor.py` modified +33/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1814 - perf(dsv41): stop recompiling compressor_pool for every prefill length

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1814
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `66d5f3b6e833`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+75/-8，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +36/-6 (42 lines); hunks: -28,6 +28,7; -1000,6 +1001,40 @@ def test_compressor_fused_norm_preserves_pooled_bf16_boun...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, run, _native_available，涉及 `test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, run`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +3/-1 (4 lines); hunks: -1285,7 +1285,9 @@ def _compressor_pool(; symbols: _compressor_pool，涉及 `_compressor_pool`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +36/-6 (42 lines); hunks: -28,6 +28,7; -1000,6 +1001,40 @@ def test_compressor_fused_norm_preserves_pooled_bf16_boun...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, run, _native_available
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +3/-1 (4 lines); hunks: -1285,7 +1285,9 @@ def _compressor_pool(; symbols: _compressor_pool
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -28,6 +28,7 @@
+from utils import assert_no_triton_compile
@@ -1000,6 +1001,40 @@ def test_compressor_fused_norm_preserves_pooled_bf16_boundary(device):
+def test_compressor_pool_token_count_does_not_recompile(device):
+    """Every prefill brings a new token count; the kernel must not key its
+    compile cache on the row count."""
+    tail = torch.randn(5, 2, 2, 512, device=device)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -1285,7 +1285,9 @@ def _compressor_pool(
-    N: tl.constexpr,
+    # The row count is the forward's token count; a constexpr here would
+    # recompile the kernel for every new prefill length.
+    N,
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +36/-6
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +3/-1
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1815 - ci(amd): reuse cached model weights and tokenizers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1815
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`；关联提交 `2134aaab9d96`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+48/-13，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines)。
- 代码 diff 细节:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1844 - feat(dsv41): support vit batching

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1844
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py`；关联提交 `b9544177b196`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+557/-62，可读 patch 728 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19 (127 lines); hunks: -23,6 +23,7; -34,7 +35,9; symbols: __init__, forward，涉及 `__init__, forward`；`test/runtime/test_deepseek_v41_vision.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: _model, _item, test_batch_limits_and_order, encode，涉及 `_model, _item, test_batch_limits_and_order`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19 (127 lines); hunks: -23,6 +23,7; -34,7 +35,9; symbols: __init__, forward
  - `test/runtime/test_deepseek_v41_vision.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: _model, _item, test_batch_limits_and_order, encode
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_vision.py
@@ -23,6 +23,7 @@
+from itertools import accumulate
@@ -34,7 +35,9 @@
+from tokenspeed.runtime.multimodal.encoder_batching import pack_encoder_batches
+from tokenspeed.runtime.utils.env import envs
@@ -112,7 +115,11 @@ def __init__(
-            dim, eps=1e-6, elementwise_affine=True, device=None, dtype=torch.float32
diff -- test/runtime/test_deepseek_v41_vision.py
@@ -0,0 +1,224 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19
  - tests: `test/runtime/test_deepseek_v41_vision.py` added +224/-0
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_encoder_batching.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1821 - perf(kernel): stop recompiling kernels on per-batch compile-time parameters

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1821
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `d1e917380025`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 22 个文件，+1158/-100，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +51/-18 (69 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/triton.py` modified +12/-4 (16 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton.py` modified +9/-7 (16 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/triton.py` modified +8/-4 (12 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +51/-18 (69 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/triton.py` modified +12/-4 (16 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton.py` modified +9/-7 (16 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/triton.py` modified +8/-4 (12 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` modified +6/-2 (8 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +51/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/triton.py` modified +12/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton.py` modified +9/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/triton.py` modified +8/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/triton.py` modified +6/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/rmha/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1842 - fix(kernel): pass the remaining per-batch kernel parameters at runtime

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1842
- 状态/时间: merged / 2026-09-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `1070c655eaed`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+749/-122，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` modified +12/-11 (23 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +12/-11 (23 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +8/-7 (15 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +9/-3 (12 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` modified +12/-11 (23 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +12/-11 (23 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +8/-7 (15 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +9/-3 (12 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` modified +12/-11; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +12/-11; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +8/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +9/-3
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1868 - fix(kernel): stop dsv41 address kernels recompiling on page-table geometry

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1868
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `f69da88adb3e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+79/-5，可读 patch 126 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-4 (8 lines); hunks: -2837,7 +2837,7 @@ def decode_rows(; -2913,7 +2913,7 @@ def decode_window(; symbols: decode_rows, _decode_window_kernel, decode_window, _global_slots_kernel，涉及 `decode_rows, _decode_window_kernel, decode_window`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-4 (8 lines); hunks: -2837,7 +2837,7 @@ def decode_rows(; -2913,7 +2913,7 @@ def decode_window(; symbols: decode_rows, _decode_window_kernel, decode_window, _global_slots_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -2837,7 +2837,7 @@ def decode_rows(
-@triton.jit
+@triton.jit(do_not_specialize=["SW", "SS", "SC", "TABLE_ROWS"])
@@ -2913,7 +2913,7 @@ def decode_window(
-@triton.jit(do_not_specialize=["N"])
+@triton.jit(do_not_specialize=["N", "TR", "TC", "TS0", "TS1"])
@@ -2981,7 +2981,7 @@ def global_slots(rows, positions, requests, table, ratio, pages):
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-4
- 验证与风险: diff 自带测试面 `tokenspeed-kernel/test/ops/test_batch_shape_recompiles.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1870 - perf(cache): expand page x field zero ranges on the device

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1870
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `dbbe05cd1a26`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 14 个文件，+400/-61，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-1 (5 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +2/-1 (3 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-1 (5 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-1 (3 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1863 - perf(dsv41): skip decoder work for incomplete prefill chunks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1863
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` 等 11 个文件；关联提交 `cb127fde197a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 39 个文件，+1842/-173，可读 patch 3184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21 (65 lines); hunks: -809,6 +809,18 @@ def _kernel_attn_sink(self):; -834,6 +846,9 @@ def forward(; symbols: _kernel_attn_sink, _write_global_kv, forward，涉及 `_kernel_attn_sink, _write_global_kv, forward`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9 (28 lines); hunks: -210,6 +210,8 @@ class DeepseekV41AttentionBackend(AttentionBackend):; -671,20 +673,27 @@ def _build_decoder_view(; symbols: DeepseekV41AttentionBackend, __init__, _build_decoder_view，涉及 `DeepseekV41AttentionBackend, __init__, _build_decoder_view`；`test/runtime/test_deepseek_v41_model.py` modified +54/-15 (69 lines); hunks: -57,6 +57,7; -189,6 +190,12 @@ def _ctx(backend, tokens, mode):; symbols: _ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes, observe_qkv，涉及 `_ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes`；`test/runtime/test_deepseek_v41_cache.py` modified +50/-15 (65 lines); hunks: -570,14 +570,20 @@ def test_write_global_masks_rows_below_the_replay_floor(mo...; -608,10 +614,29 @@ def test_decoder_view_is_the_identity_for_decode_and_compl...; symbols: test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window, test_decoder_view_preserves_compute_rows_without_open_chunk_logits，涉及 `test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21 (65 lines); hunks: -809,6 +809,18 @@ def _kernel_attn_sink(self):; -834,6 +846,9 @@ def forward(; symbols: _kernel_attn_sink, _write_global_kv, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9 (28 lines); hunks: -210,6 +210,8 @@ class DeepseekV41AttentionBackend(AttentionBackend):; -671,20 +673,27 @@ def _build_decoder_view(; symbols: DeepseekV41AttentionBackend, __init__, _build_decoder_view
  - `test/runtime/test_deepseek_v41_model.py` modified +54/-15 (69 lines); hunks: -57,6 +57,7; -189,6 +190,12 @@ def _ctx(backend, tokens, mode):; symbols: _ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes, observe_qkv
  - `test/runtime/test_deepseek_v41_cache.py` modified +50/-15 (65 lines); hunks: -570,14 +570,20 @@ def test_write_global_masks_rows_below_the_replay_floor(mo...; -608,10 +614,29 @@ def test_decoder_view_is_the_identity_for_decode_and_compl...; symbols: test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window, test_decoder_view_preserves_compute_rows_without_open_chunk_logits
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +59/-3 (62 lines); hunks: -1563,22 +1563,45 @@ def test_dspark_anchors_pick_last_accepted_verify_rows(d...; -1626,3 +1649,36 @@ def test_dspark_block_expands_anchors_and_window_addressi...; symbols: test_dspark_anchors_pick_last_accepted_verify_rows, test_dspark_block_expands_anchors_and_window_addressing, test_dspark_sparse_outputs_preserve_inactive_rows_without_recompile, run
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -809,6 +809,18 @@ def _kernel_attn_sink(self):
+    def _write_global_kv(self, hidden_states, positions, requests, backend, mode):
+        if self.compressor is None:
+            return
+        latent, row_positions, row_requests = self.compressor(
+            hidden_states, self.layer_id, positions, requests, backend, mode
+        )
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -210,6 +210,8 @@ class DeepseekV41AttentionBackend(AttentionBackend):
+    skips_incomplete_prefill_outputs = True
@@ -671,20 +673,27 @@ def _build_decoder_view(
-        its prompt keeps its last ``window`` rows and any other chunk keeps one
-        row (its logits are discarded, and one row per request keeps the
-        sampler's row contract). Decode rows are all kept. The scheduler never
-        leaves a final chunk shorter than the window, so a kept tail is the
diff -- test/runtime/test_deepseek_v41_model.py
@@ -57,6 +57,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +19/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +15/-8; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +14/-4
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +54/-15; `test/runtime/test_deepseek_v41_cache.py` modified +50/-15; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +59/-3
- 验证与风险: diff 自带测试面 `test/runtime/distributed/test_draft_moe_capture_global_bs.py`, `test/runtime/execution/test_draft_target_wiring.py`, `test/runtime/models/test_qwen3_moe_models.py`, `test/runtime/sampling/test_mixed_batch_sampling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1421 - perf(autotune): tune exact decode shapes and refresh GEMM routes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1421
- 状态/时间: merged / 2026-10-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `d3454dba1011`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 80 个文件，+3182/-4973，可读 patch 9181 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +16/-3 (19 lines); hunks: -752,8 +752,9 @@ def test_autotune_passes_engram_views_and_resets_dummy_inputs(; -809,6 +810,10 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner, forward，涉及 `test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner, forward`；`python/tokenspeed/runtime/execution/model_executor.py` modified +86/-48 (134 lines); hunks: -28,10 +28,12; -170,6 +172,37 @@ def _cache_arena_attr(pool, name: str, default):; symbols: _cache_arena_attr, _autotune_cache_key, ModelExecutorConfig, from_server_args，涉及 `_cache_arena_attr, _autotune_cache_key, ModelExecutorConfig`；`python/tokenspeed/runtime/layers/dense/unquant.py` modified +6/-3 (9 lines); hunks: -21,8 +21,8; -77,7 +77,10 @@ def apply(; symbols: apply，涉及 `apply`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +0/-9 (9 lines); hunks: -92,7 +92,6; -1669,14 +1668,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +16/-3 (19 lines); hunks: -752,8 +752,9 @@ def test_autotune_passes_engram_views_and_resets_dummy_inputs(; -809,6 +810,10 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: test_autotune_passes_engram_views_and_resets_dummy_inputs, tuner, forward
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +86/-48 (134 lines); hunks: -28,10 +28,12; -170,6 +172,37 @@ def _cache_arena_attr(pool, name: str, default):; symbols: _cache_arena_attr, _autotune_cache_key, ModelExecutorConfig, from_server_args
  - `python/tokenspeed/runtime/layers/dense/unquant.py` modified +6/-3 (9 lines); hunks: -21,8 +21,8; -77,7 +77,10 @@ def apply(; symbols: apply
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +0/-9 (9 lines); hunks: -92,7 +92,6; -1669,14 +1668,6 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/routed_gemv.py` deleted +0/-1107 (1107 lines); hunks: -1,1107 +0,0; symbols: _usable_in_capture, _mark_warmed, _skinny_config, cute_dsl_skinny_gemv
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -752,8 +752,9 @@ def test_autotune_passes_engram_views_and_resets_dummy_inputs(
-    def tuner():
+    def tuner(*, tune_mode, tuning_buckets, round_up):
+        assert (tune_mode, tuning_buckets, round_up) == (True, None, None)
@@ -809,6 +810,10 @@ def forward(ctx, input_ids, positions, **kwargs):
+        world_group=(),
+        global_rank=0,
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -28,10 +28,12 @@
-import torch.distributed as dist
+    autotune_cache_path,
+    load_autotune_cache,
+    save_autotune_cache,
@@ -170,6 +172,37 @@ def _cache_arena_attr(pool, name: str, default):
+def _autotune_cache_key(
diff -- python/tokenspeed/runtime/layers/dense/unquant.py
@@ -21,8 +21,8 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +16/-3
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +86/-48; `python/tokenspeed/runtime/layers/dense/unquant.py` modified +6/-3; `python/tokenspeed/runtime/models/kimi_k3.py` modified +0/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/routed_gemv.py` deleted +0/-1107; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer/moe_tactic_sweep.py` deleted +0/-474; `tokenspeed-kernel/python/tokenspeed_kernel/ops/tuning.py` modified +283/-188
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1885 - chore(server-args): default gpu_memory_utilization to 0.95 at every world size

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1885
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`；关联提交 `2f45e96abfb3`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 36 个文件，+49/-62，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2 (6 lines)；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines)；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines)；`python/tokenspeed/runtime/utils/server_args.py` modified +2/-11 (13 lines)。
- 代码 diff 细节:
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2 (6 lines)
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines)
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines)
  - `python/tokenspeed/runtime/utils/server_args.py` modified +2/-11 (13 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +4/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1
  - runtime: `python/tokenspeed/runtime/utils/server_args.py` modified +2/-11
- 验证与风险: 选中的变更文件包含测试 `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1971 - refactor(linear): select V4.1 FP8 methods during construction

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1971
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `408f926466b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+445/-119，可读 patch 812 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60 (128 lines); hunks: -193,7 +193,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; -205,7 +205,7 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None...; symbols: v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config，涉及 `v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30 (42 lines); hunks: -38,9 +38,9; -67,9 +67,10; symbols: forward, _load_projection_scale, engram_reduce_lane_width, __init__，涉及 `forward, _load_projection_scale, engram_reduce_lane_width`；`test/runtime/test_deepseek_v41_model.py` modified +106/-17 (123 lines); hunks: -77,7 +77,6; -432,23 +431,31 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference，涉及 `test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference`；`test/runtime/test_deepseek_v41_engram.py` modified +13/-4 (17 lines); hunks: -46,7 +46,9; -340,7 +342,7 @@ def _model(device, quant_config):; symbols: _model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata，涉及 `_model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60 (128 lines); hunks: -193,7 +193,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; -205,7 +205,7 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None...; symbols: v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30 (42 lines); hunks: -38,9 +38,9; -67,9 +67,10; symbols: forward, _load_projection_scale, engram_reduce_lane_width, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +106/-17 (123 lines); hunks: -77,7 +77,6; -432,23 +431,31 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference
  - `test/runtime/test_deepseek_v41_engram.py` modified +13/-4 (17 lines); hunks: -46,7 +46,9; -340,7 +342,7 @@ def _model(device, quant_config):; symbols: _model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -193,7 +193,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
-    """Return a lossless per-row scale configuration from checkpoint 32x32 FP8."""
+    """Select V4.1 dense loading/execution with lossless 1x32 runtime scales."""
@@ -205,7 +205,7 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None) -> Mxfp8Config | N
-    return Mxfp8Config(
+    return _V41Fp8Config(
@@ -214,6 +214,15 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None) -> Mxfp8Config | N
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -38,9 +38,9 @@
-* wkv uses the existing quantized ReplicatedLinear and its normal post-load
-  processing. Its 32x32 scales are repeated across output rows as 1x32 MXFP8
-  scales, losslessly; no weight values are expanded or requantized.
+* wkv uses the caller-selected V4.1 Linear method for checkpoint scale
+  expansion, hardware storage and post-load preparation. Engram owns the
+  embedding loader and projection aliases, not a second projection loader.
diff -- test/runtime/test_deepseek_v41_model.py
@@ -77,7 +77,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +106/-17; `test/runtime/test_deepseek_v41_engram.py` modified +13/-4
- 验证与风险: diff 自带测试面 `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_linear_method_construction.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1916 - feat(spec): draft-tree speculative decoding

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1916
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `338f6df46f1e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 80 个文件，+5251/-205，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +20/-0 (20 lines)；`python/tokenspeed/runtime/layers/attention/linear/causal_conv1d.py` modified +192/-0 (192 lines)；`python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +106/-0 (106 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +102/-2 (104 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +20/-0 (20 lines)
  - `python/tokenspeed/runtime/layers/attention/linear/causal_conv1d.py` modified +192/-0 (192 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +106/-0 (106 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +102/-2 (104 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` added +84/-0 (84 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +20/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/linear/causal_conv1d.py` modified +192/-0; `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +106/-0; `python/tokenspeed/runtime/execution/model_executor.py` modified +102/-2; `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` added +84/-0; `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +77/-3; `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +54/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1969 - ci(amd-kernel): Retune gfx950 kernel benchmark regression budgets

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1969
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；关联提交 `7e2f1deb3cf8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 11 个文件，+94/-42，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +11/-11 (22 lines)；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +9/-9 (18 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +11/-11 (22 lines)
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +9/-9 (18 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +11/-11; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +9/-9
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1953 - feat(drafter): multi-depth MTP under attention DP, layerwise PD and DSA k-row draft metadata

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1953
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`；关联提交 `22c217e406b4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 26 个文件，+769/-114，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +34/-15 (49 lines)；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +7/-1 (8 lines)；`test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +34/-15 (49 lines)
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +7/-1 (8 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +34/-15; `test/runtime/test_deepseek_v4_config.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1956 - feat(pp): MTP speculation on a pipeline prefill server

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1956
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `29a11d6fb350`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 29 个文件，+1514/-118，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +79/-27 (106 lines)；`python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +41/-8 (49 lines)；`python/tokenspeed/runtime/layers/attention/registry.py` modified +21/-9 (30 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +79/-27 (106 lines)
  - `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +41/-8 (49 lines)
  - `python/tokenspeed/runtime/layers/attention/registry.py` modified +21/-9 (30 lines)
  - `python/tokenspeed/runtime/models/base/causal_lm.py` modified +25/-3 (28 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +79/-27; `python/tokenspeed/runtime/models/kimi_k3_nextn.py` modified +41/-8; `python/tokenspeed/runtime/layers/attention/registry.py` modified +21/-9; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +25/-3; `python/tokenspeed/runtime/models/deepseek_v4_next.py` modified +21/-3; `python/tokenspeed/runtime/models/longcat_flash.py` modified +6/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1958 - feat(logprobs): SGLang-dialect prompt (input) logprobs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1958
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `a704cea02348`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 45 个文件，+2300/-434，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/layers/logits_processor.py` modified +136/-266 (402 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +104/-6 (110 lines)；`python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-0 (3 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +136/-266 (402 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +104/-6 (110 lines)
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-0 (3 lines)
  - `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +203/-11 (214 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/logits_processor.py` modified +136/-266; `python/tokenspeed/runtime/execution/model_executor.py` modified +104/-6; `python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-0; `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +203/-11; `python/tokenspeed/runtime/engine/scheduler_utils.py` modified +83/-2; `python/tokenspeed/runtime/engine/input_processor.py` modified +58/-15
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1978 - feat(numerics): rl-bitwise reproduces the trainer's operation order; in-switch all-reduce

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1978
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `00b613a3bcd3`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 111 个文件，+6162/-485，可读 patch 9279 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -1706,7 +1706,7 @@ def test_deepseek_v4_model_config_uses_mla_runtime_metadat...; -1746,7 +1746,7 @@ def test_deepseek_v4_nextn_architecture_uses_v4_runtime_me...; symbols: test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata，涉及 `test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata`；`test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines); hunks: -360,7 +360,7 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scal...; symbols: test_model_config_uses_nested_mla_dims_without_yarn_scale，涉及 `test_model_config_uses_nested_mla_dims_without_yarn_scale`；`python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20 (108 lines); hunks: -36,6 +36,7; -292,6 +293,42 @@ def torch_native_fused_topk(; symbols: TopKOutputFormat, torch_native_fused_topk, torch_router_topk, grouped_topk_gpu，涉及 `TopKOutputFormat, torch_native_fused_topk, torch_router_topk`；`python/tokenspeed/runtime/configs/numerics.py` modified +85/-5 (90 lines); hunks: -34,13 +34,70; -48,6 +105,7 @@ def require_verified_numerics(; symbols: require_verified_numerics，涉及 `require_verified_numerics`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -1706,7 +1706,7 @@ def test_deepseek_v4_model_config_uses_mla_runtime_metadat...; -1746,7 +1746,7 @@ def test_deepseek_v4_nextn_architecture_uses_v4_runtime_me...; symbols: test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata
  - `test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines); hunks: -360,7 +360,7 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scal...; symbols: test_model_config_uses_nested_mla_dims_without_yarn_scale
  - `python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20 (108 lines); hunks: -36,6 +36,7; -292,6 +293,42 @@ def torch_native_fused_topk(; symbols: TopKOutputFormat, torch_native_fused_topk, torch_router_topk, grouped_topk_gpu
  - `python/tokenspeed/runtime/configs/numerics.py` modified +85/-5 (90 lines); hunks: -34,13 +34,70; -48,6 +105,7 @@ def require_verified_numerics(; symbols: require_verified_numerics
  - `python/tokenspeed/runtime/models/longcat_flash.py` modified +61/-17 (78 lines); hunks: -33,6 +33,7; -230,7 +231,7 @@ def __init__(self, config: _PretrainedConfig, prefix: str =...; symbols: __init__, forward, _apply_zero_experts
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -1706,7 +1706,7 @@ def test_deepseek_v4_model_config_uses_mla_runtime_metadata(self):
-        configure_deepseek_v4_attention(model_config)
+        configure_deepseek_v4_attention(model_config, ServerArgs(model="x"))
@@ -1746,7 +1746,7 @@ def test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata(self):
-        configure_deepseek_v4_attention(model_config)
+        configure_deepseek_v4_attention(model_config, ServerArgs(model="x"))
diff -- test/runtime/test_deepseek_v41_config.py
@@ -360,7 +360,7 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scale(runtime_config):
-    configure_deepseek_v41_attention(model)
+    configure_deepseek_v41_attention(model, ServerArgs(model="x"))
diff -- python/tokenspeed/runtime/layers/moe/topk.py
@@ -36,6 +36,7 @@
+from tokenspeed.runtime.utils.env import global_server_args_dict
@@ -292,6 +293,42 @@ def torch_native_fused_topk(
+def torch_router_topk(
+    router_logits: torch.Tensor,
+    correction_bias: torch.Tensor,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +2/-2; `test/runtime/test_deepseek_v41_config.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20; `python/tokenspeed/runtime/configs/numerics.py` modified +85/-5; `python/tokenspeed/runtime/models/longcat_flash.py` modified +61/-17; `python/tokenspeed/runtime/layers/rotary_embedding.py` modified +57/-4; `python/tokenspeed/runtime/layers/logits_processor.py` modified +44/-8; `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +41/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1976 - feat(mla): head-TP, LM-head TP and TP-batch-invariant layouts for attention-DP decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1976
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `0a3d13915aa1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 75 个文件，+3367/-257，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +7/-4 (11 lines)；`test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +7/-4 (11 lines)
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +7/-4
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0; `test/runtime/test_deepseek_v4_config.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1979 - feat(qcp): query-context-parallel prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1979
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_engram.py` 等 8 个文件；关联提交 `1f767364c953`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 168 个文件，+5536/-1176，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-1 (8 lines)；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-6 (8 lines)；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-2 (5 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +13/-1 (14 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-1 (8 lines)
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-6 (8 lines)
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-2 (5 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +13/-1 (14 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +5/-9 (14 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-6; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-2
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +13/-1; `test/runtime/test_deepseek_v4_config.py` modified +5/-9; `test/runtime/test_deepseek_v41_inputs.py` modified +3/-1; `test/runtime/test_deepseek_v41_engram.py` modified +0/-1; `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1990 - fix(ci): reconcile today's merges (unit tests, native libraries)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1990
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `35dc7c2752cb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 17 个文件，+81/-13，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +4/-0 (4 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +2/-0 (2 lines)；`python/tokenspeed/runtime/execution/runtime_states.py` modified +3/-3 (6 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +4/-0 (4 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-0 (2 lines)
  - `python/tokenspeed/runtime/execution/runtime_states.py` modified +3/-3 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +4/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-0; `python/tokenspeed/runtime/execution/runtime_states.py` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1972 - fix(test): restore loading dtype on failure and update V4.1 runtime tests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1972
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `0cd4363c3a73`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+42/-24，可读 patch 189 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_model.py` modified +31/-19 (50 lines); hunks: -1344,7 +1344,13 @@ def run(request, tables, start, count, replay, prompt_len):; -1368,7 +1374,8 @@ def run(request, tables, start, count, replay, prompt_len):; symbols: run, land, context，涉及 `run, land, context`；`test/runtime/test_deepseek_v41_dspark.py` modified +6/-2 (8 lines); hunks: -384,7 +384,9 @@ def test_window_attention_kernel_matches_reference():; -833,7 +835,9 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention，涉及 `test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention`；`python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3 (8 lines); hunks: -36,11 +36,13; symbols: set_default_torch_dtype, get_model_architecture，涉及 `set_default_torch_dtype, get_model_architecture`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_model.py` modified +31/-19 (50 lines); hunks: -1344,7 +1344,13 @@ def run(request, tables, start, count, replay, prompt_len):; -1368,7 +1374,8 @@ def run(request, tables, start, count, replay, prompt_len):; symbols: run, land, context
  - `test/runtime/test_deepseek_v41_dspark.py` modified +6/-2 (8 lines); hunks: -384,7 +384,9 @@ def test_window_attention_kernel_matches_reference():; -833,7 +835,9 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention
  - `python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3 (8 lines); hunks: -36,11 +36,13; symbols: set_default_torch_dtype, get_model_architecture
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1344,7 +1344,13 @@ def run(request, tables, start, count, replay, prompt_len):
-            output_layout=ForwardOutputLayout(1, 1, 0, 1),
+            output_layout=ForwardOutputLayout.from_prefill(
+                prefix_lengths=[start],
+                input_lengths=[count],
+                prompt_lengths=[prompt_len],
+                num_decodes=0,
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -384,7 +384,9 @@ def test_window_attention_kernel_matches_reference():
-    sink = torch.full((padded_heads,), -float("inf"), device=device)
+    sink = torch.full(
+        (padded_heads,), -float("inf"), dtype=torch.float32, device=device
+    )
@@ -833,7 +835,9 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(
-    config_builder = Mock(return_value=SimpleNamespace(component=lambda cls: None))
diff -- python/tokenspeed/runtime/model_loader/utils.py
@@ -36,11 +36,13 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +31/-19; `test/runtime/test_deepseek_v41_dspark.py` modified +6/-2
  - runtime: `python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1998 - fix(epd): leave the receive pool out of the KV cache budget

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1998
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `4112f54b5855`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+345/-13，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/layers/attention/utils.py` modified +18/-6 (24 lines)；`python/tokenspeed/runtime/layers/attention/registry.py` modified +2/-0 (2 lines)；`python/tokenspeed/runtime/epd/recv_pool.py` added +56/-0 (56 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/layers/attention/utils.py` modified +18/-6 (24 lines)
  - `python/tokenspeed/runtime/layers/attention/registry.py` modified +2/-0 (2 lines)
  - `python/tokenspeed/runtime/epd/recv_pool.py` added +56/-0 (56 lines)
  - `python/tokenspeed/runtime/execution/device.py` modified +14/-2 (16 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/utils.py` modified +18/-6; `python/tokenspeed/runtime/layers/attention/registry.py` modified +2/-0; `python/tokenspeed/runtime/epd/recv_pool.py` added +56/-0; `python/tokenspeed/runtime/execution/device.py` modified +14/-2; `python/tokenspeed/runtime/epd/prefill_admission.py` modified +4/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2002 - test(amd-kernel): trim duplicate and low-value AMD kernel tests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2002
- 状态/时间: merged / 2026-10-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；关联提交 `cb911889ceb8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 22 个文件，+226/-1161，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +0/-22 (22 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +0/-22 (22 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +0/-22
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2030 - feat(amd): support DeepSeek V4.1 Flash with Gluon Petit

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2030
- 状态/时间: merged / 2026-10-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `31021d0f2937`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+166/-35，可读 patch 384 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20 (75 lines); hunks: -1104,13 +1104,20 @@ def __init__(; -1165,23 +1172,28 @@ def forward(self, hidden_states, pre_mix, positions, ima...; symbols: __init__, forward, _forward_ffn, _ced_decoder_start，涉及 `__init__, forward, _forward_ffn`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20 (75 lines); hunks: -1104,13 +1104,20 @@ def __init__(; -1165,23 +1172,28 @@ def forward(self, hidden_states, pre_mix, positions, ima...; symbols: __init__, forward, _forward_ffn, _ced_decoder_start
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1104,13 +1104,20 @@ def __init__(
+        if hidden_states.shape[0] == 0:
+            self._forward_ffn(hidden_states[:, 0, :], image_mask, ctx)
+            return hidden_states, pre_mix
+            if self.ffn.owns_ep_communication:
+                self._forward_ffn(
+                    x[:0], None if image_mask is None else image_mask[:0], ctx
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1940 - perf(memory): reserve the startup residue, restore the tuning stack limit, drop the multimodal 0.9 clamp

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1940
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_config.py`；关联提交 `bc4f5c2d352e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+474/-95，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_config.py` modified +21/-0 (21 lines)；`python/tokenspeed/runtime/configs/model_config.py` modified +0/-13 (13 lines)；`python/tokenspeed/runtime/layers/attention/utils.py` modified +5/-3 (8 lines)；`python/tokenspeed/runtime/execution/device.py` modified +55/-20 (75 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_config.py` modified +21/-0 (21 lines)
  - `python/tokenspeed/runtime/configs/model_config.py` modified +0/-13 (13 lines)
  - `python/tokenspeed/runtime/layers/attention/utils.py` modified +5/-3 (8 lines)
  - `python/tokenspeed/runtime/execution/device.py` modified +55/-20 (75 lines)
  - `python/tokenspeed/runtime/execution/cudagraph_memory.py` modified +28/-11 (39 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_config.py` modified +21/-0
  - runtime: `python/tokenspeed/runtime/configs/model_config.py` modified +0/-13; `python/tokenspeed/runtime/layers/attention/utils.py` modified +5/-3; `python/tokenspeed/runtime/execution/device.py` modified +55/-20; `python/tokenspeed/runtime/execution/cudagraph_memory.py` modified +28/-11; `tokenspeed-kernel/python/tokenspeed_kernel/platform.py` modified +24/-1; `python/tokenspeed/runtime/utils/server_args.py` modified +2/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2004 - refactor(kernel): remove top-level operator exports

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2004
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `dacad6bac383`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 87 个文件，+568/-629，可读 patch 4070 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -561,7 +561,7 @@ def v41_hc_post(; symbols: v41_hc_post，涉及 `v41_hc_post`；`test/runtime/test_deepseek_v41_model.py` modified +2/-3 (5 lines); hunks: -40,7 +40,6; -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):; symbols: _mock_loader_hardware，涉及 `_mock_loader_hardware`；`test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -917,7 +917,7 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: fake_apply，涉及 `fake_apply`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -561,7 +561,7 @@ def v41_hc_post(; symbols: v41_hc_post
  - `test/runtime/test_deepseek_v41_model.py` modified +2/-3 (5 lines); hunks: -40,7 +40,6; -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):; symbols: _mock_loader_hardware
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -917,7 +917,7 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: fake_apply
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -561,7 +561,7 @@ def v41_hc_post(
-    from tokenspeed_kernel import mhc_post
+    from tokenspeed_kernel.ops.residual import mhc_post
diff -- test/runtime/test_deepseek_v41_model.py
@@ -40,7 +40,6 @@
-import tokenspeed_kernel
@@ -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):
-        tokenspeed_kernel,
-        "moe_plan",
+        expert_module,
+        "kernel_moe_plan",
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -917,7 +917,7 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):
-    monkeypatch.setattr(model_executor.tokenspeed_kernel, "moe_apply", fake_apply)
+    monkeypatch.setattr(model_executor, "kernel_moe_apply", fake_apply)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +2/-3; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1732 - refactor(kernel): clean up fp8 quant and linear ops

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1732
- 状态/时间: merged / 2026-10-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `eb4b932dfc51`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 54 个文件，+1180/-2983，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-15 (18 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-15 (18 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-15
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2150 - feat(scheduler,cache): snapshot-based retraction — suspend with an image, restore by copy, abort when nothing fits; pre-admission L3 prefetch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2150
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `b49c48b42421`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 141 个文件，+17883/-5642，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +2/-2 (4 lines)；`python/tokenspeed/runtime/layers/attention/backends/base.py` modified +57/-0 (57 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +46/-2 (48 lines)；`python/tokenspeed/runtime/multimodal/embedder.py` modified +18/-24 (42 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +2/-2 (4 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +57/-0 (57 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +46/-2 (48 lines)
  - `python/tokenspeed/runtime/multimodal/embedder.py` modified +18/-24 (42 lines)
  - `python/tokenspeed/runtime/multimodal/mrope.py` modified +0/-36 (36 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +2/-2
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +57/-0; `python/tokenspeed/runtime/execution/model_executor.py` modified +46/-2; `python/tokenspeed/runtime/multimodal/embedder.py` modified +18/-24; `python/tokenspeed/runtime/multimodal/mrope.py` modified +0/-36; `python/tokenspeed/runtime/execution/multimodal_runtime.py` modified +8/-22; `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +11/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2167 - ci(amd-kernel): Benchmark various DeepSeek V4.1 Flash kernels

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2167
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`；关联提交 `fa333b062ba2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+2379/-4，可读 patch 2485 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +674/-0 (674 lines); hunks: -290,6 +290,680；`tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: _DSV41Config, softmax_scale, index_weight_scale, _invalid，涉及 `_DSV41Config, softmax_scale, index_weight_scale`；`tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` added +301/-0 (301 lines); hunks: -0,0 +1,301；`tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json` added +140/-0 (140 lines); hunks: -0,0 +1,140。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +674/-0 (674 lines); hunks: -290,6 +290,680
  - `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` added +577/-0 (577 lines); hunks: -0,0 +1,577; symbols: _DSV41Config, softmax_scale, index_weight_scale, _invalid
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` added +301/-0 (301 lines); hunks: -0,0 +1,301
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json` added +140/-0 (140 lines); hunks: -0,0 +1,140
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` added +50/-0 (50 lines); hunks: -0,0 +1,50
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json
@@ -290,6 +290,680 @@
+    },
+    {
+      "id": "dsv41_flash.gemm.mm/gluon_mm_mxfp8_gfx950/idx_wq_b-m1024-n4096-k1280-mxfp8-bfloat16",
+      "comparison_epoch": 1,
+      "definition": {
+        "family": "gemm",
diff -- tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py
@@ -0,0 +1,577 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json
@@ -0,0 +1,301 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +674/-0; `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` added +577/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` added +301/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json` added +140/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` added +50/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2171 - ci(amd-kernel): Benchmark DSv4.1 Flash drafter and Engram decode GEMMs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2171
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；关联提交 `9d9e68793f79`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+168/-0，可读 patch 175 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +168/-0 (168 lines); hunks: -964,6 +964,174。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +168/-0 (168 lines); hunks: -964,6 +964,174
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json
@@ -964,6 +964,174 @@
+    },
+    {
+      "id": "dsv41_flash.gemm.mm/engram_wkv-m6-n25600-k6144-mxfp8-bfloat16",
+      "comparison_epoch": 1,
+      "definition": {
+        "family": "gemm",
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +168/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2170 - refactor(parallelism): rename decode context parallel to KV parallelism (KVP); keep DCP for the decode compute

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2170
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `bbd633a5fa17`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 77 个文件，+665/-596，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +18/-18 (36 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +3/-3 (6 lines)；`test/runtime/test_deepseek_v41_dspark.py` modified +1/-1 (2 lines)；`python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +36/-35 (71 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +18/-18 (36 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +3/-3 (6 lines)
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-1 (2 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +36/-35 (71 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +35/-35 (70 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +18/-18; `test/runtime/test_deepseek_v41_cache.py` modified +3/-3; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +36/-35; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +35/-35; `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +29/-29; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +20/-19; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +22/-15
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2125 - perf(dsv41): split KV tiles in gfx950 DSV4.1 selected attention for small grids

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2125
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`；关联提交 `e3e7a8758aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+148/-17，可读 patch 250 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +148/-17 (165 lines); hunks: -145,6 +145,8 @@ def gluon_dsv41_selected_attention_gfx950(; -167,6 +169,8 @@ def gluon_dsv41_selected_attention_gfx950(; symbols: gluon_dsv41_selected_attention_gfx950，涉及 `gluon_dsv41_selected_attention_gfx950`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +148/-17 (165 lines); hunks: -145,6 +145,8 @@ def gluon_dsv41_selected_attention_gfx950(; -167,6 +169,8 @@ def gluon_dsv41_selected_attention_gfx950(; symbols: gluon_dsv41_selected_attention_gfx950
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py
@@ -145,6 +145,8 @@ def gluon_dsv41_selected_attention_gfx950(
+    partial_out,
+    partial_stats,
@@ -167,6 +169,8 @@ def gluon_dsv41_selected_attention_gfx950(
+    NUM_SPLITS: gl.constexpr,
+    TILES_PER_SPLIT: gl.constexpr,
@@ -230,6 +234,7 @@ def gluon_dsv41_selected_attention_gfx950(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +148/-17
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2189 - ci(amd-kernel): Re-measure flagged kernel benchmarks before failing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2189
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json`；关联提交 `1a55c38d55f5`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 20 个文件，+609/-413，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +40/-80 (120 lines)；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +16/-32 (48 lines)；`tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +15/-30 (45 lines)；`tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +12/-24 (36 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +40/-80 (120 lines)
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +16/-32 (48 lines)
  - `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +15/-30 (45 lines)
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +12/-24 (36 lines)
  - `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` modified +9/-18 (27 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +40/-80; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json` modified +16/-32; `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json` modified +15/-30; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +12/-24; `tokenspeed-kernel/benchmarks/amd/gfx950/glm53_flash/moe.json` modified +9/-18; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/moe.json` modified +5/-10
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/kimi_k3/moe.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2169 - perf(amd): select DSv4.1 CSA2 index rows in one gfx950 kernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2169
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`；关联提交 `4705e71648b2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+645/-42，可读 patch 779 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +331/-1 (332 lines); hunks: -40,7 +40,10; -437,3 +440,330 @@ def dsv41_index_logits_gfx950(; symbols: dsv41_index_logits_gfx950, _select_launch_metadata, _select_order_key, _select_radix_pass，涉及 `dsv41_index_logits_gfx950, _select_launch_metadata, _select_order_key`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +56/-20 (76 lines); hunks: -106,6 +106,31 @@ def _logical_from_scan(columns: torch.Tensor, candidate_blo...; -121,8 +146,13 @@ def run_dsv41_csa2_index_topk(; symbols: _logical_from_scan, select_rows_torch, run_dsv41_csa2_index_topk，涉及 `_logical_from_scan, select_rows_torch, run_dsv41_csa2_index_topk`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +10/-2 (12 lines); hunks: -27,6 +27,8; -84,7 +86,10 @@ def gluon_dsv41_selected_attention_gfx950(*args, **kwargs):; symbols: gluon_dsv41_selected_attention_gfx950, gluon_dsv41_index_topk_gfx950, gluon_dsv41_selected_attention_gfx1250, gluon_dsv41_index_topk_gfx1250，涉及 `gluon_dsv41_selected_attention_gfx950, gluon_dsv41_index_topk_gfx950, gluon_dsv41_selected_attention_gfx1250`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` modified +2/-0 (2 lines); hunks: -22,12 +22,14。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +331/-1 (332 lines); hunks: -40,7 +40,10; -437,3 +440,330 @@ def dsv41_index_logits_gfx950(; symbols: dsv41_index_logits_gfx950, _select_launch_metadata, _select_order_key, _select_radix_pass
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +56/-20 (76 lines); hunks: -106,6 +106,31 @@ def _logical_from_scan(columns: torch.Tensor, candidate_blo...; -121,8 +146,13 @@ def run_dsv41_csa2_index_topk(; symbols: _logical_from_scan, select_rows_torch, run_dsv41_csa2_index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +10/-2 (12 lines); hunks: -27,6 +27,8; -84,7 +86,10 @@ def gluon_dsv41_selected_attention_gfx950(*args, **kwargs):; symbols: gluon_dsv41_selected_attention_gfx950, gluon_dsv41_index_topk_gfx950, gluon_dsv41_selected_attention_gfx1250, gluon_dsv41_index_topk_gfx1250
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` modified +2/-0 (2 lines); hunks: -22,12 +22,14
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py
@@ -40,7 +40,10 @@
-__all__ = ["dsv41_index_logits_gfx950"]
+__all__ = [
+    "dsv41_index_logits_gfx950",
+    "launch_gluon_dsv41_index_topk_select_gfx950",
+]
@@ -437,3 +440,330 @@ def dsv41_index_logits_gfx950(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -106,6 +106,31 @@ def _logical_from_scan(columns: torch.Tensor, candidate_blocks: torch.Tensor | N
+def select_rows_torch(logits, candidates, live_widths, topk, row_out, row_lens):
+    """Write each row's top-``topk`` finite logits as position-sorted ids.
+    Column c maps to logical row c, or ``candidates[q, c // 8] * 8 + c % 8``.
+    ``live_widths`` (None or [Q]) bounds the columns that may be finite; the
+    rest are -inf, so this reference may scan whole rows and ignore it.
+    Row q of ``row_out`` gets the ids ascending, then -1; ``row_lens`` the
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py
@@ -27,6 +27,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +331/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +56/-20; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +10/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2191 - perf(amd): split and vectorize gfx1250 DSV4.1 indexer key loads

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2191
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；关联提交 `7eff1025715f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+111/-21，可读 patch 244 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-4 (69 lines); hunks: -43,6 +43,7; -257,6 +258,59 @@ def launch(*args, **kwargs):; symbols: launch, test_gfx1250_index_logits_match_reference, test_index_topk_missing_latest_page, test_index_topk_latest_block_outside_table，涉及 `launch, test_gfx1250_index_logits_match_reference, test_index_topk_missing_latest_page`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +30/-10 (40 lines); hunks: -225,8 +225,16 @@ def gluon_dsv41_index_topk_gfx1250(; -246,21 +254,23 @@ def gluon_dsv41_index_topk_gfx1250(; symbols: gluon_dsv41_index_topk_gfx1250, dsv41_index_logits_gfx1250，涉及 `gluon_dsv41_index_topk_gfx1250, dsv41_index_logits_gfx1250`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +4/-2 (6 lines); hunks: -191,9 +191,11 @@ def run_dsv41_csa2_index_topk(; symbols: run_dsv41_csa2_index_topk，涉及 `run_dsv41_csa2_index_topk`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-4 (69 lines); hunks: -43,6 +43,7; -257,6 +258,59 @@ def launch(*args, **kwargs):; symbols: launch, test_gfx1250_index_logits_match_reference, test_index_topk_missing_latest_page, test_index_topk_latest_block_outside_table
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +30/-10 (40 lines); hunks: -225,8 +225,16 @@ def gluon_dsv41_index_topk_gfx1250(; -246,21 +254,23 @@ def gluon_dsv41_index_topk_gfx1250(; symbols: gluon_dsv41_index_topk_gfx1250, dsv41_index_logits_gfx1250
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +4/-2 (6 lines); hunks: -191,9 +191,11 @@ def run_dsv41_csa2_index_topk(; symbols: run_dsv41_csa2_index_topk
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -43,6 +43,7 @@
+from test_attention_dsv41 import _reference_quantize  # noqa: E402
@@ -257,6 +258,59 @@ def launch(*args, **kwargs):
+# A 40-row score chunk masks part of each CTA's second 32-row tile, and in
+# Full mode CTAs span page boundaries.
+@pytest.mark.parametrize("reindex", [False, True])
+@pytest.mark.parametrize("score_chunk", [40, 256])
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py
@@ -225,8 +225,16 @@ def gluon_dsv41_index_topk_gfx1250(
-    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, k_dot_layout))[:, None]
-    columns = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, k_dot_layout))[None, :]
+    # Warps split the heads, so the WMMA key operand is replicated in both.
+    # Each warp loads and decodes only half the tile: a lane owns 16
+    # contiguous packed bytes (32 dims, one scale group) of a key row, and
+    # the convert_layout before the WMMA shares the halves through LDS.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -191,9 +191,11 @@ def run_dsv41_csa2_index_topk(
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-4
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +30/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2192 - bench(amd): cover DSv4.1 Flash production shapes on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2192
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；关联提交 `6f220875c6b0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+219/-0，可读 patch 247 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +197/-0 (197 lines); hunks: -73,6 +73,28; -210,6 +232,106；`tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +22/-0 (22 lines); hunks: -1092,6 +1092,28。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +197/-0 (197 lines); hunks: -73,6 +73,28; -210,6 +232,106
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +22/-0 (22 lines); hunks: -1092,6 +1092,28
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json
@@ -73,6 +73,28 @@
+    {
+      "id": "dsv41_flash.attention.dsv41_selected_attention/verify-padded-h64-b32-t6-bfloat16",
+      "comparison_epoch": 1,
+      "definition": {
+        "family": "attention",
+        "mode": "dsv41_selected_attention",
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json
@@ -1092,6 +1092,28 @@
+    },
+    {
+      "id": "dsv41_flash.gemm.mm/torch_mm/tp4-lm_head-n32320-k5120-bfloat16",
+      "comparison_epoch": 1,
+      "definition": {
+        "family": "gemm",
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +197/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +22/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2194 - bench(kernel): benchmark grouped BF16 projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2194
- 状态/时间: merged / 2026-10-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；关联提交 `ec650b2da45f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+229/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +44/-0 (44 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +44/-0 (44 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json` modified +44/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/gemm.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2202 - bench(kernel): benchmark FP8 activation quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2202
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json`；关联提交 `3dd8874e841f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+481/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json` added +227/-0 (227 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json` added +227/-0 (227 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json` added +227/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/quantization.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2196 - perf(amd): move DSv4.1 mHC and FP8 activation quantization to Gluon

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2196
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `ca490ce39e1d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+1460/-10，可读 patch 1611 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7 (22 lines); hunks: -157,6 +157,14; -175,7 +183,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8, v41_hc_pre, v41_hc_post，涉及 `v41_quantize_fp8, v41_hc_pre, v41_hc_post`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7 (22 lines); hunks: -157,6 +157,14; -175,7 +183,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8, v41_hc_pre, v41_hc_post
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -157,6 +157,14 @@
+# Kernels implementing the reference 1x32 rounding below, bit for bit.
+_V41_FP8_QUANTIZER = (
+    "gluon_quantize_fp8_group32_ue8m0_gfx950"
+    if current_platform().is_cdna4
+    else "triton_quantize_fp8_group32_ue8m0"
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2197 - perf(amd): rewrite gfx950 DSv4.1 selected attention for decode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2197
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`；关联提交 `b65423ae3102`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+947/-412，可读 patch 1538 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +760/-412 (1172 lines); hunks: -23,12 +23,20; -39,102 +47,226; symbols: _e2m1_decode, _tile_slots, _planar_offset, _load_swa_rows，涉及 `_e2m1_decode, _tile_slots, _planar_offset`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +145/-0 (145 lines); hunks: -28,6 +28,7; -129,3 +130,147 @@ def test_fused_selected_attention_matches_gather_softmax(h...; symbols: test_fused_selected_attention_matches_gather_softmax, _arena_cache, _gather_softmax, _decode_inputs，涉及 `test_fused_selected_attention_matches_gather_softmax, _arena_cache, _gather_softmax`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +760/-412 (1172 lines); hunks: -23,12 +23,20; -39,102 +47,226; symbols: _e2m1_decode, _tile_slots, _planar_offset, _load_swa_rows
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +145/-0 (145 lines); hunks: -28,6 +28,7; -129,3 +130,147 @@ def test_fused_selected_attention_matches_gather_softmax(h...; symbols: test_fused_selected_attention_matches_gather_softmax, _arena_cache, _gather_softmax, _decode_inputs
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py
@@ -23,12 +23,20 @@
+A workgroup owns one query row, up to 64 heads and a contiguous share of the
+row's selected tiles, so each selected row is loaded and dequantized once per
+16-head group that needs it. Head groups whose queries are all zero (the
+64/128-head padding of the decode layout) skip the score MFMAs: their scores
+are exactly zero, so their output is the V row sum scaled per head by the
+sink, computed once for all such groups. Small batches split the selected
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py
@@ -28,6 +28,7 @@
+from utils import assert_no_triton_compile
@@ -129,3 +130,147 @@ def test_fused_selected_attention_matches_gather_softmax(heads, with_global):
+def _arena_cache(rows, fmt, page_pad):
+    """Page-planar cache view with an arena-style padded page stride."""
+    width = {"swa": 528, "global": 288}[fmt]
+    pages = (rows.shape[0] + 63) // 64
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +760/-412
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +145/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2204 - bench(kernel): benchmark the mHC pre-norm layer input

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2204
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json`；关联提交 `e7bfdb8ff6e8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+153/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` modified +19/-0 (19 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` modified +19/-0 (19 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json` modified +19/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/residual.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #1857 - perf(dsv41): fuse block maxima and bound candidate selection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1857
- 状态/时间: merged / 2026-10-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py`；关联提交 `339edcd25865`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+528/-20，可读 patch 643 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` added +291/-0 (291 lines); hunks: -0,0 +1,291; symbols: reference, test_block_maxima, test_graph_refresh, test_empty_rows，涉及 `reference, test_block_maxima, test_graph_refresh`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +199/-0 (199 lines); hunks: -3165,3 +3165,202 @@ def compressor_metadata(; symbols: compressor_metadata, _block_maxima_kernel, block_maxima, block_maxima_with_lengths，涉及 `compressor_metadata, _block_maxima_kernel, block_maxima`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +38/-20 (58 lines); hunks: -39,7 +39,10; -368,7 +371,9 @@ def _gather_index_fp8(cache, slots):; symbols: _gather_index_fp8, _hopper_dense_scores, _hopper_paged_scores，涉及 `_gather_index_fp8, _hopper_dense_scores, _hopper_paged_scores`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` added +291/-0 (291 lines); hunks: -0,0 +1,291; symbols: reference, test_block_maxima, test_graph_refresh, test_empty_rows
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +199/-0 (199 lines); hunks: -3165,3 +3165,202 @@ def compressor_metadata(; symbols: compressor_metadata, _block_maxima_kernel, block_maxima, block_maxima_with_lengths
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +38/-20 (58 lines); hunks: -39,7 +39,10; -368,7 +371,9 @@ def _gather_index_fp8(cache, slots):; symbols: _gather_index_fp8, _hopper_dense_scores, _hopper_paged_scores
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py
@@ -0,0 +1,291 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3165,3 +3165,202 @@ def compressor_metadata(
+@triton.jit
+def _block_maxima_kernel(
+    Logits,
+    Visible,
+    Output,
+    Ends,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -39,7 +39,10 @@
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` added +291/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +199/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +38/-20
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2238 - perf(runtime): gather a decode's input ids in place

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2238
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `f298600f3d52`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+19/-3，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +13/-0 (13 lines)；`python/tokenspeed/runtime/execution/input_buffer.py` modified +6/-3 (9 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +13/-0 (13 lines)
  - `python/tokenspeed/runtime/execution/input_buffer.py` modified +6/-3 (9 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +13/-0
  - runtime: `python/tokenspeed/runtime/execution/input_buffer.py` modified +6/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1950 - feat(cache): add sparse KV offloading with fixed GPU hot pools and cross-layer prefetch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1950
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `b9c265eb247b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 55 个文件，+4655/-103，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +2/-0 (2 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/layers/attention/kv_cache/offload.py` added +354/-0 (354 lines)；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/storage.py` added +275/-0 (275 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +2/-0 (2 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/layers/attention/kv_cache/offload.py` added +354/-0 (354 lines)
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/storage.py` added +275/-0 (275 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/offload_adapter.py` added +174/-0 (174 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +2/-0; `test/runtime/test_deepseek_v41_cache.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/offload.py` added +354/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/storage.py` added +275/-0; `python/tokenspeed/runtime/layers/attention/backends/paged/offload_adapter.py` added +174/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/arena.py` modified +133/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/offload_config.py` added +129/-0; `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +78/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2284 - test: improve Kimi-K3 P/D benchmarks and decode measurements

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2284
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `2f489ce0555c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+962/-647，可读 patch 2184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -967,6 +967,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/execution/model_executor.py` modified +115/-111 (226 lines); hunks: -1686,123 +1686,127 @@ def execute_idle_forward(self, dp_metadata: DpForwardM...; symbols: execute_idle_forward，涉及 `execute_idle_forward`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0 (3 lines); hunks: -3483,6 +3483,9 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/pd/decode_executor.py` modified +4/-9 (13 lines); hunks: -39,7 +39,7 @@ def __init__(self, args, kv_args, gloo_group):; -83,10 +83,7 @@ def _cache_prefill(self, op) -> None:; symbols: __init__, _cache_prefill, register, generate_events，涉及 `__init__, _cache_prefill, register`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -967,6 +967,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +115/-111 (226 lines); hunks: -1686,123 +1686,127 @@ def execute_idle_forward(self, dp_metadata: DpForwardM...; symbols: execute_idle_forward
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0 (3 lines); hunks: -3483,6 +3483,9 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/pd/decode_executor.py` modified +4/-9 (13 lines); hunks: -39,7 +39,7 @@ def __init__(self, args, kv_args, gloo_group):; -83,10 +83,7 @@ def _cache_prefill(self, op) -> None:; symbols: __init__, _cache_prefill, register, generate_events
  - `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +4/-2 (6 lines); hunks: -1073,6 +1073,9 @@ def on_remote_prefill_done(; -1090,8 +1093,7 @@ def on_remote_prefill_done(; symbols: on_remote_prefill_done
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -967,6 +967,9 @@ def forward(ctx, input_ids, positions, **kwargs):
+    executor.device_module = torch.get_device_module(executor.device)
+    executor.default_stream = executor.device_module.current_stream()
+    executor.execution_stream = executor.device_module.Stream()
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -1686,123 +1686,127 @@ def execute_idle_forward(self, dp_metadata: DpForwardMetadata):
-        graph_forward_mode = ForwardMode.DECODE
-        ctx = ForwardContext(
-            attn_backend=self.attn_backend,
-            token_to_kv_pool=self.token_to_kv_pool,
-            bs=0,
-            num_extends=0,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -3483,6 +3483,9 @@ def __init__(
+            logger.info(
+                f"K3 shared-expert TP enabled: tp_size={shared_parallel.tp_size}, num_groups={shared_parallel.dp_size}"
+            )
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +115/-111; `python/tokenspeed/runtime/models/kimi_k3.py` modified +3/-0; `python/tokenspeed/runtime/pd/decode_executor.py` modified +4/-9; `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2230 - feat(cache): token-level prefix hits; state checkpoints at natural points on a two-slot table

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2230
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `438df60f4cfa`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 170 个文件，+10779/-10697，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +0/-1 (1 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +0/-1 (1 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +0/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2278 - kernel: remove unreferenced wrappers, kernels and helpers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2278
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；关联提交 `b4273cfac11d`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 18 个文件，+1/-621，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5 (5 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +0/-1 (1 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +0/-1 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +0/-5; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2275 - test: drop unused imports and placeholder-free f-strings

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2275
- 状态/时间: merged / 2026-10-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_model.py`；关联提交 `a8c890d29330`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+6/-22，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_model.py` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_model.py` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2310 - refactor: remove deepseek v4 attention state and dependent runtime paths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2310
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py` 等 7 个文件；关联提交 `0c1bc3ed350c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+792/-13604，可读 patch 3779 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0 (538 lines); hunks: -0,0 +1,538; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward，涉及 `_deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2 (26 lines); hunks: -49,7 +49,6; -214,7 +213,30 @@ def _reference_forward(self, q, kv, attn_sink, softmax_scale):; symbols: _reference_forward, DeepseekV41DSparkModel, local_base_logits, __init__，涉及 `_reference_forward, DeepseekV41DSparkModel, local_base_logits`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7 (13 lines); hunks: -126,18 +126,15; -1738,8 +1735,10 @@ def set_dspark_layers_to_capture(self, layer_ids: list[in...; symbols: set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model，涉及 `set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model`；`test/runtime/test_deepseek_v4_config.py` modified +114/-4473 (4587 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0 (538 lines); hunks: -0,0 +1,538; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2 (26 lines); hunks: -49,7 +49,6; -214,7 +213,30 @@ def _reference_forward(self, q, kv, attn_sink, softmax_scale):; symbols: _reference_forward, DeepseekV41DSparkModel, local_base_logits, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7 (13 lines); hunks: -126,18 +126,15; -1738,8 +1735,10 @@ def set_dspark_layers_to_capture(self, layer_ids: list[in...; symbols: set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model
  - `test/runtime/test_deepseek_v4_config.py` modified +114/-4473 (4587 lines)
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +0/-152 (152 lines); hunks: -15,10 +15,8; -27,156 +25,6; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_masks_invalid_and_overflow_slots, test_deepseek_v4_swa_slot_mapping_fails_closed_without_capacity
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -0,0 +1,538 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -49,7 +49,6 @@
-from tokenspeed.runtime.models.deepseek_v4_dspark import DeepseekV4DSparkModel
@@ -214,7 +213,30 @@ def _reference_forward(self, q, kv, attn_sink, softmax_scale):
-    local_base_logits = DeepseekV4DSparkModel.local_base_logits
+    def local_base_logits(
+        self,
+        hidden_states: torch.Tensor,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -126,18 +126,15 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +114/-4473; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +0/-152; `test/runtime/test_deepseek_v41_dspark.py` modified +46/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2329 - refactor(cache): fold cache-group retention and family into one attn_kind

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2329
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `110bc5176071`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 122 个文件，+1149/-1396，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-2 (3 lines)；`test/runtime/test_deepseek_v4_config.py` modified +9/-9 (18 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines)；`test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-2 (3 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +9/-9 (18 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines)
  - `test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-2
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +9/-9; `test/runtime/test_deepseek_v41_cache.py` modified +1/-1; `test/runtime/test_deepseek_v41_config.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2287 - test: enforce behavior-focused unit tests and clean up the suite

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2287
- 状态/时间: merged / 2026-10-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`；关联提交 `dcb2bdf39d8d`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 27 个文件，+1695/-2236，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_cache.py` modified +8/-15 (23 lines)；`python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +3/-3 (6 lines)；`python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0 (4 lines)；`python/tokenspeed/runtime/cache/l3/mooncake.py` modified +7/-12 (19 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_cache.py` modified +8/-15 (23 lines)
  - `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +3/-3 (6 lines)
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0 (4 lines)
  - `python/tokenspeed/runtime/cache/l3/mooncake.py` modified +7/-12 (19 lines)
  - `python/tokenspeed/runtime/engine/request_handler.py` modified +3/-3 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +8/-15
  - runtime: `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +3/-3; `python/tokenspeed/runtime/models/kimi_k3.py` modified +4/-0; `python/tokenspeed/runtime/cache/l3/mooncake.py` modified +7/-12; `python/tokenspeed/runtime/engine/request_handler.py` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2359 - chore(dsv41): drop explicit reasoning parser for dsv41

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2359
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`；关联提交 `6ceff9174167`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+0/-8，可读 patch 64 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2 (2 lines); hunks: -26,7 +26,6 @@ MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-131072}; -335,7 +334,6 @@ python3 -m smg launch \；`test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2 (2 lines); hunks: -176,7 +176,6 @@ def test_two_node_roles_keep_engines_independent(launcher):; -201,7 +200,6 @@ def test_single_node_defaults_still_launch_both_roles(launch...; symbols: test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles，涉及 `test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles`；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -27,7 +27,6 @@ server:；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -28,7 +28,6 @@ server:。
- 代码 diff 细节:
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2 (2 lines); hunks: -26,7 +26,6 @@ MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-131072}; -335,7 +334,6 @@ python3 -m smg launch \
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2 (2 lines); hunks: -176,7 +176,6 @@ def test_two_node_roles_keep_engines_independent(launcher):; -201,7 +200,6 @@ def test_single_node_defaults_still_launch_both_roles(launch...; symbols: test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -27,7 +27,6 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -28,7 +28,6 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-1 (1 lines); hunks: -26,7 +26,6 @@ env:
- 关键代码摘录:

```diff
diff -- test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh
@@ -26,7 +26,6 @@ MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-131072}
-REASONING_PARSER=${REASONING_PARSER:-passthrough}
@@ -335,7 +334,6 @@ python3 -m smg launch \
-  --reasoning-parser "$REASONING_PARSER" \
diff -- test/ci_system/test_deepseek_v41_pd_launcher.py
@@ -176,7 +176,6 @@ def test_two_node_roles_keep_engines_independent(launcher):
-    assert value(router["args"], "--reasoning-parser") == "deepseek_v31"
@@ -201,7 +200,6 @@ def test_single_node_defaults_still_launch_both_roles(launcher):
-    assert value(records["router"]["args"], "--reasoning-parser") == "passthrough"
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -27,7 +27,6 @@ server:
-    --reasoning-parser deepseek_v31
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml
@@ -28,7 +28,6 @@ server:
-    --reasoning-parser deepseek_v31
diff -- test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml
@@ -26,7 +26,6 @@ env:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2; `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2326 - refactor(test): standardize tests with pytest

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2326
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`；关联提交 `416e2b5cde9f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 132 个文件，+6607/-6626，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +393/-445 (838 lines)；`test/runtime/test_deepseek_v41_dspark.py` modified +9/-10 (19 lines)；`test/runtime/test_deepseek_v4_mega_moe.py` modified +5/-3 (8 lines)；`tokenspeed-scheduler/pyproject.toml` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +393/-445 (838 lines)
  - `test/runtime/test_deepseek_v41_dspark.py` modified +9/-10 (19 lines)
  - `test/runtime/test_deepseek_v4_mega_moe.py` modified +5/-3 (8 lines)
  - `tokenspeed-scheduler/pyproject.toml` modified +1/-1 (2 lines)
  - `python/pyproject.toml` modified +1/-0 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +393/-445; `test/runtime/test_deepseek_v41_dspark.py` modified +9/-10; `test/runtime/test_deepseek_v4_mega_moe.py` modified +5/-3
  - runtime: `tokenspeed-scheduler/pyproject.toml` modified +1/-1; `python/pyproject.toml` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_mega_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2352 - refactor: remove deepseek v4 runtime leftovers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2352
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py` 等 6 个文件；关联提交 `933fc22650ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 32 个文件，+159/-6418，可读 patch 7215 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26 (27 lines); hunks: -2,7 +2,7; -42,31 +42,6 @@ def __init__(; symbols: __init__, DSparkConfidenceHead, forward, dspark_greedy_workspace，涉及 `__init__, DSparkConfidenceHead, forward`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -60,6 +59,7；`test/runtime/test_deepseek_v4_config.py` modified +6/-746 (752 lines); hunks: -43,11 +43,7; -56,38 +52,11; symbols: _v4_spec_set, _v4_recipe, _v4_layout, _fake_pool，涉及 `_v4_spec_set, _v4_recipe, _v4_layout`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5 (16 lines); hunks: -39,9 +39,6; -50,7 +47,7; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens，涉及 `__init__, _validate_tp_only_mapping, idle_forward_global_num_tokens`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26 (27 lines); hunks: -2,7 +2,7; -42,31 +42,6 @@ def __init__(; symbols: __init__, DSparkConfidenceHead, forward, dspark_greedy_workspace
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -60,6 +59,7
  - `test/runtime/test_deepseek_v4_config.py` modified +6/-746 (752 lines); hunks: -43,11 +43,7; -56,38 +52,11; symbols: _v4_spec_set, _v4_recipe, _v4_layout, _fake_pool
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5 (16 lines); hunks: -39,9 +39,6; -50,7 +47,7; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +1/-4 (5 lines); hunks: -51,9 +51,6 @@ def test_draft_idle_global_num_tokens_match_multi_step_decode_...; -62,7 +59,7 @@ def test_block_drafters_idle_with_one_forward_of_the_targets_r...; symbols: test_draft_idle_global_num_tokens_match_multi_step_decode_shape, test_block_drafters_idle_with_one_forward_of_the_targets_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
@@ -2,7 +2,7 @@
-"""Tensor-parallel DSpark Markov and confidence heads.
+"""Tensor-parallel DSpark Markov head and greedy block sampler.
@@ -42,31 +42,6 @@ def __init__(
-class DSparkConfidenceHead(nn.Module):
-    """Per-position acceptance-confidence predictor.
-    Week-0 keeps a fixed proposal width, but loads this checkpoint component so
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -49,7 +49,6 @@
-from tokenspeed.runtime.models.deepseek_v4_dspark_ops.heads import DSparkVanillaMarkov
@@ -60,6 +59,7 @@
+from tokenspeed.runtime.models.deepseek_v41_dspark_heads import DSparkVanillaMarkov
diff -- test/runtime/test_deepseek_v4_config.py
@@ -43,11 +43,7 @@
-from tokenspeed.runtime.execution.drafter.deepseek_v4_dspark import (
-    DeepseekV4DSpark,
-    _dspark_decode_position_plan,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +6/-746; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +1/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2218 - feat(logprobs): return top-k alternatives for prompt rows and prefill samples

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2218
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `07ff56cabeea`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 24 个文件，+981/-46，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +48/-9 (57 lines)；`python/tokenspeed/runtime/layers/logits_processor.py` modified +50/-6 (56 lines)；`python/tokenspeed/runtime/engine/generation_output_processor.py` modified +147/-9 (156 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +48/-9 (57 lines)
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +50/-6 (56 lines)
  - `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +147/-9 (156 lines)
  - `python/tokenspeed/runtime/execution/types.py` modified +57/-0 (57 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +48/-9; `python/tokenspeed/runtime/layers/logits_processor.py` modified +50/-6; `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +147/-9; `python/tokenspeed/runtime/execution/types.py` modified +57/-0; `python/tokenspeed/runtime/engine/input_processor.py` modified +49/-3; `python/tokenspeed/runtime/engine/scheduler_utils.py` modified +28/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2079 - perf(amd): speed up DeepSeek-V4.1-Flash on gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2079
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` 等 7 个文件；关联提交 `34ee21a4b231`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 36 个文件，+3295/-452，可读 patch 4761 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10 (13 lines); hunks: -154,20 +154,13; -180,7 +173,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8，涉及 `v41_quantize_fp8`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +149/-137 (286 lines); hunks: -20,45 +20,30; -101,31 +86,85 @@ def _csa2_page_rows(; symbols: _e2m1_decode, _wmma_layout, _csa2_page_rows, _load_query，涉及 `_e2m1_decode, _wmma_layout, _csa2_page_rows`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +160/-16 (176 lines); hunks: -506,6 +506,9 @@ def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):; -516,6 +519,14 @@ def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):; symbols: gluon_mxfp4_swiglu_linear_gfx950, gluon_mm_mxfp8_ue8m0_gfx1250, gluon_mm_mxfp8_ue8m0_largem_gfx1250，涉及 `gluon_mxfp4_swiglu_linear_gfx950, gluon_mm_mxfp8_ue8m0_gfx1250, gluon_mm_mxfp8_ue8m0_largem_gfx1250`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _ordered_key, _select_launch_metadata, triton_dsv41_index_topk_select_gfx1250, launch_triton_dsv41_index_topk_select_gfx1250，涉及 `_ordered_key, _select_launch_metadata, triton_dsv41_index_topk_select_gfx1250`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10 (13 lines); hunks: -154,20 +154,13; -180,7 +173,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +149/-137 (286 lines); hunks: -20,45 +20,30; -101,31 +86,85 @@ def _csa2_page_rows(; symbols: _e2m1_decode, _wmma_layout, _csa2_page_rows, _load_query
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +160/-16 (176 lines); hunks: -506,6 +506,9 @@ def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):; -516,6 +519,14 @@ def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):; symbols: gluon_mxfp4_swiglu_linear_gfx950, gluon_mm_mxfp8_ue8m0_gfx1250, gluon_mm_mxfp8_ue8m0_largem_gfx1250
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` added +149/-0 (149 lines); hunks: -0,0 +1,149; symbols: _ordered_key, _select_launch_metadata, triton_dsv41_index_topk_select_gfx1250, launch_triton_dsv41_index_topk_select_gfx1250
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/gluon.py` modified +56/-0 (56 lines); hunks: -24,6 +24,7; -459,3 +460,58 @@ def gluon_hyperconnection_mix_gfx950(; symbols: gluon_hyperconnection_mix_gfx950, _mhc_prenorm_gemm_gfx1250, gluon_mhc_mixes_gfx1250
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -154,20 +154,13 @@
-# Kernels implementing the reference 1x32 rounding below, bit for bit.
-_V41_FP8_QUANTIZER = (
-    "gluon_quantize_fp8_group32_ue8m0_gfx950"
-    if current_platform().is_cdna4
-    else "triton_quantize_fp8_group32_ue8m0"
-)
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py
@@ -20,45 +20,30 @@
-Wave32 WMMA port of the GFX950 CSA2 scorer. MXFP4 index-K is dequantized to
-BF16; 32 padded heads score a 32-wide history tile. The tokenspeed-kernel
-adapter owns query preparation, bounded query tiling, and selection.
+Scores page-planar MXFP4 index-K with the V4 ``wmma_scaled`` e2m1 tile.
+The tokenspeed-kernel adapter owns query packing, bounded query tiling, and
+selection.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py
@@ -506,6 +506,9 @@ def gluon_mxfp4_swiglu_linear_gfx950(*args, **kwargs):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +149/-137; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +160/-16; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` added +149/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/gluon.py` modified +56/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/gluon.py` modified +53/-0
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +26/-22
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2381 - fix(runtime): publish a finish checkpoint that matches its key under speculation

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2381
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `029244364935`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+1937/-123，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +64/-1 (65 lines)；`python/tokenspeed/runtime/layers/attention/backends/state/checkpoint.py` modified +12/-6 (18 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/stop_conditions.py` added +324/-0 (324 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +64/-1 (65 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/state/checkpoint.py` modified +12/-6 (18 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/stop_conditions.py` added +324/-0 (324 lines)
  - `python/tokenspeed/runtime/execution/runtime_states.py` modified +137/-1 (138 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +64/-1; `python/tokenspeed/runtime/layers/attention/backends/state/checkpoint.py` modified +12/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/stop_conditions.py` added +324/-0; `python/tokenspeed/runtime/execution/runtime_states.py` modified +137/-1; `python/tokenspeed/runtime/engine/generation_output_processor.py` modified +71/-37; `python/tokenspeed/runtime/execution/types.py` modified +32/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2126 - perf(dsv41): select DSV4.1 CSA2 candidate blocks in one gfx950 kernel

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2126
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `4c4de244745e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+373/-24，可读 patch 462 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +329/-0 (329 lines); hunks: -3364,3 +3364,332 @@ def clean_block_maxima(; symbols: clean_block_maxima, _block_select_keys, _index_block_select_kernel, _radix_digits，涉及 `clean_block_maxima, _block_select_keys, _index_block_select_kernel`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +30/-19 (49 lines); hunks: -118,6 +118,30 @@ def _write_selected_rows(values_topk, columns, candidates,...; -134,11 +158,13 @@ def run_dsv41_csa2_index_topk(; symbols: _write_selected_rows, select_blocks_torch, run_dsv41_csa2_index_topk，涉及 `_write_selected_rows, select_blocks_torch, run_dsv41_csa2_index_topk`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +4/-0 (4 lines); hunks: -27,9 +27,11; -90,6 +92,7 @@ def gluon_dsv41_index_topk_gfx950(*args, **kwargs):; symbols: gluon_dsv41_index_topk_gfx950, gluon_dsv41_index_topk_gfx1250，涉及 `gluon_dsv41_index_topk_gfx950, gluon_dsv41_index_topk_gfx1250`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +329/-0 (329 lines); hunks: -3364,3 +3364,332 @@ def clean_block_maxima(; symbols: clean_block_maxima, _block_select_keys, _index_block_select_kernel, _radix_digits
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +30/-19 (49 lines); hunks: -118,6 +118,30 @@ def _write_selected_rows(values_topk, columns, candidates,...; -134,11 +158,13 @@ def run_dsv41_csa2_index_topk(; symbols: _write_selected_rows, select_blocks_torch, run_dsv41_csa2_index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +4/-0 (4 lines); hunks: -27,9 +27,11; -90,6 +92,7 @@ def gluon_dsv41_index_topk_gfx950(*args, **kwargs):; symbols: gluon_dsv41_index_topk_gfx950, gluon_dsv41_index_topk_gfx1250
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3364,3 +3364,332 @@ def clean_block_maxima(
+@triton.jit
+def _block_select_keys(row, start, n, latest, BLOCK: tl.constexpr):
+    # Order-preserving uint32 keys of 8-row block maxima. The newest visible
+    # block with a finite score is forced in.
+    idx = start + tl.arange(0, BLOCK)
+    in_range = idx < n
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -118,6 +118,30 @@ def _write_selected_rows(values_topk, columns, candidates, row_out, row_lens):
+def select_blocks_torch(logits, visible, candidate_topk, block_out, block_lens):
+    """Write each row's top ``candidate_topk`` eight-row blocks, position-sorted.
+    A block scores the max of its 8 logits; the block holding row
+    ``visible[q] - 1`` is forced in when it has a finite score. Row q of
+    ``block_out`` gets the block ids ascending, then -1; ``block_lens`` the
+    count. Equal-score boundary ties may pick any equivalent subset.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py
@@ -27,9 +27,11 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +329/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +30/-19; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2466 - ci: switch DeepSeek V4.1 Flash to the 1017 checkpoint

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2466
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`；关联提交 `91ece79afa0f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+15/-7，可读 patch 99 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -39,7 +39,7 @@ eval:；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -40,7 +40,7 @@ eval:；`test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1 (3 lines); hunks: -12,6 +12,7 @@ slurm:; -42,7 +43,7 @@ eval:；`test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0 (1 lines); hunks: -9,6 +9,7 @@ runner:。
- 代码 diff 细节:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -39,7 +39,7 @@ eval:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -40,7 +40,7 @@ eval:
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1 (3 lines); hunks: -12,6 +12,7 @@ slurm:; -42,7 +43,7 @@ eval:
  - `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0 (1 lines); hunks: -9,6 +9,7 @@ runner:
- 关键代码摘录:

```diff
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -15,7 +15,7 @@ install:
-    --model deepseek-ai/DeepSeek-V4.1-Flash
+    --model deepseek-ai/DeepSeek-V4.1-Flash-1017
@@ -39,7 +39,7 @@ eval:
-    --model deepseek-ai/DeepSeek-V4.1-Flash
+    --model deepseek-ai/DeepSeek-V4.1-Flash-1017
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml
@@ -15,7 +15,7 @@ install:
-    --model deepseek-ai/DeepSeek-V4.1-Flash
+    --model deepseek-ai/DeepSeek-V4.1-Flash-1017
@@ -40,7 +40,7 @@ eval:
-    --model deepseek-ai/DeepSeek-V4.1-Flash
+    --model deepseek-ai/DeepSeek-V4.1-Flash-1017
diff -- test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml
@@ -12,6 +12,7 @@ slurm:
+  MODEL: deepseek-ai/DeepSeek-V4.1-Flash-1017
@@ -42,7 +43,7 @@ eval:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1; `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2292 - fix(fp8): restore cached MXFP8 scales for DSV41

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2292
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `366d2a009161`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+535/-9，可读 patch 680 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1 (52 lines); hunks: -79,7 +79,12; -224,6 +229,9 @@ def get_quant_method(; symbols: get_quant_method, _ReferenceFp8LinearMethod, __init__, load_scale，涉及 `get_quant_method, _ReferenceFp8LinearMethod, __init__`；`test/runtime/test_deepseek_v41_model.py` modified +99/-2 (101 lines); hunks: -44,8 +44,9; -61,7 +62,7; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel, __init__，涉及 `test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1 (52 lines); hunks: -79,7 +79,12; -224,6 +229,9 @@ def get_quant_method(; symbols: get_quant_method, _ReferenceFp8LinearMethod, __init__, load_scale
  - `test/runtime/test_deepseek_v41_model.py` modified +99/-2 (101 lines); hunks: -44,8 +44,9; -61,7 +62,7; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -79,7 +79,12 @@
-from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32, grouped_bf16_projection
+from tokenspeed_kernel.ops.gemm import (
+    dsv4_linear_fp32,
+    grouped_bf16_projection,
+    mm,
+    prepare_mxfp8_weight_scales,
diff -- test/runtime/test_deepseek_v41_model.py
@@ -44,8 +44,9 @@
+from tokenspeed_kernel.ops.gemm import mm
-from tokenspeed_kernel.platform import current_platform
+from tokenspeed_kernel.platform import current_platform, pdl_enabled
@@ -61,7 +62,7 @@
-from tokenspeed.runtime.layers.linear import LinearBase
+from tokenspeed.runtime.layers.linear import LinearBase, ReplicatedLinear
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +99/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1687 - perf(engram): Fuse input preparation and n-gram hashing

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1687
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_inputs.py` 等 6 个文件；关联提交 `f774d2b9f4a0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 23 个文件，+1481/-1421，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +28/-31 (59 lines)；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-16 (45 lines)；`test/runtime/test_deepseek_v41_inputs.py` modified +132/-13 (145 lines)；`test/runtime/test_deepseek_v41_model.py` modified +40/-17 (57 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +28/-31 (59 lines)
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-16 (45 lines)
  - `test/runtime/test_deepseek_v41_inputs.py` modified +132/-13 (145 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +40/-17 (57 lines)
  - `test/runtime/test_deepseek_v41_engram.py` modified +1/-25 (26 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +28/-31; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-16
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +132/-13; `test/runtime/test_deepseek_v41_model.py` modified +40/-17; `test/runtime/test_deepseek_v41_engram.py` modified +1/-25; `test/runtime/test_deepseek_v41_dspark.py` modified +17/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1770 - perf(moe): Optimize DeepSeek-V4/V4.1 routing and expert execution

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1770
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `a24104a75258`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+1252/-120，可读 patch 2248 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1 (31 lines); hunks: -25,6 +25,8; -185,6 +187,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`；`test/runtime/test_deepseek_v4_config.py` modified +150/-4 (154 lines); hunks: -27,7 +27,7; -402,12 +402,14 @@ def fake_moe_topk(*args, **kwargs):; symbols: fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts, __init__，涉及 `fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1 (31 lines); hunks: -25,6 +25,8; -185,6 +187,7 @@ def __init__(; symbols: __init__, forward
  - `test/runtime/test_deepseek_v4_config.py` modified +150/-4 (154 lines); hunks: -27,7 +27,7; -402,12 +402,14 @@ def fake_moe_topk(*args, **kwargs):; symbols: fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts, __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -25,6 +25,8 @@
+from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
+from tokenspeed_kernel.platform import pdl_enabled
@@ -185,6 +187,7 @@ def __init__(
+        weights_dtype: torch.dtype,
@@ -193,6 +196,7 @@ def __init__(
+        self.weights_dtype = weights_dtype
diff -- test/runtime/test_deepseek_v4_config.py
@@ -27,7 +27,7 @@
-from tokenspeed_kernel.platform import current_platform
+from tokenspeed_kernel.platform import current_platform, pdl_enabled
@@ -402,12 +402,14 @@ def fake_moe_topk(*args, **kwargs):
+                weights_dtype=torch.bfloat16,
-        assert (calls[0][0][2:6]) == (("sqrt_softplus", "topk", True, 2.0))
+        assert calls[0][0][2:6] == ("sqrt_softplus", "topk", True, 2.0)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +150/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2219 - perf(dsv41): Fuse attention preprocessing and share Q quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2219
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py` 等 20 个文件；关联提交 `2d328a89463a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+3051/-120，可读 patch 3912 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15 (135 lines); hunks: -76,6 +76,9; -85,7 +88,10; symbols: prepare_weight_scales, apply, __init__, forward，涉及 `prepare_weight_scales, apply, __init__`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11 (80 lines); hunks: -1022,20 +1022,34 @@ def compress(; -1053,9 +1067,41 @@ def write_global(; symbols: compress, write_global, select_global, forward_v41，涉及 `compress, write_global, select_global`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4 (18 lines); hunks: -124,7 +124,7 @@ def __init__(; -136,15 +136,21 @@ def _workspace(self, swa, positions, swa_rope_cache):; symbols: __init__, query_metadata, _workspace，涉及 `__init__, query_metadata, _workspace`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: _normalized_index_keys, _index_key_norm_rope, _validate_index_key_inputs, triton_dsv41_index_key_norm_rope，涉及 `_normalized_index_keys, _index_key_norm_rope, _validate_index_key_inputs`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15 (135 lines); hunks: -76,6 +76,9; -85,7 +88,10; symbols: prepare_weight_scales, apply, __init__, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11 (80 lines); hunks: -1022,20 +1022,34 @@ def compress(; -1053,9 +1067,41 @@ def write_global(; symbols: compress, write_global, select_global, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4 (18 lines); hunks: -124,7 +124,7 @@ def __init__(; -136,15 +136,21 @@ def _workspace(self, swa, positions, swa_rope_cache):; symbols: __init__, query_metadata, _workspace
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: _normalized_index_keys, _index_key_norm_rope, _validate_index_key_inputs, triton_dsv41_index_key_norm_rope
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` added +511/-0 (511 lines); hunks: -0,0 +1,511; symbols: _key_inputs, _key_reference, test_index_key_norm_rope_reference, test_index_key_norm_rope_retains_intermediate_bf16_rounding
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -76,6 +76,9 @@
+    IndexKeyInput,
+    IndexQueryInput,
+    index_query_rope_weights,
@@ -85,7 +88,10 @@
-from tokenspeed_kernel.ops.quantization import quantize_fp8
+from tokenspeed_kernel.ops.quantization import (
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1022,20 +1022,34 @@ def compress(
-        self, owner, main_kv, index_k, positions, request_indices, forward_mode
+        self,
+        owner,
+        main_kv,
+        index_k,
+        positions,
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -124,7 +124,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` added +668/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +165/-3
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` added +511/-0; `test/runtime/test_deepseek_v41_attention.py` added +378/-0; `test/runtime/test_deepseek_v41_cache.py` modified +237/-6
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2290 - perf(dsv41): Optimize sparse indexer scoring and Top-K preparation

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2290
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` 等 15 个文件；关联提交 `f6ef2a8c8c70`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+2169/-177，可读 patch 2829 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26 (112 lines); hunks: -1133,9 +1133,10 @@ def select_global(; -1186,7 +1187,13 @@ def select_global(; symbols: select_global，涉及 `select_global`；`python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5 (13 lines); hunks: -115,13 +115,16 @@ class V41CacheFormat:; symbols: V41CacheFormat，涉及 `V41CacheFormat`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -147,22 +147,29 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: groups, add，涉及 `groups, add`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3 (9 lines); hunks: -1028,9 +1028,12 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26 (112 lines); hunks: -1133,9 +1133,10 @@ def select_global(; -1186,7 +1187,13 @@ def select_global(; symbols: select_global
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5 (13 lines); hunks: -115,13 +115,16 @@ class V41CacheFormat:; symbols: V41CacheFormat
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -147,22 +147,29 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: groups, add
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3 (9 lines); hunks: -1028,9 +1028,12 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +547/-18 (565 lines); hunks: -22,8 +22,28; -33,50 +53,56; symbols: _sparse_inputs, expand, test_deferred_query_preprocessing_matches_explicit_rope
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1133,9 +1133,10 @@ def select_global(
-        Supply both only at an index source, otherwise None. A sharded indexer
-        must supply its head-reduction process group; replicated indexer heads
-        supply None. Candidates survive Reindex updates.
+        Sources may omit both when indexer_needs_scores is false; Reuse layers
+        always supply None. A sharded indexer must supply its head-reduction
+        process group; replicated indexer heads supply None. Candidates survive
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py
@@ -115,13 +115,16 @@ class V41CacheFormat:
+        # With three DSpark stages, two SWA pages are the smallest packing
+        # that keeps every group within 5% padding and index page strides
+        # divisible by 512 for native sparse scoring.
-            V41_SWA_GROUP_ID: 1,
-            V41_GLOBAL_R2_GROUP_ID: 22,
-            V41_GLOBAL_R1_GROUP_ID: 66,
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -147,22 +147,29 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` added +413/-0
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +547/-18; `test/runtime/test_deepseek_v41_cache.py` modified +301/-46; `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +258/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2377 - perf(dsv41): Reuse indexer metadata across attention layers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2377
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` 等 14 个文件；关联提交 `69e6f9b22e3e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+588/-61，可读 patch 1028 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17 (116 lines); hunks: -205,6 +205,19 @@ class V41SWAQueryPlan:; -262,6 +275,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend, __init__，涉及 `V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1 (9 lines); hunks: -1572,6 +1572,8 @@ def forward(; -1584,7 +1586,9 @@ def forward(; symbols: forward, _run_layer, encoder_forward, narrowing_forward，涉及 `forward, _run_layer, encoder_forward`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +140/-0 (140 lines); hunks: -20,6 +20,8; -648,3 +650,141 @@ def run():; symbols: run, test_sparse_metadata_reuses_only_matching_input_geometry, test_sparse_metadata_reuse_across_streams_and_graph_replay, test_full_metadata_reuses_schedule_and_refreshes_live_inputs，涉及 `run, test_sparse_metadata_reuses_only_matching_input_geometry, test_sparse_metadata_reuse_across_streams_and_graph_replay`；`test/runtime/test_deepseek_v41_cache.py` modified +133/-0 (133 lines); hunks: -215,6 +215,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -231,6 +233,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute, scored，涉及 `test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17 (116 lines); hunks: -205,6 +205,19 @@ class V41SWAQueryPlan:; -262,6 +275,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1 (9 lines); hunks: -1572,6 +1572,8 @@ def forward(; -1584,7 +1586,9 @@ def forward(; symbols: forward, _run_layer, encoder_forward, narrowing_forward
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +140/-0 (140 lines); hunks: -20,6 +20,8; -648,3 +650,141 @@ def run():; symbols: run, test_sparse_metadata_reuses_only_matching_input_geometry, test_sparse_metadata_reuse_across_streams_and_graph_replay, test_full_metadata_reuses_schedule_and_refreshes_live_inputs
  - `test/runtime/test_deepseek_v41_cache.py` modified +133/-0 (133 lines); hunks: -215,6 +215,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -231,6 +233,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute, scored
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +69/-34 (103 lines); hunks: -26,6 +26,7; -333,12 +334,15 @@ def _sparse_candidate_scores(; symbols: _sparse_candidate_scores
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -205,6 +205,19 @@ class V41SWAQueryPlan:
+@dataclass
+class V41IndexGeometry:
+    # positions, request_indices and source_table are never read back: they
+    # pin the tensors whose id()s key the per-invocation geometry cache, so a
+    # freed tensor's id cannot be reused for a false hit while the entry lives.
+    positions: torch.Tensor
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1572,6 +1572,8 @@ def forward(
+        backend = ctx.attn_backend
+        backend.begin_indexer_forward()
@@ -1584,7 +1586,9 @@ def forward(
-        return self.finish_forward(hidden, captured, ctx)
+        output = self.finish_forward(hidden, captured, ctx)
+        backend.end_indexer_forward()
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -20,6 +20,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +69/-34; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_metadata.py` added +55/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +26/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +31/-1
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +140/-0; `test/runtime/test_deepseek_v41_cache.py` modified +133/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2378 - fix(dsv41): derive image routing masks from multimodal spans

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2378
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `c6027a816540`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+109/-4，可读 patch 160 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -147,8 +147,8; -1717,6 +1717,34 @@ def allocate_decoder_state(self, rows: int) -> V41RowState:; symbols: allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM, prepare_model_kwargs，涉及 `allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM`；`test/runtime/test_deepseek_v41_inputs.py` modified +75/-0 (75 lines); hunks: -34,6 +34,7; -56,6 +57,13; symbols: test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp，涉及 `test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -147,8 +147,8; -1717,6 +1717,34 @@ def allocate_decoder_state(self, rows: int) -> V41RowState:; symbols: allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM, prepare_model_kwargs
  - `test/runtime/test_deepseek_v41_inputs.py` modified +75/-0 (75 lines); hunks: -34,6 +34,7; -56,6 +57,13; symbols: test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -147,8 +147,8 @@
+    MultimodalForwardContext,
-    is_mm_pad_value_for,
@@ -1717,6 +1717,34 @@ def allocate_decoder_state(self, rows: int) -> V41RowState:
+def _image_mask_from_spans(
+    input_ids: torch.Tensor, mm_context: MultimodalForwardContext
+) -> torch.Tensor:
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -34,6 +34,7 @@
+from torch import nn
@@ -56,6 +57,13 @@
+from tokenspeed.runtime.multimodal.embedder import MultimodalEmbedder, pad_input_tokens
+from tokenspeed.runtime.multimodal.inputs import (
+    Modality,
+    MultimodalDataItem,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +75/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2477 - fix(dsv41): address the post-merge review of the DSV4.1 performance PRs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2477
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` 等 18 个文件；关联提交 `d6c64a4b6851`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+724/-333，可读 patch 1764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28 (100 lines); hunks: -36,7 +36,8; -155,7 +156,6; symbols: prepare_weight_scales, apply, __init__, forward，涉及 `prepare_weight_scales, apply, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37 (37 lines); hunks: -56,7 +56,6; -83,7 +82,6; symbols: from_config, build_engram_previous_tokens, EngramHashState，涉及 `from_config, build_engram_previous_tokens, EngramHashState`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5 (7 lines); hunks: -146,11 +146,8 @@ def _workspace(self, swa, positions, swa_rope_cache, swa_no...; symbols: _workspace，涉及 `_workspace`；`python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4 (5 lines); hunks: -513,7 +513,7 @@ def forward_normal(; -530,9 +530,6 @@ def forward_normal(; symbols: forward_normal，涉及 `forward_normal`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28 (100 lines); hunks: -36,7 +36,8; -155,7 +156,6; symbols: prepare_weight_scales, apply, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37 (37 lines); hunks: -56,7 +56,6; -83,7 +82,6; symbols: from_config, build_engram_previous_tokens, EngramHashState
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5 (7 lines); hunks: -146,11 +146,8 @@ def _workspace(self, swa, positions, swa_rope_cache, swa_no...; symbols: _workspace
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4 (5 lines); hunks: -513,7 +513,7 @@ def forward_normal(; -530,9 +530,6 @@ def forward_normal(; symbols: forward_normal
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +3/-0 (3 lines); hunks: -1544,6 +1544,9 @@ def forward_v41(; symbols: forward_v41
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -36,7 +36,8 @@
-fields. The runner owns refresh/overlap/rollback and can use stable input views.
+fields. The runner owns refresh, overlap and the accepted-history commit, and can
+use stable input views.
@@ -155,7 +156,6 @@
-    substitute_mm_pad_,
@@ -335,16 +335,31 @@ def prepare_weight_scales(self, layer: nn.Module) -> None:
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -56,7 +56,6 @@
-from collections.abc import Sequence
@@ -83,7 +82,6 @@
-DEAD_TOKEN_ID = -1
@@ -205,41 +203,6 @@ def from_config(cls, config) -> EngramLayout:
-def build_engram_previous_tokens(
-    token_histories: Sequence[Sequence[int]],
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -146,11 +146,8 @@ def _workspace(self, swa, positions, swa_rope_cache, swa_norm_weight, swa_norm_e
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +3/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +54/-87
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +90/-19; `test/runtime/test_deepseek_v4_config.py` modified +37/-69
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2484 - test(dsv41): run the V4.1 runtime tests in the per-commit CI suite

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2484
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_eval.py` 等 10 个文件；关联提交 `3fa6135f4f42`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+106/-12，可读 patch 342 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0 (6 lines); hunks: -29,6 +29,7; -38,6 +39,11; symbols: base_tokenizer，涉及 `base_tokenizer`；`test/runtime/test_deepseek_v41_vision.py` modified +12/-1 (13 lines); hunks: -20,17 +20,25; -159,7 +167,10 @@ def test_packed_metadata_and_rope():; symbols: _model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation，涉及 `_model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation`；`test/runtime/test_deepseek_v41_engram.py` modified +11/-1 (12 lines); hunks: -44,6 +44,7; -59,6 +60,11; symbols: build_engram_previous_tokens, test_cuda_quantized_projection_forward，涉及 `build_engram_previous_tokens, test_cuda_quantized_projection_forward`；`test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -32,6 +32,7; -91,6 +92,11; symbols: test_cuda_exact_fp8_linear_and_engram_method，涉及 `test_cuda_exact_fp8_linear_and_engram_method`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0 (6 lines); hunks: -29,6 +29,7; -38,6 +39,11; symbols: base_tokenizer
  - `test/runtime/test_deepseek_v41_vision.py` modified +12/-1 (13 lines); hunks: -20,17 +20,25; -159,7 +167,10 @@ def test_packed_metadata_and_rope():; symbols: _model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation
  - `test/runtime/test_deepseek_v41_engram.py` modified +11/-1 (12 lines); hunks: -44,6 +44,7; -59,6 +60,11; symbols: build_engram_previous_tokens, test_cuda_quantized_projection_forward
  - `test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -32,6 +32,7; -91,6 +92,11; symbols: test_cuda_exact_fp8_linear_and_engram_method
  - `test/runtime/test_deepseek_v41_cache.py` modified +10/-1 (11 lines); hunks: -18,6 +18,8; -70,6 +72,11; symbols: test_packed_compressor_rejected_suffix_every_acceptance
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_tokenizer.py
@@ -29,6 +29,7 @@
+import sys
@@ -38,6 +39,11 @@
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from ci_system.ci_register import register_cuda_ci  # noqa: E402
+register_cuda_ci(est_time=20, suite="runtime-1gpu")
diff -- test/runtime/test_deepseek_v41_vision.py
@@ -20,17 +20,25 @@
+import os
+import sys
+from tokenspeed_kernel.platform import current_platform
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from ci_system.ci_register import register_cuda_ci  # noqa: E402
+register_cuda_ci(est_time=30, suite="runtime-1gpu")
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -44,6 +44,7 @@
+from tokenspeed_kernel.platform import current_platform
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0; `test/runtime/test_deepseek_v41_vision.py` modified +12/-1; `test/runtime/test_deepseek_v41_engram.py` modified +11/-1; `test/runtime/test_deepseek_v41_model.py` modified +7/-5; `test/runtime/test_deepseek_v41_cache.py` modified +10/-1; `test/runtime/test_deepseek_v41_attention.py` modified +7/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2494 - test(kernel): consolidate torch references under numerics/torch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2494
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` 等 9 个文件；关联提交 `323beb2ebd3f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 183 个文件，+7097/-3546，可读 patch 14764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` added +448/-0 (448 lines); hunks: -0,0 +1,448; symbols: torch_dsv41_cache_quantize, torch_dsv41_compressor_pairs, slot, dsv41_key_norm_rope，涉及 `torch_dsv41_cache_quantize, torch_dsv41_compressor_pairs, slot`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +12/-89 (101 lines); hunks: -25,6 +25,9; -149,97 +152,17 @@ def select(query, head_weights, solution):; symbols: select, _unpack_fp4, _reference_sparse_scores, _check_sparse_selection，涉及 `select, _unpack_fp4, _reference_sparse_scores`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +14/-78 (92 lines); hunks: -26,6 +26,10; -44,43 +48,6 @@ def device():; symbols: device, _reference_quantize, _make_cache, test_cache_quantization_bytes_and_scales，涉及 `device, _reference_quantize, _make_cache`；`tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +18/-63 (81 lines); hunks: -24,8 +24,13; -66,18 +71,6 @@ def _inputs(device, dtype):; symbols: _inputs, _oracle, _check, run_index_scan_graph_oracle，涉及 `_inputs, _oracle, _check`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` added +448/-0 (448 lines); hunks: -0,0 +1,448; symbols: torch_dsv41_cache_quantize, torch_dsv41_compressor_pairs, slot, dsv41_key_norm_rope
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +12/-89 (101 lines); hunks: -25,6 +25,9; -149,97 +152,17 @@ def select(query, head_weights, solution):; symbols: select, _unpack_fp4, _reference_sparse_scores, _check_sparse_selection
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +14/-78 (92 lines); hunks: -26,6 +26,10; -44,43 +48,6 @@ def device():; symbols: device, _reference_quantize, _make_cache, test_cache_quantization_bytes_and_scales
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +18/-63 (81 lines); hunks: -24,8 +24,13; -66,18 +71,6 @@ def _inputs(device, dtype):; symbols: _inputs, _oracle, _check, run_index_scan_graph_oracle
  - `test/runtime/test_deepseek_v4_config.py` modified +15/-46 (61 lines); hunks: -19,6 +19,10; -100,17 +104,6 @@ def _fake_pool(*group_specs, **arena_attrs) -> SimpleNamesp...; symbols: _fake_pool, _mhc_sinkhorn_reference, _mhc_pre_reference, _mhc_post_reference
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py
@@ -0,0 +1,448 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -25,6 +25,9 @@
+from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
+    torch_dsv41_sparse_scores,
+)
@@ -149,97 +152,17 @@ def select(query, head_weights, solution):
-def _unpack_fp4(payload, scales):
-    """Decode E2M1/UE8M0 independently of the production packing kernels."""
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -26,6 +26,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` added +448/-0
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +12/-89; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +14/-78; `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +18/-63; `test/runtime/test_deepseek_v4_config.py` modified +15/-46; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +15/-17; `test/runtime/test_deepseek_v41_model.py` modified +2/-20
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2480 - perf(dsv41): apply various fusion optimizations

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2480
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_attention.py` 等 10 个文件；关联提交 `5794e514edbd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+1476/-80，可读 patch 2465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22 (186 lines); hunks: -86,20 +86,28; -111,6 +119,7; symbols: apply_with_activation, _v41_hc_input, _all_reduce_output, _reduce_hc_post，涉及 `apply_with_activation, _v41_hc_input, _all_reduce_output`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1 (24 lines); hunks: -1517,8 +1517,12 @@ def forward_v41(; -1607,6 +1611,7 @@ def forward_v41(; symbols: forward_v41, forward_decode，涉及 `forward_v41, forward_decode`；`python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4 (19 lines); hunks: -506,9 +506,14 @@ def forward_normal(; -530,7 +535,7 @@ def forward_normal(; symbols: forward_normal, forward，涉及 `forward_normal, forward`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2 (9 lines); hunks: -170,15 +170,20 @@ def forward_v41(; symbols: forward_v41, _kernel_forward，涉及 `forward_v41, _kernel_forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22 (186 lines); hunks: -86,20 +86,28; -111,6 +119,7; symbols: apply_with_activation, _v41_hc_input, _all_reduce_output, _reduce_hc_post
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1 (24 lines); hunks: -1517,8 +1517,12 @@ def forward_v41(; -1607,6 +1611,7 @@ def forward_v41(; symbols: forward_v41, forward_decode
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4 (19 lines); hunks: -506,9 +506,14 @@ def forward_normal(; -530,7 +535,7 @@ def forward_normal(; symbols: forward_normal, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2 (9 lines); hunks: -170,15 +170,20 @@ def forward_v41(; symbols: forward_v41, _kernel_forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +148/-0 (148 lines); hunks: -26,6 +26,7; -83,15 +84,24; symbols: gluon_mm_a16w16_decode_gfx950, gluon_dsv4_linear_fp32_gfx950, gluon_grouped_bf16_projection_gfx950, gluon_grouped_bf16_projection_fp8_gfx950
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -86,20 +86,28 @@
+    grouped_bf16_projection_quantize_fp8,
+    silu_and_mul_quantize_fp8_group32,
+from tokenspeed_kernel.ops.residual import mhc_apply_pre_quantize_fp8
-from tokenspeed.runtime.distributed.comm_ops import all_reduce
+from tokenspeed.runtime.distributed.comm_ops import (
+    acquire_all_reduce_outputs,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1517,8 +1517,12 @@ def forward_v41(
+        out_rope_cache=None,
-        """Joint SWA/global attention; returns BF16 [T,Hlocal,512], BEFORE inverse RoPE.
+        """Joint SWA/global attention; returns BF16 [T,Hlocal,512].
+        The output is BEFORE inverse RoPE unless out_rope_cache (the inverse
+        FP32 [positions,64] table) is given; then it is rotated with it.
@@ -1607,6 +1611,7 @@ def forward_v41(
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -506,9 +506,14 @@ def forward_normal(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +148/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py` modified +96/-8
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2511 - fix(dsv41): post-process weights after the loader frame releases them

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2511
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `b6cc3882a0f4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+29/-1，可读 patch 58 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1 (7 lines); hunks: -2517,7 +2517,6 @@ def _load_text_weights(; -2638,6 +2637,12 @@ def text_weights():; symbols: _load_text_weights, _load_missing_engram_tables, text_weights，涉及 `_load_text_weights, _load_missing_engram_tables, text_weights`；`test/runtime/test_deepseek_v41_model.py` modified +23/-0 (23 lines); hunks: -33,6 +33,7; -2407,6 +2408,28 @@ def test_strict_checkpoint_load_tp4_ep4(monkeypatch, rank...; symbols: test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights，涉及 `test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1 (7 lines); hunks: -2517,7 +2517,6 @@ def _load_text_weights(; -2638,6 +2637,12 @@ def text_weights():; symbols: _load_text_weights, _load_missing_engram_tables, text_weights
  - `test/runtime/test_deepseek_v41_model.py` modified +23/-0 (23 lines); hunks: -33,6 +33,7; -2407,6 +2408,28 @@ def test_strict_checkpoint_load_tp4_ep4(monkeypatch, rank...; symbols: test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2517,7 +2517,6 @@ def _load_text_weights(
-        self.post_load_weights()
@@ -2638,6 +2637,12 @@ def text_weights():
+            # Post-process only after the loader's frame is gone: its
+            # parameter dict still references every loaded expert tensor, so
+            # interleaving the experts there kept the loader-format copies
+            # alive and doubled the expert footprint at the peak (TP4 + EP4 on
diff -- test/runtime/test_deepseek_v41_model.py
@@ -33,6 +33,7 @@
+import weakref
@@ -2407,6 +2408,28 @@ def test_strict_checkpoint_load_tp4_ep4(monkeypatch, rank, prefixed, reverse, tm
+def test_post_load_can_free_the_loaded_experts(monkeypatch, tmp_path):
+    """Post-processing replaces loader-format experts (on sm90 the MXFP4
+    interleave); nothing the load built may still reference them then, or
+    every replaced tensor stays alive and the expert footprint doubles."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +23/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2512 - fix(dspark): support dsv41 DSpark with TP1 attention and fused EP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2512
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py` 等 7 个文件；关联提交 `3e79886acd82`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 22 个文件，+234/-78，可读 patch 670 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9 (18 lines); hunks: -45,9 +45,9; -1620,16 +1620,16 @@ def __init__(; symbols: __init__, narrowing_forward，涉及 `__init__, narrowing_forward`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2 (4 lines); hunks: -251,8 +251,8 @@ def local_base_logits(; symbols: local_base_logits, __init__，涉及 `local_base_logits, __init__`；`test/runtime/test_deepseek_v41_dspark.py` modified +83/-2 (85 lines); hunks: -655,7 +655,10 @@ def _assert_drafts_follow_their_rows(adapter, windows, pool):; -727,6 +730,11 @@ def run(order):; symbols: _assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts, test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph，涉及 `_assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29 (82 lines); hunks: -91,8 +91,6 @@ def __init__(; -115,25 +113,21 @@ def __init__(; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens, wire_target，涉及 `__init__, _validate_tp_only_mapping, idle_forward_global_num_tokens`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9 (18 lines); hunks: -45,9 +45,9; -1620,16 +1620,16 @@ def __init__(; symbols: __init__, narrowing_forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2 (4 lines); hunks: -251,8 +251,8 @@ def local_base_logits(; symbols: local_base_logits, __init__
  - `test/runtime/test_deepseek_v41_dspark.py` modified +83/-2 (85 lines); hunks: -655,7 +655,10 @@ def _assert_drafts_follow_their_rows(adapter, windows, pool):; -727,6 +730,11 @@ def run(order):; symbols: _assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts, test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29 (82 lines); hunks: -91,8 +91,6 @@ def __init__(; -115,25 +113,21 @@ def __init__(; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens, wire_target
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +8/-9 (17 lines); hunks: -34,15 +34,17 @@ def test_draft_idle_global_num_tokens_match_multi_step_decod...; -51,20 +53,17 @@ def test_draft_idle_global_num_tokens_match_multi_step_decod...; symbols: test_draft_idle_global_num_tokens_match_multi_step_decode_shape, test_block_drafters_idle_with_one_forward_of_the_targets_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -45,9 +45,9 @@
-reports them as ``ctx.captured_rows``. PP, CP and narrowing under attention DP
-are not implemented. Attention and MoE TPxEP widths must match to keep the HC
-stream replicated on attention TP.
+reports them as ``ctx.captured_rows``. PP and CP are not implemented.
+Attention and MoE TPxEP widths match, or fused EP keeps attention/dense/MoE
+TP1 rows local. Its dispatch exchanges actual counts after CED narrowing.
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -251,8 +251,8 @@ def local_base_logits(
-        if mapping.attn.dp_size != 1 or mapping.pp_size != 1:
-            raise NotImplementedError("V4.1 DSpark requires attention DP=PP=1")
+        if mapping.pp_size != 1:
+            raise NotImplementedError("V4.1 DSpark requires PP=1")
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -655,7 +655,10 @@ def _assert_drafts_follow_their_rows(adapter, windows, pool):
-            model=adapter, mapping=adapter.mapping, device="cuda:0"
+            model=adapter,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +83/-2; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +8/-9; `test/runtime/test_deepseek_v4_config.py` modified +0/-9; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2274 - feat(dsv41): context parallelism with QCP, KVP and DCP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2274
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` 等 19 个文件；关联提交 `d1231abc428f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 30 个文件，+2497/-75，可读 patch 3357 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44 (518 lines); hunks: -42,13 +42,16; -58,6 +61,14; symbols: V41CompressorPlan, DeepseekV41AttentionBackend, __init__, validate_cache_pool，涉及 `V41CompressorPlan, DeepseekV41AttentionBackend, __init__`；`python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: gather_paged_history, gather_decode_history，涉及 `gather_paged_history, gather_decode_history`；`python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -55,13 +55,28 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -98,12 +113,48 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: DeepseekV41Config, generate，涉及 `DeepseekV41Config, generate`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2 (31 lines); hunks: -1137,17 +1137,43 @@ def forward(; -1156,6 +1182,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44 (518 lines); hunks: -42,13 +42,16; -58,6 +61,14; symbols: V41CompressorPlan, DeepseekV41AttentionBackend, __init__, validate_cache_pool
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: gather_paged_history, gather_decode_history
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -55,13 +55,28 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -98,12 +113,48 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: DeepseekV41Config, generate
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2 (31 lines); hunks: -1137,17 +1137,43 @@ def forward(; -1156,6 +1182,7 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-2 (17 lines); hunks: -221,6 +221,7 @@ def add(; -276,7 +277,10 @@ def token_capacity(self, layout: CacheLayout, num_lcm_block...; symbols: add, token_capacity, workspace_bytes
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -42,13 +42,16 @@
+import logging
+from tokenspeed_kernel.ops.attention.dsv4._triton.dcp import normalize_dcp_partials
+from tokenspeed.runtime.distributed.comm_ops import all_gather
@@ -58,6 +61,14 @@
+from tokenspeed.runtime.layers.attention.dcp.comm import (
+    combine_attention_partials,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py
@@ -0,0 +1,116 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py
@@ -55,13 +55,28 @@ class DeepseekV41Config(SoftmaxAttnConfig):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-2; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-0
  - tests: `test/runtime/test_deepseek_v41_kvp.py` added +436/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41_dcp.py` added +171/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_kvp.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_dcp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2529 - feat(numerics): plan batch-invariant kernels by capability

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2529
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `bc7edb188843`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 74 个文件，+2600/-277，可读 patch 4450 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) ->...; symbols: process_weights_after_loading, prepare_weight_scales，涉及 `process_weights_after_loading, prepare_weight_scales`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) ->...; symbols: process_weights_after_loading, prepare_weight_scales
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) -> None:
+        # Plans the batch-invariant GEMM under a bitwise envelope.
+        layer.quant_method.process_weights_after_loading(layer)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2269 - perf(amd): port recent gfx950 optimizations to gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2269
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` 等 8 个文件；关联提交 `873111dc2e5d`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+2626/-935，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +16/-7 (23 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +826/-283 (1109 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +319/-105 (424 lines)；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +65/-27 (92 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +16/-7 (23 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +826/-283 (1109 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +319/-105 (424 lines)
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +65/-27 (92 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/gluon.py` modified +82/-6 (88 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +16/-7; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +826/-283; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +319/-105; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/gluon.py` modified +82/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +70/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +4/-51
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +65/-27; `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py` renamed +38/-15
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2595 - Fix(test): add timeout diagnostics for DSV4.1 registration

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2595
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/test_dsv41_registration.py`；关联提交 `3ecb1c4ee2a3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+71/-18，可读 patch 124 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/test_dsv41_registration.py` modified +71/-18 (89 lines); hunks: -31,11 +31,49 @@ def test_dsv41_registration_from_empty_registry(entrypoint):; -59,17 +97,21 @@ def test_dsv41_registration_from_empty_registry(entrypoint):; symbols: test_dsv41_registration_from_empty_registry, log，涉及 `test_dsv41_registration_from_empty_registry, log`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/test_dsv41_registration.py` modified +71/-18 (89 lines); hunks: -31,11 +31,49 @@ def test_dsv41_registration_from_empty_registry(entrypoint):; -59,17 +97,21 @@ def test_dsv41_registration_from_empty_registry(entrypoint):; symbols: test_dsv41_registration_from_empty_registry, log
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/test_dsv41_registration.py
@@ -31,11 +31,49 @@ def test_dsv41_registration_from_empty_registry(entrypoint):
+import faulthandler
+import os
+import time
+started = time.monotonic()
+def log(phase):
+    try:
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/test_dsv41_registration.py` modified +71/-18
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/test_dsv41_registration.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2483 - feat(l3): make the global L3 cache asynchronous with a Host-only executor

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2483
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `a6eebd7b40fb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 130 个文件，+12949/-7672，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +24/-21 (45 lines)；`test/runtime/test_deepseek_v41_engram.py` modified +2/-3 (5 lines)；`python/tokenspeed/runtime/layers/logits_processor.py` modified +130/-18 (148 lines)；`python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +32/-28 (60 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +24/-21 (45 lines)
  - `test/runtime/test_deepseek_v41_engram.py` modified +2/-3 (5 lines)
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +130/-18 (148 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +32/-28 (60 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +32/-24 (56 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +24/-21; `test/runtime/test_deepseek_v41_engram.py` modified +2/-3
  - runtime: `python/tokenspeed/runtime/layers/logits_processor.py` modified +130/-18; `python/tokenspeed/runtime/layers/attention/backends/paged/flashmla.py` modified +32/-28; `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +32/-24; `python/tokenspeed/runtime/entrypoints/engine.py` modified +16/-22; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +12/-11; `python/tokenspeed/runtime/execution/model_executor.py` modified +8/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2491 - perf(dsv41): speed up decode MoE experts and router on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2491
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `11dbfba56ec0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+509/-21，可读 patch 817 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0 (32 lines); hunks: -90,13 +90,15; -136,6 +138,7; symbols: _routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer，涉及 `_routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0 (32 lines); hunks: -90,13 +90,15; -136,6 +138,7; symbols: _routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -90,13 +90,15 @@
+from tokenspeed_kernel.ops.moe import moe_topk
+from tokenspeed_kernel.selection import NoKernelFoundError
@@ -136,6 +138,7 @@
+from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
@@ -1337,6 +1340,35 @@ def _routing_inputs(self, hidden_states, image_mask):
+    def _compute_topk_output(self, hidden_states, image_mask):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2547 - feat(spec): add EAGLE-4 speculative decoding

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2547
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `d64e1dd5748f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+14704/-335，可读 patch 16913 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +13/-3 (16 lines); hunks: -183,7 +183,9 @@ def _fill(ib, runtime, op, snapshot):; -199,7 +201,8 @@ def test_decode_override_clears_only_consumed_flags_without_...; symbols: _fill, test_decode_override_clears_only_consumed_flags_without_host_sync, execute, test_forced_single_token_resets_draft_tree_parents，涉及 `_fill, test_decode_override_clears_only_consumed_flags_without_host_sync, execute`；`test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines); hunks: -816,6 +816,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; -854,6 +855,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: refresh_decode_metadata，涉及 `refresh_decode_metadata`；`test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -328,6 +328,7 @@ def test_packed_refresh_positions_padding_and_token_count(; -1504,6 +1505,7 @@ def test_target_runner_refresh_omits_num_extends_after_mix...; symbols: test_packed_refresh_positions_padding_and_token_count, test_target_runner_refresh_omits_num_extends_after_mixed_metadata，涉及 `test_packed_refresh_positions_padding_and_token_count, test_target_runner_refresh_omits_num_extends_after_mixed_metadata`；`python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0 (751 lines); hunks: -0,0 +1,751; symbols: _expect, validate_draft_config, draft_uses_rope, _module_name，涉及 `_expect, validate_draft_config, draft_uses_rope`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +13/-3 (16 lines); hunks: -183,7 +183,9 @@ def _fill(ib, runtime, op, snapshot):; -199,7 +201,8 @@ def test_decode_override_clears_only_consumed_flags_without_...; symbols: _fill, test_decode_override_clears_only_consumed_flags_without_host_sync, execute, test_forced_single_token_resets_draft_tree_parents
  - `test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines); hunks: -816,6 +816,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; -854,6 +855,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: refresh_decode_metadata
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -328,6 +328,7 @@ def test_packed_refresh_positions_padding_and_token_count(; -1504,6 +1505,7 @@ def test_target_runner_refresh_omits_num_extends_after_mix...; symbols: test_packed_refresh_positions_padding_and_token_count, test_target_runner_refresh_omits_num_extends_after_mixed_metadata
  - `python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0 (751 lines); hunks: -0,0 +1,751; symbols: _expect, validate_draft_config, draft_uses_rope, _module_name
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +103/-42 (145 lines); hunks: -24,6 +24,7; -55,6 +56,9; symbols: ModelExecutorConfig, spec_draft_tree, from_server_args
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -183,7 +183,9 @@ def _fill(ib, runtime, op, snapshot):
-    ib.fill_input_buffers(op, runtime, sum(op.input_lengths), ngram_inputs=snapshot)
+    total = sum(op.input_lengths)
+    ids = ib.fill_input_buffers(op, runtime, total)
+    ib.load_round_inputs(op, runtime, total, ids, ngram_inputs=snapshot)
@@ -199,7 +201,8 @@ def test_decode_override_clears_only_consumed_flags_without_host_sync(buffers):
-        ib.fill_input_buffers(op, runtime, 2, ngram_inputs=snapshot)
diff -- test/runtime/test_deepseek_v4_config.py
@@ -816,6 +816,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+            settle=lambda: None,
@@ -854,6 +855,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+            settle=lambda: None,
@@ -1005,6 +1007,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+            settle=lambda: None,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -328,6 +328,7 @@ def test_packed_refresh_positions_padding_and_token_count(
+            settle=lambda: None,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +13/-3; `test/runtime/test_deepseek_v4_config.py` modified +3/-0; `test/runtime/test_deepseek_v41_cache.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/models/llama_eagle4.py` added +751/-0; `python/tokenspeed/runtime/execution/model_executor.py` modified +103/-42; `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +31/-4; `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` modified +25/-1; `python/tokenspeed/runtime/models/nemotron_h.py` modified +21/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2652 - fix: align GDN benchmark and executor test checkpoint settings

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2652
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `09ca2a537198`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+3/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/gdn.py` modified +2/-0 (2 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/gdn.py` modified +2/-0 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/gdn.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2552 - perf(dsv41): gather Engram embeddings from strided hash IDs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2552
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`；关联提交 `f8abcfcff8b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+172/-8，可读 patch 259 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1 (6 lines); hunks: -676,10 +676,14 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward，涉及 `forward`；`test/runtime/test_deepseek_v41_engram.py` modified +34/-0 (34 lines); hunks: -374,6 +374,40 @@ def test_scale_bytes_and_loader_validation():; symbols: test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model，涉及 `test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1 (6 lines); hunks: -676,10 +676,14 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward
  - `test/runtime/test_deepseek_v41_engram.py` modified +34/-0 (34 lines); hunks: -374,6 +374,40 @@ def test_scale_bytes_and_loader_validation():; symbols: test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -676,10 +676,14 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:
+            # Each layer's 2D hash slice can be gathered directly; retain the
+            # contiguous fallback for arbitrary leading dimensions.
+            if indices.ndim != 2:
+                indices = indices.contiguous()
-                indices.contiguous(),
+                indices,
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -374,6 +374,40 @@ def test_scale_bytes_and_loader_validation():
+@pytest.mark.parametrize(
+    "device",
+    [
+        "cpu",
+        pytest.param(
+            "cuda",
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +34/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #1767 - perf(mhc): Optimize prefill with MegaMHC and decode with fused all-reduce

- 链接: https://github.com/lightseekorg/tokenspeed/pull/1767
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `3b684074c0ef`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 27 个文件，+2697/-158，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +339/-106 (445 lines)；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines)；`test/runtime/test_deepseek_v41_model.py` modified +898/-4 (902 lines)；`test/runtime/test_deepseek_v41_dspark.py` modified +21/-2 (23 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +339/-106 (445 lines)
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +898/-4 (902 lines)
  - `test/runtime/test_deepseek_v41_dspark.py` modified +21/-2 (23 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +339/-106; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +898/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +21/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2554 - perf(dspark): resolve proposals into the final token table

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2554
- 状态/时间: merged / 2026-10-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark_sampling.py`；关联提交 `c2127e86c9e3`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+125/-6，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +4/-1 (5 lines)；`test/runtime/test_deepseek_v41_dspark_sampling.py` added +106/-0 (106 lines)；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-5 (6 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +4/-1 (5 lines)
  - `test/runtime/test_deepseek_v41_dspark_sampling.py` added +106/-0 (106 lines)
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-5 (6 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +4/-1; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-5
  - tests: `test/runtime/test_deepseek_v41_dspark_sampling.py` added +106/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark_sampling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2555 - perf(dspark): build attention workspace in its final layout

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2555
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `ec66897fe0c0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+511/-25，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +11/-12 (23 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +254/-13 (267 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +48/-0 (48 lines)；`test/runtime/test_deepseek_v41_dspark.py` modified +18/-0 (18 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +11/-12 (23 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +254/-13 (267 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +48/-0 (48 lines)
  - `test/runtime/test_deepseek_v41_dspark.py` modified +18/-0 (18 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +11/-12; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +254/-13; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +48/-0
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +18/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2603 - feat(engine): run every engine rank on the Rust control plane (RFC 0002)

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2603
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `eb67f442377e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 400 个文件，+37838/-37392，可读 patch 79146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +66/-79 (145 lines); hunks: -28,9 +28,7; -39,10 +37,7; symbols: _hash_params, _ngram_inputs, _fill, test_decode_override_clears_only_consumed_flags_without_host_sync，涉及 `_hash_params, _ngram_inputs, _fill`；`test/runtime/test_deepseek_v41_cache.py` modified +14/-74 (88 lines); hunks: -1128,7 +1128,7 @@ def test_dspark_windows_join_the_swa_group():; -1140,24 +1140,27 @@ def test_dspark_windows_join_the_swa_group():; symbols: test_dspark_windows_join_the_swa_group, test_pd_contract_plan_and_manifest, _group_fields, test_pd_contract_describes_every_group_and_field，涉及 `test_dspark_windows_join_the_swa_group, test_pd_contract_plan_and_manifest, _group_fields`；`python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown，涉及 `_ignore_threading_atexit, __init__, shutdown`；`python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +66/-79 (145 lines); hunks: -28,9 +28,7; -39,10 +37,7; symbols: _hash_params, _ngram_inputs, _fill, test_decode_override_clears_only_consumed_flags_without_host_sync
  - `test/runtime/test_deepseek_v41_cache.py` modified +14/-74 (88 lines); hunks: -1128,7 +1128,7 @@ def test_dspark_windows_join_the_swa_group():; -1140,24 +1140,27 @@ def test_dspark_windows_join_the_swa_group():; symbols: test_dspark_windows_join_the_swa_group, test_pd_contract_plan_and_manifest, _group_fields, test_pd_contract_describes_every_group_and_field
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121 (433 lines); hunks: -39,11 +39,13; -56,21 +58,20 @@ def _ignore_threading_atexit(*args, **kwargs) -> None:; symbols: _ignore_threading_atexit, __init__, shutdown
  - `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1 (2 lines); hunks: -39,7 +39,7
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0 (0 lines)
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -28,9 +28,7 @@
-from concurrent.futures import Future
-from dataclasses import FrozenInstanceError
@@ -39,10 +37,7 @@
-from tokenspeed.runtime.engine.scheduler_utils import (
-    engram_context_len,
-    ngram_inputs_for_forward,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1128,7 +1128,7 @@ def test_dspark_windows_join_the_swa_group():
-    assert {f.field_id for f in contract.fields_for_group(SWA)} >= {
+    assert _group_fields(contract, SWA) >= {
@@ -1140,24 +1140,27 @@ def test_dspark_windows_join_the_swa_group():
-@pytest.mark.parametrize("dspark", [False, True])
-def test_pd_contract_plan_and_manifest(dspark):
-    import numpy as np
diff -- python/tokenspeed/runtime/entrypoints/engine.py
@@ -39,11 +39,13 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +66/-79; `test/runtime/test_deepseek_v41_cache.py` modified +14/-74
  - runtime: `python/tokenspeed/runtime/entrypoints/engine.py` modified +312/-121; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` modified +1/-1; `python/tokenspeed/runtime/execution/model_executor.py` modified +0/-0; `python/tokenspeed/runtime/layers/logits_processor.py` modified +0/-0; `python/tokenspeed/runtime/multimodal/inputs.py` modified +0/-0; `tokenspeed-engine/crates/ts-wire/src/multimodal.rs` added +0/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2557 - perf(dsv41): fuse indexer RoPE and projection-weight scaling

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2557
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `c5b1dbed5a30`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+191/-6，可读 patch 277 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -82,6 +82,7; -819,6 +820,11 @@ def forward(; symbols: forward, key，涉及 `forward, key`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +86/-0 (86 lines); hunks: -1645,3 +1645,89 @@ def run(outputs):; symbols: run, test_indexer_rope_weights_match_separate_operations, test_indexer_rope_weight_dispatch_graph_replay，涉及 `run, test_indexer_rope_weights_match_separate_operations, test_indexer_rope_weight_dispatch_graph_replay`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +69/-6 (75 lines); hunks: -89,6 +89,7; -772,6 +773,16 @@ def _validate_rope(values, positions, cos_sin_cache):; symbols: _validate_rope, _validate_writable_rope, rope_inplace, rope_weights_inplace，涉及 `_validate_rope, _validate_writable_rope, rope_inplace`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +30/-0 (30 lines); hunks: -1684,9 +1684,18 @@ def _rope_inplace_kernel(; -1707,10 +1716,24 @@ def _rope_inplace_kernel(; symbols: _rope_inplace_kernel, rope_inplace, rope_weights_inplace, _launch_rope_inplace，涉及 `_rope_inplace_kernel, rope_inplace, rope_weights_inplace`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -82,6 +82,7; -819,6 +820,11 @@ def forward(; symbols: forward, key
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +86/-0 (86 lines); hunks: -1645,3 +1645,89 @@ def run(outputs):; symbols: run, test_indexer_rope_weights_match_separate_operations, test_indexer_rope_weight_dispatch_graph_replay
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +69/-6 (75 lines); hunks: -89,6 +89,7; -772,6 +773,16 @@ def _validate_rope(values, positions, cos_sin_cache):; symbols: _validate_rope, _validate_writable_rope, rope_inplace, rope_weights_inplace
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +30/-0 (30 lines); hunks: -1684,9 +1684,18 @@ def _rope_inplace_kernel(; -1707,10 +1716,24 @@ def _rope_inplace_kernel(; symbols: _rope_inplace_kernel, rope_inplace, rope_weights_inplace, _launch_rope_inplace
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -82,6 +82,7 @@
+    rope_weights_inplace,
@@ -819,6 +820,11 @@ def forward(
+        if q.is_cuda and current_platform().is_cdna4:
+            rotary._prepare_cache(q.device)
+            return rope_weights_inplace(
+                q, positions, rotary.cos_sin_cache, weights, self.scale, None
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -1645,3 +1645,89 @@ def run(outputs):
+@pytest.mark.parametrize(
+    "heads,rows",
+    [(32, rows) for rows in (0, 6, 12, 24, 48, 96, 128, 129, 192, 257)]
+    + [(heads, 257) for heads in (4, 8, 16)],
+)
+@pytest.mark.parametrize("strided", [False, True])
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py
@@ -89,6 +89,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +69/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +30/-0
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +86/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2680 - test(runtime): trim duplicated and low-value runtime-1gpu tests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2680
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `b9927ec4115c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 41 个文件，+127/-898，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_vision.py` modified +0/-16 (16 lines)；`test/runtime/test_deepseek_v4_config.py` modified +1/-15 (16 lines)；`test/runtime/test_deepseek_v41_model.py` modified +3/-2 (5 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_vision.py` modified +0/-16 (16 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-15 (16 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +3/-2 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_vision.py` modified +0/-16; `test/runtime/test_deepseek_v4_config.py` modified +1/-15; `test/runtime/test_deepseek_v41_model.py` modified +3/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2558 - perf(dsv41): pack index queries directly into scorer layouts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2558
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；关联提交 `8cd86f8b1f89`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+154/-16，可读 patch 227 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +63/-15 (78 lines); hunks: -23,13 +23,14; -45,21 +46,68 @@ def _score_query_tile(queries: int, width: int) -> int:; symbols: _score_query_tile, _pack_index_queries_padded, _pack_index_q, _logical_from_scan，涉及 `_score_query_tile, _pack_index_queries_padded, _pack_index_q`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-0 (65 lines); hunks: -34,10 +34,12; -467,3 +469,66 @@ def check_page_view(; symbols: check_page_view, test_index_query_planes_match_codec_and_padding, test_index_query_planes_large_inner_stride, test_index_query_planes_do_not_specialize_on_rows_or_row_strides，涉及 `check_page_view, test_index_query_planes_match_codec_and_padding, test_index_query_planes_large_inner_stride`；`tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +22/-0 (22 lines); hunks: -646,6 +646,28 @@ def test_index_pack_matches_independent_fp4_oracle(; symbols: test_index_pack_matches_independent_fp4_oracle, test_index_pack_large_inner_stride, test_index_pack_boundaries_and_graph_refresh，涉及 `test_index_pack_matches_independent_fp4_oracle, test_index_pack_large_inner_stride, test_index_pack_boundaries_and_graph_refresh`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-1 (3 lines); hunks: -2417,7 +2417,8 @@ def triton_dsv41_dspark_block(; symbols: triton_dsv41_dspark_block, _pack_index_queries，涉及 `triton_dsv41_dspark_block, _pack_index_queries`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +63/-15 (78 lines); hunks: -23,13 +23,14; -45,21 +46,68 @@ def _score_query_tile(queries: int, width: int) -> int:; symbols: _score_query_tile, _pack_index_queries_padded, _pack_index_q, _logical_from_scan
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-0 (65 lines); hunks: -34,10 +34,12; -467,3 +469,66 @@ def check_page_view(; symbols: check_page_view, test_index_query_planes_match_codec_and_padding, test_index_query_planes_large_inner_stride, test_index_query_planes_do_not_specialize_on_rows_or_row_strides
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +22/-0 (22 lines); hunks: -646,6 +646,28 @@ def test_index_pack_matches_independent_fp4_oracle(; symbols: test_index_pack_matches_independent_fp4_oracle, test_index_pack_large_inner_stride, test_index_pack_boundaries_and_graph_refresh
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-1 (3 lines); hunks: -2417,7 +2417,8 @@ def triton_dsv41_dspark_block(; symbols: triton_dsv41_dspark_block, _pack_index_queries
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -23,13 +23,14 @@
+from tokenspeed_kernel._triton import tl, triton
-    cache_pack,
+    _mxfp4_index_rows,
+    _ue8m0_word,
-_MFMA_HEADS = 32
@@ -45,21 +46,68 @@ def _score_query_tile(queries: int, width: int) -> int:
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -34,10 +34,12 @@
+from tokenspeed_kernel.ops.attention.dsv41 import triton as triton_backend
+from utils import assert_no_triton_compile
@@ -467,3 +469,66 @@ def check_page_view(
+@pytest.mark.parametrize("rows", [0, 6, 12, 24, 48, 96, 192, 257])
+@pytest.mark.parametrize("heads", [1, 4, 32])
+@pytest.mark.parametrize("strided", [False, True])
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py
@@ -646,6 +646,28 @@ def test_index_pack_matches_independent_fp4_oracle(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +63/-15; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-1
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +65/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +22/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2559 - perf(dsv41): bound index lengths inside existing consumers

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2559
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` 等 7 个文件；关联提交 `61858ebe8ec6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+427/-35，可读 patch 730 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: _raw, _fixture, _run, test_gluon_raw_visibility_matches_preclamped_inputs，涉及 `_raw, _fixture, _run`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +86/-20 (106 lines); hunks: -3982,7 +3982,10 @@ def _block_select_keys(row, start, n, latest, BLOCK: tl.c...; -3993,11 +3996,14 @@ def _index_block_select_kernel(; symbols: _block_select_keys, _index_block_select_kernel, _radix_digits, _visible_blocks，涉及 `_block_select_keys, _index_block_select_kernel, _radix_digits`；`tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +31/-0 (31 lines); hunks: -668,6 +668,37 @@ def test_index_pack_large_inner_stride(device, weight_dtype):; symbols: test_index_pack_large_inner_stride, test_block_select_visible_stride_contract, test_index_pack_boundaries_and_graph_refresh，涉及 `test_index_pack_large_inner_stride, test_block_select_visible_stride_contract, test_index_pack_boundaries_and_graph_refresh`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +15/-7 (22 lines); hunks: -250,10 +250,12 @@ def gluon_dsv41_index_topk_gfx950(; -521,10 +523,12 @@ def _select_radix_pass(; symbols: gluon_dsv41_index_topk_gfx950, _select_radix_pass, gluon_dsv41_index_topk_select_gfx950，涉及 `gluon_dsv41_index_topk_gfx950, _select_radix_pass, gluon_dsv41_index_topk_select_gfx950`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` added +262/-0 (262 lines); hunks: -0,0 +1,262; symbols: _raw, _fixture, _run, test_gluon_raw_visibility_matches_preclamped_inputs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +86/-20 (106 lines); hunks: -3982,7 +3982,10 @@ def _block_select_keys(row, start, n, latest, BLOCK: tl.c...; -3993,11 +3996,14 @@ def _index_block_select_kernel(; symbols: _block_select_keys, _index_block_select_kernel, _radix_digits, _visible_blocks
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +31/-0 (31 lines); hunks: -668,6 +668,37 @@ def test_index_pack_large_inner_stride(device, weight_dtype):; symbols: test_index_pack_large_inner_stride, test_block_select_visible_stride_contract, test_index_pack_boundaries_and_graph_refresh
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +15/-7 (22 lines); hunks: -250,10 +250,12 @@ def gluon_dsv41_index_topk_gfx950(; -521,10 +523,12 @@ def _select_radix_pass(; symbols: gluon_dsv41_index_topk_gfx950, _select_radix_pass, gluon_dsv41_index_topk_select_gfx950
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +11/-5 (16 lines); hunks: -110,10 +110,12 @@ def _select_radix_pass(; -124,6 +126,7 @@ def gluon_dsv41_index_topk_select_gfx1250(; symbols: _select_radix_pass, gluon_dsv41_index_topk_select_gfx1250, launch_gluon_dsv41_index_topk_select_gfx1250
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py
@@ -0,0 +1,262 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3982,7 +3982,10 @@ def _block_select_keys(row, start, n, latest, BLOCK: tl.constexpr):
-@triton.jit
+@triton.jit(
+    do_not_specialize=["visible_capacity"],
+    do_not_specialize_on_alignment=["visible_capacity"],
+)
@@ -3993,11 +3996,14 @@ def _index_block_select_kernel(
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py
@@ -668,6 +668,37 @@ def test_index_pack_large_inner_stride(device, weight_dtype):
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` added +262/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +31/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +86/-20; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +15/-7; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +11/-5; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +3/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2688 - refactor(kernel): drop alignment hints already covered by do_not_specialize

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2688
- 状态/时间: merged / 2026-10-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` 等 6 个文件；关联提交 `22e84ed5d070`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 21 个文件，+9/-109，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-49 (51 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +0/-23 (23 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/triton.py` modified +0/-6 (6 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +0/-5 (5 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-49 (51 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +0/-23 (23 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/triton.py` modified +0/-6 (6 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +0/-5 (5 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +2/-49; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +0/-23; `tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/triton.py` modified +0/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +0/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2713 - perf(amd): speed up DeepSeek-V4.1 sparse attention on gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2713
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`；关联提交 `fd52b8771423`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+1025/-370，可读 patch 1812 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +713/-269 (982 lines); hunks: -51,8 +51,8; -63,118 +63,386; symbols: _tile_slots, _load_slots, _stage_slots, _staged_slots，涉及 `_tile_slots, _load_slots, _stage_slots`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +713/-269 (982 lines); hunks: -51,8 +51,8; -63,118 +63,386; symbols: _tile_slots, _load_slots, _stage_slots, _staged_slots
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py
@@ -51,8 +51,8 @@
-# once.
-_TARGET_CTAS = 256
+# at two workgroups each.
+_TARGET_CTAS = 512
@@ -63,118 +63,386 @@
+# Raw-row LDS ring depth; deeper rings measured slower at decode shapes.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +713/-269
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2700 - perf(dsv41): optimize gfx950 gluon DSV4.1 indexer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2700
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` 等 7 个文件；关联提交 `7d2d9bfe4b55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1301/-370，可读 patch 2173 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +1111/-280 (1391 lines); hunks: -42,6 +42,7; -87,107 +88,6 @@ def _csa2_page_rows(; symbols: _csa2_page_rows, _score_csa2_group, _index_launch_metadata, gluon_dsv41_index_topk_gfx950，涉及 `_csa2_page_rows, _score_csa2_group, _index_launch_metadata`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +61/-34 (95 lines); hunks: -55,54 +55,70 @@ def _pack_index_queries_padded(; -169,7 +185,8 @@ def run_dsv41_csa2_index_topk(; symbols: _pack_index_queries_padded, _pack_index_q, run_dsv41_csa2_index_topk，涉及 `_pack_index_queries_padded, _pack_index_q, run_dsv41_csa2_index_topk`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +42/-14 (56 lines); hunks: -214,6 +214,9 @@ def test_indexer_score_chunk_bound(; -255,17 +258,7 @@ def launch(*args, **kwargs):; symbols: test_indexer_score_chunk_bound, launch, test_gfx1250_index_logits_match_reference, _check_index_logits，涉及 `test_indexer_score_chunk_bound, launch, test_gfx1250_index_logits_match_reference`；`tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +18/-12 (30 lines); hunks: -334,7 +334,7; -346,7 +346,8。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +1111/-280 (1391 lines); hunks: -42,6 +42,7; -87,107 +88,6 @@ def _csa2_page_rows(; symbols: _csa2_page_rows, _score_csa2_group, _index_launch_metadata, gluon_dsv41_index_topk_gfx950
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +61/-34 (95 lines); hunks: -55,54 +55,70 @@ def _pack_index_queries_padded(; -169,7 +185,8 @@ def run_dsv41_csa2_index_topk(; symbols: _pack_index_queries_padded, _pack_index_q, run_dsv41_csa2_index_topk
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +42/-14 (56 lines); hunks: -214,6 +214,9 @@ def test_indexer_score_chunk_bound(; -255,17 +258,7 @@ def launch(*args, **kwargs):; symbols: test_indexer_score_chunk_bound, launch, test_gfx1250_index_logits_match_reference, _check_index_logits
  - `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +18/-12 (30 lines); hunks: -334,7 +334,7; -346,7 +346,8
  - `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` modified +8/-1 (9 lines); hunks: -518,7 +518,14 @@ def prepare_dsv41_index_topk(; symbols: prepare_dsv41_index_topk
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py
@@ -42,6 +42,7 @@
+    "launch_gluon_dsv41_index_block_select_gfx950",
@@ -87,107 +88,6 @@ def _csa2_page_rows(
-@gluon.jit
-def _score_csa2_group(
-    query,
-    query_scales,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -55,54 +55,70 @@ def _pack_index_queries_padded(
+    Z,
+    ZERO: tl.constexpr,
+    BLOCK_H: tl.constexpr,
-    head = tl.program_id(1).to(tl.int64)
+    first = tl.program_id(1) * BLOCK_H
+    if ZERO:
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -214,6 +214,9 @@ def test_indexer_score_chunk_bound(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +1111/-280; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +61/-34; `tokenspeed-kernel/benchmarks/amd/gfx950/dsv41_flash/attention.json` modified +18/-12; `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py` modified +8/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +2/-1; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` modified +2/-0
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +42/-14
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2733 - test(dsv41): exit the registration subprocess after its checks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2733
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/test_dsv41_registration.py`；关联提交 `ed04d45e18ee`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+7/-1，可读 patch 22 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/test_dsv41_registration.py` modified +7/-1 (8 lines); hunks: -51,7 +51,8 @@ def log(phase):; -123,6 +124,11 @@ def log(phase):; symbols: log，涉及 `log`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/test_dsv41_registration.py` modified +7/-1 (8 lines); hunks: -51,7 +51,8 @@ def log(phase):; -123,6 +124,11 @@ def log(phase):; symbols: log
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/test_dsv41_registration.py
@@ -51,7 +51,8 @@ def log(phase):
-# Keep the watchdog armed through interpreter shutdown as well as imports.
+# The watchdog covers the import and check phases; a successful child skips
+# interpreter teardown through the os._exit below.
@@ -123,6 +124,11 @@ def log(phase):
+# The registration contract is fully verified above, so skip interpreter
+# teardown: finalizing the imported native stacks has been seen to hang in
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/test_dsv41_registration.py` modified +7/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/test_dsv41_registration.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2608 - fix(pd): honor explicit attention-DP rank pins

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2608
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `9ec8ba73e7ad`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 27 个文件，+378/-207，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +18/-9 (27 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +18/-9 (27 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +18/-9
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2718 - feat(engine): serve every role on SMG's direct lane and remove AsyncLLM

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2718
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`；关联提交 `8912251d1eaa`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 166 个文件，+5675/-17964，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +83/-101 (184 lines)；`test/cli/test_serve_smg_deepseek_v41.py` modified +54/-101 (155 lines)；`test/ci_system/test_deepseek_v41_pd_launcher.py` modified +69/-37 (106 lines)；`test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +10/-4 (14 lines)。
- 代码 diff 细节:
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +83/-101 (184 lines)
  - `test/cli/test_serve_smg_deepseek_v41.py` modified +54/-101 (155 lines)
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +69/-37 (106 lines)
  - `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +10/-4 (14 lines)
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +1/-1 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +83/-101; `test/cli/test_serve_smg_deepseek_v41.py` modified +54/-101; `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +69/-37; `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +10/-4; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +1/-1
  - runtime: `python/tokenspeed/runtime/entrypoints/engine.py` modified +56/-747; `python/tokenspeed/runtime/entrypoints/control_server.py` deleted +0/-574; `python/tokenspeed/runtime/entrypoints/sglang_compat_http.py` deleted +0/-557
- 验证与风险: 选中的变更文件包含测试 `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/cli/test_serve_smg_deepseek_v41.py`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2741 - fix(cache): resolve the PP and QCP KV cache logical-capacity issue

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2741
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`；关联提交 `92bc207202ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+596/-141，可读 patch 963 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -263,11 +263,8 @@ def check_layout(self, layout: CacheLayout) -> None:; symbols: check_layout, num_lcm_blocks, select_num_lcm_blocks, token_capacity，涉及 `check_layout, num_lcm_blocks, select_num_lcm_blocks`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +2/-5 (7 lines); hunks: -263,11 +263,8 @@ def check_layout(self, layout: CacheLayout) -> None:; symbols: check_layout, num_lcm_blocks, select_num_lcm_blocks, token_capacity
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -263,11 +263,8 @@ def check_layout(self, layout: CacheLayout) -> None:
-    def num_lcm_blocks(self, layout: CacheLayout) -> int:
-        budgeted = self._budgeted_parents(
-            self.cache_budget_bytes - self.workspace_bytes(), layout.lcm_block_bytes
-        )
-        return self.parents_needed(layout, self.token_capacity(layout, budgeted))
+    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +2/-5
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2743 - ci(amd): organize architecture tests and scope MI350/MI450 coverage

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2743
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`, `tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py`；关联提交 `6fb2852d08ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 118 个文件，+864/-166，可读 patch 1504 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` renamed +0/-0 (0 lines)；`tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py` renamed +0/-0 (0 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1 (2 lines); hunks: -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerica...。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` renamed +0/-0 (0 lines)
  - `tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py` renamed +0/-0 (0 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1 (2 lines); hunks: -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerica...
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md
@@ -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerical reference:
-  tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_distributed.py
+  tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` renamed +0/-0; `tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py` renamed +0/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`, `tokenspeed-kernel/test/benchmark/test_benchmark_dsv41_generator.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2749 - perf(mhc): stream large gfx950 post calls

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2749
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`；关联提交 `823e147ae30b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+59/-19，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +7/-4 (11 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py` modified +44/-13 (57 lines)；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +8/-2 (10 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +7/-4 (11 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py` modified +44/-13 (57 lines)
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +8/-2 (10 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +7/-4
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/mhc.py` modified +44/-13; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +8/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2785 - deps: update Triton dependency to 3.9.10.post20261028

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2785
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`；关联提交 `fbdce33df2c8`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 12 个文件，+72/-17，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-0 (2 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-0 (2 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2789 - perf(amd): load paged KV through per-page buffer descriptors

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2789
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`；关联提交 `39a7dc8d42a1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+305/-119，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-2 (4 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2719 - perf(amd): port gfx950 optimizations through 2026-10-26 to gfx1250

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2719
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `fb3e2f4a4d11`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 12 个文件，+1292/-148，可读 patch 1924 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -820,7 +820,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -820,7 +820,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -820,7 +820,7 @@ def forward(
-        if q.is_cuda and current_platform().is_cdna4:
+        if q.is_cuda and (current_platform().is_cdna4 or current_platform().is_cdna5):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2832 - feat(runtime): support weight discard with complete live updates

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2832
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `0e27ea6d9b85`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 47 个文件，+2549/-164，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines)；`test/runtime/test_deepseek_v41_model.py` modified +1/-1 (2 lines)；`python/tokenspeed/runtime/models/base/causal_lm.py` modified +133/-17 (150 lines)；`python/tokenspeed/runtime/models/base/weight_update.py` modified +82/-10 (92 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines)
  - `test/runtime/test_deepseek_v41_model.py` modified +1/-1 (2 lines)
  - `python/tokenspeed/runtime/models/base/causal_lm.py` modified +133/-17 (150 lines)
  - `python/tokenspeed/runtime/models/base/weight_update.py` modified +82/-10 (92 lines)
  - `python/tokenspeed/runtime/models/deepseek_v3.py` modified +12/-5 (17 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/models/base/causal_lm.py` modified +133/-17; `python/tokenspeed/runtime/models/base/weight_update.py` modified +82/-10; `python/tokenspeed/runtime/models/deepseek_v3.py` modified +12/-5; `python/tokenspeed/runtime/layers/moe/expert.py` modified +4/-1; `python/tokenspeed/runtime/execution/weight_memory.py` added +266/-0; `python/tokenspeed/runtime/execution/device.py` modified +83/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2817 - perf(dsv41): speed up gfx1250 decode sparse attention and Q/KV projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2817
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`；关联提交 `96c45352b7b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+227/-94，可读 patch 484 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +159/-77 (236 lines); hunks: -533,14 +533,14 @@ def _selected_attention_metadata(grid, kernel, args):; -556,11 +556,11 @@ def _selected_attention_metadata(grid, kernel, args):; symbols: _selected_attention_metadata, _selected_attention_reduce_metadata, gluon_dsv41_selected_attention_gfx1250，涉及 `_selected_attention_metadata, _selected_attention_reduce_metadata, gluon_dsv41_selected_attention_gfx1250`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +10/-5 (15 lines); hunks: -312,11 +312,11 @@ def test_fused_selected_attention_no_recompile_across_rows...; -345,7 +345,12 @@ def run(tokens):; symbols: test_fused_selected_attention_no_recompile_across_rows, run，涉及 `test_fused_selected_attention_no_recompile_across_rows, run`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +159/-77 (236 lines); hunks: -533,14 +533,14 @@ def _selected_attention_metadata(grid, kernel, args):; -556,11 +556,11 @@ def _selected_attention_metadata(grid, kernel, args):; symbols: _selected_attention_metadata, _selected_attention_reduce_metadata, gluon_dsv41_selected_attention_gfx1250
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +10/-5 (15 lines); hunks: -312,11 +312,11 @@ def test_fused_selected_attention_no_recompile_across_rows...; -345,7 +345,12 @@ def run(tokens):; symbols: test_fused_selected_attention_no_recompile_across_rows, run
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py
@@ -533,14 +533,14 @@ def _selected_attention_metadata(grid, kernel, args):
-    FP32 ``[heads, 512]`` partials instead of the BF16 output.
+    one FP16 ``[heads, 512]`` partial per split instead of the output.
-    output_bytes = heads * _HEAD_DIM * (2 if splits == 1 else 4 * splits)
+    output_bytes = heads * _HEAD_DIM * 2 * splits
@@ -556,11 +556,11 @@ def _selected_attention_metadata(grid, kernel, args):
-    ``num_splits`` FP32 partial rows and writes one BF16 output row."""
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py
@@ -312,11 +312,11 @@ def test_fused_selected_attention_no_recompile_across_rows(with_rope):
-    segments = _decode_inputs(192, device, 3)
+    segments = _decode_inputs(320, device, 3)
-    q, sink = _padded_query(192, 16, 64, device, 5)
-    positions = torch.arange(192, dtype=torch.int64, device=device)
-    angles = torch.randn((192, 32), dtype=torch.float32, device=device)
+    q, sink = _padded_query(320, 16, 64, device, 5)
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py` modified +159/-77
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +10/-5
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2830 - refactor(cache): let each cache recipe declare its prefix granularity

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2830
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py` 等 6 个文件；关联提交 `73ab3056b98c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 81 个文件，+349/-369，可读 patch 2044 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -60,6 +60,10; -77,6 +81,11 @@ def _row_layout(self):; symbols: DeepseekV41Recipe, _row_layout, prefix_granularity, layer_types，涉及 `DeepseekV41Recipe, _row_layout, prefix_granularity`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-4 (4 lines); hunks: -268,10 +268,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; symbols: __init__，涉及 `__init__`；`test/runtime/test_deepseek_v4_config.py` modified +0/-57 (57 lines); hunks: -1221,62 +1221,6 @@ def test_model_config_maps_deepseek_v4_to_standard_fp8(se...; -1300,7 +1244,6 @@ def test_model_config_advertises_v4_dspark_prefix_replay_r...; symbols: test_model_config_maps_deepseek_v4_to_standard_fp8, test_model_config_overrides_default_block_size_for_deepseek_v4, make_hf_config, build，涉及 `test_model_config_maps_deepseek_v4_to_standard_fp8, test_model_config_overrides_default_block_size_for_deepseek_v4, make_hf_config`；`test/runtime/test_deepseek_v41_cache.py` modified +0/-6 (6 lines); hunks: -119,7 +119,6 @@ def _config(device):; -986,7 +985,6 @@ def test_packed_config_and_recipe_capacity(verify_width, ove...; symbols: _config, test_packed_config_and_recipe_capacity, test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields，涉及 `_config, test_packed_config_and_recipe_capacity, test_owner_topology_and_reject_invalid_recipes`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -60,6 +60,10; -77,6 +81,11 @@ def _row_layout(self):; symbols: DeepseekV41Recipe, _row_layout, prefix_granularity, layer_types
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-4 (4 lines); hunks: -268,10 +268,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; symbols: __init__
  - `test/runtime/test_deepseek_v4_config.py` modified +0/-57 (57 lines); hunks: -1221,62 +1221,6 @@ def test_model_config_maps_deepseek_v4_to_standard_fp8(se...; -1300,7 +1244,6 @@ def test_model_config_advertises_v4_dspark_prefix_replay_r...; symbols: test_model_config_maps_deepseek_v4_to_standard_fp8, test_model_config_overrides_default_block_size_for_deepseek_v4, make_hf_config, build
  - `test/runtime/test_deepseek_v41_cache.py` modified +0/-6 (6 lines); hunks: -119,7 +119,6 @@ def _config(device):; -986,7 +985,6 @@ def test_packed_config_and_recipe_capacity(verify_width, ove...; symbols: _config, test_packed_config_and_recipe_capacity, test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields
  - `test/runtime/test_deepseek_v41_config.py` modified +1/-2 (3 lines); hunks: -181,7 +181,6 @@ def runtime_config(config_dir):; -363,7 +362,6 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scal...; symbols: runtime_config, test_model_config_uses_nested_mla_dims_without_yarn_scale, test_config_selects_flash_recipe_and_checks_geometry
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -60,6 +60,10 @@
+# A multiple of every FlatKV group's span (128 and 64 tokens): one prefix page
+# holds whole pages of all four groups.
+_V41_PREFIX_GRANULARITY = 256
@@ -77,6 +81,11 @@ def _row_layout(self):
+    @property
+    @override
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -268,10 +268,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
-        if config.prefix_granularity <= 0 or config.prefix_granularity % 128:
-            raise ValueError(
-                "V4.1 prefix granularity must be a positive multiple of 128"
-            )
diff -- test/runtime/test_deepseek_v4_config.py
@@ -1221,62 +1221,6 @@ def test_model_config_maps_deepseek_v4_to_standard_fp8(self):
-    def test_model_config_overrides_default_block_size_for_deepseek_v4(self):
-        def make_hf_config():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-4
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +0/-57; `test/runtime/test_deepseek_v41_cache.py` modified +0/-6; `test/runtime/test_deepseek_v41_config.py` modified +1/-2; `test/runtime/test_deepseek_v41_dspark.py` modified +0/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2835 - refactor: remove DeepSeek V4 support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2835
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`；关联提交 `1addfa453060`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+392/-12454，可读 patch 14146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10 (13 lines); hunks: -68,7 +68,7 @@ def base_tokenizer():; -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding，涉及 `base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py` removed +0/-1130 (1130 lines); hunks: -1,1130 +0,0; symbols: _logits_launch_metadata, _indexer_wmma_layouts, _load_query_group, _candidate_page_rows，涉及 `_logits_launch_metadata, _indexer_wmma_layouts, _load_query_group`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` removed +0/-842 (842 lines); hunks: -1,842 +0,0; symbols: _indexer_mfma_layouts, _load_query_group, _candidate_page_rows, _score_query_group，涉及 `_indexer_mfma_layouts, _load_query_group, _candidate_page_rows`；`test/runtime/test_deepseek_v4_config.py` modified +4/-335 (339 lines); hunks: -23,29 +23,14; -55,9 +40,6; symbols: TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, refresh_decode_metadata，涉及 `TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10 (13 lines); hunks: -68,7 +68,7 @@ def base_tokenizer():; -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py` removed +0/-1130 (1130 lines); hunks: -1,1130 +0,0; symbols: _logits_launch_metadata, _indexer_wmma_layouts, _load_query_group, _candidate_page_rows
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` removed +0/-842 (842 lines); hunks: -1,842 +0,0; symbols: _indexer_mfma_layouts, _load_query_group, _candidate_page_rows, _score_query_group
  - `test/runtime/test_deepseek_v4_config.py` modified +4/-335 (339 lines); hunks: -23,29 +23,14; -55,9 +40,6; symbols: TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, refresh_decode_metadata
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +119/-11 (130 lines); hunks: -20,27 +20,135; symbols: _indexer_wmma_layouts, _load_query_group, _score_query_group
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_tokenizer.py
@@ -68,7 +68,7 @@ def base_tokenizer():
-    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder, is_v41=True)
+    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder)
@@ -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(
-    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder, is_v41=True)
+    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder)
@@ -140,7 +140,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py
@@ -1,1130 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
-# of this software and associated documentation files (the "Software"), to deal
-# in the Software without restriction, including without limitation the rights
-# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py
@@ -1,842 +0,0 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10; `test/runtime/test_deepseek_v4_config.py` modified +4/-335; `test/cli/test_serve_smg_deepseek_v41.py` modified +1/-4
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv4/indexer.py` removed +0/-1130; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv4/indexer.py` removed +0/-842; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +119/-11; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +82/-11
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v4_config.py`, `test/cli/test_serve_smg_deepseek_v41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2846 - perf(amd): loop the DSv4.1 top-k select rank sort at runtime

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2846
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py`；关联提交 `76650b9f277f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+13/-4，可读 patch 45 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +5/-2 (7 lines); hunks: -273,8 +273,11 @@ def gluon_dsv41_index_topk_select_gfx1250(; symbols: gluon_dsv41_index_topk_select_gfx1250，涉及 `gluon_dsv41_index_topk_select_gfx1250`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +5/-2 (7 lines); hunks: -1421,8 +1421,11 @@ def gluon_dsv41_index_topk_select_gfx950(; symbols: gluon_dsv41_index_topk_select_gfx950，涉及 `gluon_dsv41_index_topk_select_gfx950`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py` modified +3/-0 (3 lines); hunks: -47,6 +47,8; -88,6 +90,7 @@ def _select(fn, logits, candidates, topk, live_widths=None):; symbols: _logits, _select，涉及 `_logits, _select`。
- 代码 diff 细节:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +5/-2 (7 lines); hunks: -273,8 +273,11 @@ def gluon_dsv41_index_topk_select_gfx1250(; symbols: gluon_dsv41_index_topk_select_gfx1250
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +5/-2 (7 lines); hunks: -1421,8 +1421,11 @@ def gluon_dsv41_index_topk_select_gfx950(; symbols: gluon_dsv41_index_topk_select_gfx950
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py` modified +3/-0 (3 lines); hunks: -47,6 +47,8; -88,6 +90,7 @@ def _select(fn, logits, candidates, topk, live_widths=None):; symbols: _logits, _select
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py
@@ -273,8 +273,11 @@ def gluon_dsv41_index_topk_select_gfx1250(
-        for j0 in gl.static_range(0, TOPK, 64):
-            other = picked_smem.slice(j0, 64).load(LC)
+        # Slots past ``count`` hold the int64 max and rank no picked id, so
+        # skip them.
+        chunks = picked_smem.reinterpret(shape=[2 * TOPK // 64, 64], layout=SL)
+        for j in range(0, gl.cdiv(count, 64)):
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py
@@ -1421,8 +1421,11 @@ def gluon_dsv41_index_topk_select_gfx950(
-            for j0 in gl.static_range(0, TOPK, 64):
-                other = picked_smem.slice(j0, 64).load(LC)
+            # Slots past ``count`` hold EMPTY_ID and rank no picked id, so skip
+            # them.
+            chunks = picked_smem.reinterpret(shape=[2 * TOPK // 64, 64], layout=SL)
+            for j in range(0, gl.cdiv(count, 64)):
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py
@@ -47,6 +47,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/topk.py` modified +5/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/indexer.py` modified +5/-2
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_select.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2843 - cleanup(models): remove dead code from the model definitions

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2843
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`；关联提交 `ca8c78cf6bad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+10/-567，可读 patch 1218 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-9 (9 lines); hunks: -169,12 +169,10; -1866,8 +1864,6 @@ def land_into(self, dst: V41RowState) -> None:; symbols: land_into, DeepseekV41Model, __init__, get_multimodal_encoder_specs，涉及 `land_into, DeepseekV41Model, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +0/-1 (1 lines); hunks: -286,7 +286,6 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-9 (9 lines); hunks: -169,12 +169,10; -1866,8 +1864,6 @@ def land_into(self, dst: V41RowState) -> None:; symbols: land_into, DeepseekV41Model, __init__, get_multimodal_encoder_specs
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +0/-1 (1 lines); hunks: -286,7 +286,6 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -169,12 +169,10 @@
-    pad_input_tokens,
-    MultimodalInputs,
@@ -1866,8 +1864,6 @@ def land_into(self, dst: V41RowState) -> None:
-    fall_back_to_pt_during_load = False
@@ -2917,11 +2913,6 @@ def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
-    def pad_input_ids(
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -286,7 +286,6 @@ def __init__(self, config, mapping, quant_config, prefix):
-        self.window_size = config.sliding_window
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-9; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2867 - refactor(runtime): declare state instead of probing it with getattr

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2867
- 状态/时间: merged / 2026-10-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `05fd43f2921e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+41/-17，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-1 (3 lines)；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-1 (2 lines)；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +5/-1 (6 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-1 (3 lines)
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-1 (2 lines)
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +5/-1 (6 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-0 (1 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-1; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +1/-1; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2852 - perf(dsv41): reduce Triton specialization and warmup gaps

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2852
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `f707df4c8d63`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+173/-73，可读 patch 600 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +66/-26 (92 lines); hunks: -27,6 +27,7; -1324,7 +1325,7 @@ def index_topk(; symbols: index_topk, _compressor_pool, _rotate_interleaved, _swa_rope_insert，涉及 `index_topk, _compressor_pool, _rotate_interleaved`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +22/-14 (36 lines); hunks: -993,38 +993,46 @@ def test_compressor_fused_norm_preserves_pooled_bf16_bound...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, test_compressor_pool_token_count_and_capacity_do_not_recompile, run，涉及 `test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, test_compressor_pool_token_count_and_capacity_do_not_recompile`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +11/-4 (15 lines); hunks: -39,6 +39,7; -1360,7 +1361,9 @@ def mhc_prefill_project_hc4(; symbols: mhc_prefill_project_hc4, _mhc_pre_mix_hc4_kernel, mhc_pre_mix_hc4, normalized_dot_gate，涉及 `mhc_prefill_project_hc4, _mhc_pre_mix_hc4_kernel, mhc_pre_mix_hc4`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/triton.py` modified +8/-1 (9 lines); hunks: -28,6 +28,7; -1853,7 +1854,7 @@ def _quantize_fp8_group32_swizzled(; symbols: _quantize_fp8_group32_swizzled，涉及 `_quantize_fp8_group32_swizzled`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +66/-26 (92 lines); hunks: -27,6 +27,7; -1324,7 +1325,7 @@ def index_topk(; symbols: index_topk, _compressor_pool, _rotate_interleaved, _swa_rope_insert
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +22/-14 (36 lines); hunks: -993,38 +993,46 @@ def test_compressor_fused_norm_preserves_pooled_bf16_bound...; symbols: test_compressor_fused_norm_preserves_pooled_bf16_boundary, test_compressor_pool_token_count_does_not_recompile, test_compressor_pool_token_count_and_capacity_do_not_recompile, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +11/-4 (15 lines); hunks: -39,6 +39,7; -1360,7 +1361,9 @@ def mhc_prefill_project_hc4(; symbols: mhc_prefill_project_hc4, _mhc_pre_mix_hc4_kernel, mhc_pre_mix_hc4, normalized_dot_gate
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/triton.py` modified +8/-1 (9 lines); hunks: -28,6 +28,7; -1853,7 +1854,7 @@ def _quantize_fp8_group32_swizzled(; symbols: _quantize_fp8_group32_swizzled
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +1/-1 (2 lines); hunks: -423,7 +423,7 @@ def triton_dsv41_index_key_norm_rope_scatter(; symbols: triton_dsv41_index_key_norm_rope_scatter, _index_query_rope_quant
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -27,6 +27,7 @@
+from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup
@@ -1324,7 +1325,7 @@ def index_topk(
-@triton.jit
+@triton.jit(do_not_specialize=["N", "PAGES"])
@@ -1352,15 +1353,17 @@ def _compressor_pool(
-    PAGES: tl.constexpr,
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -993,38 +993,46 @@ def test_compressor_fused_norm_preserves_pooled_bf16_boundary(device):
-def test_compressor_pool_token_count_does_not_recompile(device):
-    """Every prefill brings a new token count; the kernel must not key its
-    compile cache on the row count."""
-    tail = torch.randn(5, 2, 2, 512, device=device)
+def test_compressor_pool_token_count_and_capacity_do_not_recompile(device):
+    """Token counts and tail capacities must not key the compile cache."""
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py
@@ -39,6 +39,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +66/-26; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/triton.py` modified +11/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/triton.py` modified +8/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +1/-1
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +22/-14
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2918 - perf(dsv41): rotate the decode query tail in place, 8 heads per program

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2918
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`；关联提交 `6f1e875af081`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+81/-17，可读 patch 179 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4 (16 lines); hunks: -887,6 +887,8 @@ def __init__(; -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: to...; symbols: __init__, load_sink, _kernel_attn_sink, forward，涉及 `__init__, load_sink, _kernel_attn_sink`；`tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +48/-0 (48 lines); hunks: -501,3 +501,51 @@ def global_keys(tokens):; symbols: global_keys, _rope_reference, test_rope_inplace_rotates_every_head_tail_exactly，涉及 `global_keys, _rope_reference, test_rope_inplace_rotates_every_head_tail_exactly`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-12 (32 lines); hunks: -1686,37 +1686,41 @@ def _rope_inplace_kernel(; -1739,17 +1743,21 @@ def _launch_rope_inplace(values, positions, cache, weigh...; symbols: _rope_inplace_kernel, _launch_rope_inplace，涉及 `_rope_inplace_kernel, _launch_rope_inplace`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +1/-1 (2 lines); hunks: -1658,7 +1658,7 @@ def run(outputs):; symbols: run，涉及 `run`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4 (16 lines); hunks: -887,6 +887,8 @@ def __init__(; -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: to...; symbols: __init__, load_sink, _kernel_attn_sink, forward
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +48/-0 (48 lines); hunks: -501,3 +501,51 @@ def global_keys(tokens):; symbols: global_keys, _rope_reference, test_rope_inplace_rotates_every_head_tail_exactly
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-12 (32 lines); hunks: -1686,37 +1686,41 @@ def _rope_inplace_kernel(; -1739,17 +1743,21 @@ def _launch_rope_inplace(values, positions, cache, weigh...; symbols: _rope_inplace_kernel, _launch_rope_inplace
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +1/-1 (2 lines); hunks: -1658,7 +1658,7 @@ def run(outputs):; symbols: run
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -887,6 +887,8 @@ def __init__(
+        # FlashMLA decode takes 64 or 128 query heads.
+        self.n_kernel_heads = 64 if self.n_local_heads <= 64 else 128
@@ -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
-        padded = 64 if self.n_local_heads <= 64 else 128
-        if not self.attn_sink.is_cuda or padded == self.n_local_heads:
+        if not self.attn_sink.is_cuda or self.n_kernel_heads == self.n_local_heads:
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py
@@ -501,3 +501,51 @@ def global_keys(tokens):
+def _rope_reference(values, positions, cache):
+    rotary_dim = cache.shape[1]
+    x = values.float()
+    pairs = x[..., -rotary_dim:].unflatten(-1, (-1, 2))
+    cosine, sine = cache[positions.clamp_min(0)].chunk(2, dim=-1)
+    if values.ndim == 3:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -1686,37 +1686,41 @@ def _rope_inplace_kernel(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-12
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +48/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2686 - feat(dsv41): support model-wide QCP and KVP/DCP for PD serving

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2686
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` 等 17 个文件；关联提交 `2e06c60947ba`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+2735/-186，可读 patch 4240 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79 (394 lines); hunks: -71,7 +71,7; -108,13 +108,14; symbols: _column, __init__, forward，涉及 `_column, __init__, forward`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19 (272 lines); hunks: -44,20 +44,17; -92,6 +89,7; symbols: V41RowPlan, V41DecoderView, V41PrefillQueryShard, V41PrefillRequestPlan，涉及 `V41RowPlan, V41DecoderView, V41PrefillQueryShard`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8 (47 lines); hunks: -29,7 +29,9; -71,7 +73,13; symbols: load_sharded, forward，涉及 `load_sharded, forward`；`python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -69,8 +69,8 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; -119,6 +119,34 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: generate，涉及 `generate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79 (394 lines); hunks: -71,7 +71,7; -108,13 +108,14; symbols: _column, __init__, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19 (272 lines); hunks: -44,20 +44,17; -92,6 +89,7; symbols: V41RowPlan, V41DecoderView, V41PrefillQueryShard, V41PrefillRequestPlan
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8 (47 lines); hunks: -29,7 +29,9; -71,7 +73,13; symbols: load_sharded, forward
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -69,8 +69,8 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; -119,6 +119,34 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: generate
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +13/-0 (13 lines); hunks: -102,6 +102,19 @@ def gather_decode_history(; symbols: gather_decode_history
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -71,7 +71,7 @@
-from dataclasses import dataclass
+from dataclasses import dataclass, replace
@@ -108,13 +108,14 @@
-from tokenspeed.runtime.distributed.comm_manager import CommManager
+from tokenspeed.runtime.distributed.comm_manager import CommManager, gather_sampled_rows
+    token_all_gather_rows,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -44,20 +44,17 @@
-from dataclasses import dataclass
+from dataclasses import dataclass, replace
-from tokenspeed.runtime.distributed.comm_ops import all_gather
+from tokenspeed.runtime.distributed.comm_ops import all_gather, token_all_gather
-from tokenspeed.runtime.layers.attention.backends.base import (
-    AttentionBackend,
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -29,7 +29,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +13/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +775/-14; `test/runtime/test_deepseek_v41_model.py` modified +324/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2986
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `17f57c78a666`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+197/-270，可读 patch 828 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73 (96 lines); hunks: -34,11 +34,7; -71,62 +67,6 @@ def _deepseek_v4_mega_moe_max_num_tokens() -> int:; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward，涉及 `_deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10 (23 lines); hunks: -143,6 +143,7; -165,7 +166,7; symbols: __init__, _renormalize_routing_weights，涉及 `__init__, _renormalize_routing_weights`；`test/runtime/test_deepseek_v4_config.py` modified +35/-13 (48 lines); hunks: -56,7 +56,6; -583,7 +582,8 @@ def test_deepseek_v4_moe_keeps_finalize_for_unsupported_cons...; symbols: test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group, _make_fake_mega_deepseek_v4_moe，涉及 `test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group`；`test/runtime/test_deepseek_v41_model.py` modified +12/-10 (22 lines); hunks: -70,6 +70,7; -722,17 +723,18 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding，涉及 `test_scale_expansion_then_tp_and_merged_sharding`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73 (96 lines); hunks: -34,11 +34,7; -71,62 +67,6 @@ def _deepseek_v4_mega_moe_max_num_tokens() -> int:; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10 (23 lines); hunks: -143,6 +143,7; -165,7 +166,7; symbols: __init__, _renormalize_routing_weights
  - `test/runtime/test_deepseek_v4_config.py` modified +35/-13 (48 lines); hunks: -56,7 +56,6; -583,7 +582,8 @@ def test_deepseek_v4_moe_keeps_finalize_for_unsupported_cons...; symbols: test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group, _make_fake_mega_deepseek_v4_moe
  - `test/runtime/test_deepseek_v41_model.py` modified +12/-10 (22 lines); hunks: -70,6 +70,7; -722,17 +723,18 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -34,11 +34,7 @@
-from tokenspeed.runtime.layers.activation import SiluAndMul
-from tokenspeed.runtime.layers.linear import (
-    MergedColumnParallelLinear,
-    RowParallelLinear,
-)
+from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -143,6 +143,7 @@
+from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
@@ -165,7 +166,7 @@
-from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MLP, DeepseekV4MoE
+from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
@@ -1471,16 +1472,18 @@ def __init__(self, config, mapping, quant_config, layer_index, prefix, aux_strea
-                self.shared_experts = DeepseekV4MLP(
diff -- test/runtime/test_deepseek_v4_config.py
@@ -56,7 +56,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +35/-13; `test/runtime/test_deepseek_v41_model.py` modified +12/-10
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2984 - perf(fp8): extend MXFP8 weight scales to Fp8LinearMethod

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2984
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `7f7f4c588f1b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+174/-33，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-23 (23 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-23 (23 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-23
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2813 - fix(kernel): defer missing CUDA package errors until use

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2813
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py`；关联提交 `f2cae3629625`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 23 个文件，+281/-62，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +14/-12 (26 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +6/-10 (16 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +8/-4 (12 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +5/-1 (6 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +14/-12 (26 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +6/-10 (16 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +8/-4 (12 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +5/-1 (6 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/deep_gemm.py` modified +3/-2 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +14/-12; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +6/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +8/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +5/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/deep_gemm.py` modified +3/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #2964 - perf(dsv41): batch native BF16 indexer scoring

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2964
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` 等 9 个文件；关联提交 `81aeea0f43df`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+456/-56，可读 patch 843 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3 (10 lines); hunks: -1398,9 +1398,11 @@ def select_global(; -1585,6 +1587,8 @@ def select_global(; symbols: select_global，涉及 `select_global`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +287/-6 (293 lines); hunks: -33,6 +33,7; -44,6 +45,7; symbols: _check_selection, test_full_score_bf16_producer_masking_and_selection, test_full_paged_query_tiles_match_with_large_capacity_in_graph, run，涉及 `_check_selection, test_full_score_bf16_producer_masking_and_selection, test_full_paged_query_tiles_match_with_large_capacity_in_graph`；`tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +85/-8 (93 lines); hunks: -27,6 +27,8; -45,9 +47,10; symbols: test_block_maxima, test_bounded_selection_graph_refresh, assert_cleaned_prefixes，涉及 `test_block_maxima, test_bounded_selection_graph_refresh, assert_cleaned_prefixes`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_select.py` modified +17/-7 (24 lines); hunks: -18,7 +18,7; -43,7 +43,7 @@ def eligible(logits, topk, block_size, candidates):; symbols: eligible, _validate, _select_topk_prepared, select_candidates，涉及 `eligible, _validate, _select_topk_prepared`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3 (10 lines); hunks: -1398,9 +1398,11 @@ def select_global(; -1585,6 +1587,8 @@ def select_global(; symbols: select_global
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +287/-6 (293 lines); hunks: -33,6 +33,7; -44,6 +45,7; symbols: _check_selection, test_full_score_bf16_producer_masking_and_selection, test_full_paged_query_tiles_match_with_large_capacity_in_graph, run
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +85/-8 (93 lines); hunks: -27,6 +27,8; -45,9 +47,10; symbols: test_block_maxima, test_bounded_selection_graph_refresh, assert_cleaned_prefixes
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_select.py` modified +17/-7 (24 lines); hunks: -18,7 +18,7; -43,7 +43,7 @@ def eligible(logits, topk, block_size, candidates):; symbols: eligible, _validate, _select_topk_prepared, select_candidates
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +11/-12 (23 lines); hunks: -2892,9 +2892,8 @@ def prepare_scores(logits, lengths, block_size, alignment,...; -2939,7 +2938,7 @@ def prepare_candidate_scores(logits, lengths, candidates,...; symbols: prepare_scores, prepare_candidate_scores, _block_maxima_kernel, _clean_block_maxima_kernel
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1398,9 +1398,11 @@ def select_global(
-        Full scans device-visible history in fixed partitions; Reindex scans
-        shape-bounded candidates. TP gathers small Q/weight tiles once, not
-        scores per history tile. No full-history query/score matrix is materialized.
+        Full scans device-visible history; Reindex scans shape-bounded candidates.
+        Replicated-cache decode scores the caller's complete query batch;
+        owner-local history retains per-request windows. Prefill bounds query
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -33,6 +33,7 @@
+    gather_index_pages,
@@ -44,6 +45,7 @@
+    pack_index_inputs,
@@ -411,16 +413,290 @@ def _check_selection(scores, ends, selected):
+@pytest.mark.parametrize("paged", [False, True])
+@pytest.mark.parametrize("prepare_blocks", [False, True])
diff -- tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py
@@ -27,6 +27,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_select.py` modified +17/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +11/-12; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` added +22/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +9/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +7/-5
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +287/-6; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +85/-8
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2858 - perf(dsv41): retile gfx1250 indexer scoring and mHC projection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2858
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；关联提交 `e7e9a2d767cd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+1368/-326，可读 patch 2352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -39,6 +39,8; -247,7 +249,11 @@ def local_base_logits(; symbols: local_base_logits，涉及 `local_base_logits`；`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +323/-74 (397 lines); hunks: -20,9 +20,10; -42,30 +43,6; symbols: _indexer_wmma_layouts, _load_query_group, _score_query_group, _load_csa2_key_tile，涉及 `_indexer_wmma_layouts, _load_query_group, _score_query_group`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-5 (116 lines); hunks: -194,6 +194,21 @@ def test_indexer_launch_metadata(arch, dtype, width, metric...; -224,13 +239,21 @@ def test_indexer_score_chunk_bound(; symbols: test_indexer_launch_metadata, test_gfx1250_page_scorer_launch_metadata, test_indexer_score_chunk_bound, FakeKernel，涉及 `test_indexer_launch_metadata, test_gfx1250_page_scorer_launch_metadata, test_indexer_score_chunk_bound`；`test/runtime/test_deepseek_v41_dspark.py` modified +39/-0 (39 lines); hunks: -1084,6 +1084,45 @@ def test_dspark_base_logits_read_the_shared_head_in_place...; symbols: test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden, assert_fp32_head_math，涉及 `test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -39,6 +39,8; -247,7 +249,11 @@ def local_base_logits(; symbols: local_base_logits
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +323/-74 (397 lines); hunks: -20,9 +20,10; -42,30 +43,6; symbols: _indexer_wmma_layouts, _load_query_group, _score_query_group, _load_csa2_key_tile
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-5 (116 lines); hunks: -194,6 +194,21 @@ def test_indexer_launch_metadata(arch, dtype, width, metric...; -224,13 +239,21 @@ def test_indexer_score_chunk_bound(; symbols: test_indexer_launch_metadata, test_gfx1250_page_scorer_launch_metadata, test_indexer_score_chunk_bound, FakeKernel
  - `test/runtime/test_deepseek_v41_dspark.py` modified +39/-0 (39 lines); hunks: -1084,6 +1084,45 @@ def test_dspark_base_logits_read_the_shared_head_in_place...; symbols: test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden, assert_fp32_head_math
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +5/-5 (10 lines); hunks: -139,8 +139,9 @@ def select_rows_torch(logits, candidates, live_widths, topk,...; -284,7 +285,8 @@ def run_dsv41_csa2_index_topk(; symbols: select_rows_torch, run_dsv41_csa2_index_topk, launch_gfx1250_logits
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -39,6 +39,8 @@
+from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
+from tokenspeed_kernel.platform import current_platform
@@ -247,7 +249,11 @@ def local_base_logits(
-        if flat.is_cuda:
+        if flat.is_cuda and current_platform().is_cdna5:
+            logits = dsv4_linear_fp32(flat, head, override=None, solution=None)
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py
@@ -20,9 +20,10 @@
-Scores page-planar MXFP4 index-K with a ``wmma_scaled`` e2m1 tile.
-The tokenspeed-kernel adapter owns query packing, bounded query tiling, and
-selection.
+Scores page-planar MXFP4 index-K with ``wmma_scaled`` e2m1 tiles. Full
+scoring reads whole pages per tile; a broadcast page table row lets several
+queries share each key tile. The tokenspeed-kernel adapter owns query
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -194,6 +194,21 @@ def test_indexer_launch_metadata(arch, dtype, width, metric, kernel_name):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/indexer.py` modified +323/-74; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +5/-5
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-5; `test/runtime/test_deepseek_v41_dspark.py` modified +39/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3005 - feat(kda): add cuDNN prefill and CUDA graph support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3005
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`；关联提交 `42d5f8f5e513`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+531/-98，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +10/-5 (15 lines)；`test/runtime/test_deepseek_v41_engram.py` modified +8/-0 (8 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +10/-5 (15 lines)
  - `test/runtime/test_deepseek_v41_engram.py` modified +8/-0 (8 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +10/-5
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3026 - perf(execution): hoist input-fill list casts and cache sampling route

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3026
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `d9f6552b5bed`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+516/-47，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +7/-2 (9 lines)；`python/tokenspeed/runtime/execution/input_buffer.py` modified +24/-25 (49 lines)；`tokenspeed-scheduler/bindings/python_module.cpp` modified +24/-2 (26 lines)；`python/tokenspeed/runtime/sampling/backends/triton.py` modified +14/-2 (16 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +7/-2 (9 lines)
  - `python/tokenspeed/runtime/execution/input_buffer.py` modified +24/-25 (49 lines)
  - `tokenspeed-scheduler/bindings/python_module.cpp` modified +24/-2 (26 lines)
  - `python/tokenspeed/runtime/sampling/backends/triton.py` modified +14/-2 (16 lines)
  - `python/tokenspeed/runtime/sampling/backends/base.py` modified +14/-1 (15 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +7/-2
  - runtime: `python/tokenspeed/runtime/execution/input_buffer.py` modified +24/-25; `tokenspeed-scheduler/bindings/python_module.cpp` modified +24/-2; `python/tokenspeed/runtime/sampling/backends/triton.py` modified +14/-2; `python/tokenspeed/runtime/sampling/backends/base.py` modified +14/-1; `tokenspeed-scheduler/python/tokenspeed_scheduler/__init__.py` modified +12/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2996 - perf(dsv41): group paged queries and prepare native scores once

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2996
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 11 个文件；关联提交 `65a0c7f292ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+782/-77，可读 patch 1159 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2 (28 lines); hunks: -1687,7 +1687,11 @@ def select_global(; -2563,13 +2567,33 @@ def _selection_geometry(; symbols: select_global, _selection_geometry，涉及 `select_global, _selection_geometry`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4 (24 lines); hunks: -331,12 +331,28 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes，涉及 `workspace_bytes`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +232/-3 (235 lines); hunks: -44,6 +44,7; -830,6 +831,7 @@ def run():; symbols: run, test_aligned_clean_logits_for_selection_graph_replay, test_sparse_metadata_reuses_only_matching_input_geometry，涉及 `run, test_aligned_clean_logits_for_selection_graph_replay, test_sparse_metadata_reuses_only_matching_input_geometry`；`tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +193/-1 (194 lines); hunks: -29,6 +29,8; -236,8 +238,18 @@ def test_clean_logits_bf16_prefixes(cleaner):; symbols: test_clean_logits_bf16_prefixes, test_clean_block_bf16_tied_maxima, run, test_native_block_scores_are_aligned_and_pin_newest，涉及 `test_clean_logits_bf16_prefixes, test_clean_block_bf16_tied_maxima, run`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2 (28 lines); hunks: -1687,7 +1687,11 @@ def select_global(; -2563,13 +2567,33 @@ def _selection_geometry(; symbols: select_global, _selection_geometry
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4 (24 lines); hunks: -331,12 +331,28 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +232/-3 (235 lines); hunks: -44,6 +44,7; -830,6 +831,7 @@ def run():; symbols: run, test_aligned_clean_logits_for_selection_graph_replay, test_sparse_metadata_reuses_only_matching_input_geometry
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +193/-1 (194 lines); hunks: -29,6 +29,8; -236,8 +238,18 @@ def test_clean_logits_bf16_prefixes(cleaner):; symbols: test_clean_logits_bf16_prefixes, test_clean_block_bf16_tied_maxima, run, test_native_block_scores_are_aligned_and_pin_newest
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +82/-27 (109 lines); hunks: -2548,7 +2548,7 @@ def safe_metadata(table, lengths, pages, capacity, page_si...; -2562,13 +2562,14 @@ def _clean_logits(; symbols: safe_metadata, _clean_logits, clean_logits
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1687,7 +1687,11 @@ def select_global(
-                    dsv41.new_index_metadata(tile_table, visible),
+                    dsv41.new_index_metadata(
+                        tile_table,
+                        visible,
+                        scoring_requests[start:stop].to(torch.int32).contiguous(),
+                    ),
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -331,12 +331,28 @@ def workspace_bytes(self) -> int:
-        # Packed index Q (32 global heads, one packed row each) and a 32-MiB
-        # logits tile plus selection copies; score/selection is bounded
-        # independently of the complete context or the prefill query count.
+        # Prefill bounds its logits tile; paged decode scores the whole batch.
+        # Reserve native BF16 logits plus cleaning and selection copies.
-        score_scratch = min(128 << 20, min(queries, 1024) * score_columns * 4)
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -44,6 +44,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +82/-27; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +30/-17; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +30/-12
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +232/-3; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py` modified +193/-1; `test/runtime/test_deepseek_v41_cache.py` modified +101/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_block_maxima.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3007 - refactor(layers): table-driven rope scaling construction in get_rope

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3007
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `ee5b468f165a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+627/-212，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-20 (28 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-20 (28 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-20
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3010 - perf(dsv41): speed up the decode attention projections

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3010
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` 等 6 个文件；关联提交 `17d551f75cdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1755/-76，可读 patch 2224 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32 (256 lines); hunks: -25,7 +25,8; -81,13 +82,21; symbols: apply, apply_with_activation, _reads_swizzled_scales, _replicated，涉及 `apply, apply_with_activation, _reads_swizzled_scales`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +334/-6 (340 lines); hunks: -89,6 +89,13; -432,11 +439,17 @@ def _mm_mxfp8_prepacked(; symbols: _mm_mxfp8_prepacked, mm, grouped_bf16_projection_quantize_fp8, _fp8_projection_kernel，涉及 `_mm_mxfp8_prepacked, mm, grouped_bf16_projection_quantize_fp8`；`tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` added +333/-0 (333 lines); hunks: -0,0 +1,333; symbols: _inverse_cache, _reference, _quantize_group32, _unpack，涉及 `_inverse_cache, _reference, _quantize_group32`；`test/runtime/test_deepseek_v41_model.py` modified +269/-4 (273 lines); hunks: -49,7 +49,13; -2220,6 +2226,198 @@ def fresh_model(model_config, load_config):; symbols: fresh_model, _TinyFp8WoAModel, __init__, post_load_weights，涉及 `fresh_model, _TinyFp8WoAModel, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32 (256 lines); hunks: -25,7 +25,8; -81,13 +82,21; symbols: apply, apply_with_activation, _reads_swizzled_scales, _replicated
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +334/-6 (340 lines); hunks: -89,6 +89,13; -432,11 +439,17 @@ def _mm_mxfp8_prepacked(; symbols: _mm_mxfp8_prepacked, mm, grouped_bf16_projection_quantize_fp8, _fp8_projection_kernel
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` added +333/-0 (333 lines); hunks: -0,0 +1,333; symbols: _inverse_cache, _reference, _quantize_group32, _unpack
  - `test/runtime/test_deepseek_v41_model.py` modified +269/-4 (273 lines); hunks: -49,7 +49,13; -2220,6 +2226,198 @@ def fresh_model(model_config, load_config):; symbols: fresh_model, _TinyFp8WoAModel, __init__, post_load_weights
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +192/-1 (193 lines); hunks: -24,7 +24,7; -1840,6 +1840,197 @@ def _launch_query(values, positions, cache, output, head...; symbols: _launch_query, _ue8m0_inverse, _rope_quantize_fp8_grouped, triton_dsv41_rope_quantize_fp8_grouped
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -25,7 +25,8 @@
-Only grouped wo_a is dequantized to BF16, after selecting this TP rank's rows.
+Grouped wo_a keeps its FP8 codes where a grouped FP8 kernel serves them, and is
+dequantized to BF16 otherwise, after selecting this TP rank's rows.
@@ -81,13 +82,21 @@
+    rope_quantize_fp8_grouped,
+    fp8_projection,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py
@@ -89,6 +89,13 @@
+    "fp8_projection",
+    "grouped_fp8_projection",
+    "grouped_fp8_projection_quantize_fp8",
+    "has_grouped_fp8_projection",
+    "prepare_fp8_projection",
+    "prepare_grouped_fp8_projection",
diff -- tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py
@@ -0,0 +1,333 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +334/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +192/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/triton.py` modified +60/-19; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +30/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/__init__.py` modified +9/-3
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` added +333/-0; `test/runtime/test_deepseek_v41_model.py` modified +269/-4
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3028 - perf(moe): run the DSV4.1 shared expert inside the MegaMoE launch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3028
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `66d1789d5cd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+668/-51，可读 patch 1043 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0 (64 lines); hunks: -21,6 +21,7; -50,6 +51,8; symbols: _deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading, fuse_shared_expert，涉及 `_deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading`；`test/runtime/test_deepseek_v41_model.py` modified +58/-0 (58 lines); hunks: -29,6 +29,7; -4281,3 +4282,60 @@ def test_distributed_model_qcp_four_way(monkeypatch, tmp_...; symbols: test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse，涉及 `test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0 (64 lines); hunks: -21,6 +21,7; -50,6 +51,8; symbols: _deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading, fuse_shared_expert
  - `test/runtime/test_deepseek_v41_model.py` modified +58/-0 (58 lines); hunks: -29,6 +29,7; -4281,3 +4282,60 @@ def test_distributed_model_qcp_four_way(monkeypatch, tmp_...; symbols: test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -21,6 +21,7 @@
+import logging
@@ -50,6 +51,8 @@
+logger = logging.getLogger(__name__)
@@ -293,6 +296,8 @@ def __init__(
+        # Set once MegaMoE runs the shared expert inside its own launch.
+        self.shared_expert_fused = False
diff -- test/runtime/test_deepseek_v41_model.py
@@ -29,6 +29,7 @@
+import logging
@@ -4281,3 +4282,60 @@ def test_distributed_model_qcp_four_way(monkeypatch, tmp_path):
+@pytest.mark.parametrize("case", ["fused", "limit_differs", "kernel_declines"])
+def test_mega_moe_takes_the_shared_expert_once(monkeypatch, caplog, case):
+    """The MoE hands its FP8 shared expert to a kernel that fuses it, once, and
+    keeps it, saying why, when MegaMoE would clamp it with a different SwiGLU
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +58/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3067 - perf(dsv41): gather Engram host rows straight into wkv's MXFP8 input

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3067
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`；关联提交 `ca12a68ffe9b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+377/-43，可读 patch 513 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41 (113 lines); hunks: -33,8 +33,10; -501,6 +503,12 @@ def __init__(; symbols: __init__, _register_host_for_gpu, _apply, load_sharded，涉及 `__init__, _register_host_for_gpu, _apply`；`test/runtime/test_deepseek_v41_engram.py` modified +61/-0 (61 lines); hunks: -606,6 +606,67 @@ def test_cuda_quantized_projection_forward():; symbols: test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup，涉及 `test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41 (113 lines); hunks: -33,8 +33,10; -501,6 +503,12 @@ def __init__(; symbols: __init__, _register_host_for_gpu, _apply, load_sharded
  - `test/runtime/test_deepseek_v41_engram.py` modified +61/-0 (61 lines); hunks: -606,6 +606,67 @@ def test_cuda_quantized_projection_forward():; symbols: test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -33,8 +33,10 @@
-  Host tables stay in anonymous or shared host memory and gather through UVA.
-  Their GPU registrations are released before their backing memory is freed.
+  Host tables stay in anonymous or shared host memory, one packed
+  [codes | scales] row per entry, and gather through UVA. Their GPU
+  registrations are released before their backing memory is freed. When a
+  rank holds every row it looks up, the gather emits wkv's MXFP8 input directly.
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -606,6 +606,67 @@ def test_cuda_quantized_projection_forward():
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
+def test_cuda_host_table_feeds_wkv_its_mxfp8_rows():
+    """A shared host table hands wkv quantized rows; the output is the GPU
+    table's BF16 round trip bit for bit, eagerly and replayed."""
+    quant = Mxfp8Config.from_config(
+        {
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +61/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3094 - test(dsv41): give the mega-MoE stand-in a shared_expert_fused field

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3094
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v4_config.py`；关联提交 `3febbfd68a3c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-0，可读 patch 8 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines); hunks: -658,6 +658,7 @@ def routed_experts(**kwargs):; symbols: routed_experts，涉及 `routed_experts`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines); hunks: -658,6 +658,7 @@ def routed_experts(**kwargs):; symbols: routed_experts
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -658,6 +658,7 @@ def routed_experts(**kwargs):
+            shared_expert_fused=False,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3075 - perf(dsv41): clean only the live tiles of each indexer score row

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3075
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；关联提交 `e2f4a3eced4e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+84/-4，可读 patch 117 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +70/-0 (70 lines); hunks: -52,6 +52,7; -1048,6 +1049,75 @@ def run(shared):; symbols: run, _reference_clean, test_wide_clean_logits_strides_each_row_over_its_tiles, _full_inputs，涉及 `run, _reference_clean, test_wide_clean_logits_strides_each_row_over_its_tiles`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +14/-4 (18 lines); hunks: -2759,10 +2759,16 @@ def _clean_logits(; -4184,7 +4190,11 @@ def _clean_logits_output(; symbols: _clean_logits, _clean_logits_output，涉及 `_clean_logits, _clean_logits_output`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +70/-0 (70 lines); hunks: -52,6 +52,7; -1048,6 +1049,75 @@ def run(shared):; symbols: run, _reference_clean, test_wide_clean_logits_strides_each_row_over_its_tiles, _full_inputs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +14/-4 (18 lines); hunks: -2759,10 +2759,16 @@ def _clean_logits(; -4184,7 +4190,11 @@ def _clean_logits_output(; symbols: _clean_logits, _clean_logits_output
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -52,6 +52,7 @@
+from utils import assert_no_triton_compile
@@ -1048,6 +1049,75 @@ def run(shared):
+def _reference_clean(values, lengths, table, pages, capacity, width, page_size):
+    """Torch oracle: valid logits, -inf for future columns and invalid pages."""
+    columns = torch.arange(width, device=values.device)
+    valid = (columns[None, :] < capacity) & (
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -2759,10 +2759,16 @@ def _clean_logits(
-    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
+    row = tl.program_id(0).to(tl.int64)
-    if not LIVE_TILES_ONLY or tile * B < end:
-        column = tile * B + tl.arange(0, B)
+    # A row's programs stride over its tiles. A live-only clean visits just the
+    # tiles before end, so a wide capacity launches no idle programs.
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +70/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +14/-4
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3104 - fix(runtime): separate input token bounds from output vocabulary

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3104
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `60875e9f34f7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 25 个文件，+494/-34，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +69/-2 (71 lines)；`python/tokenspeed/runtime/configs/model_config.py` modified +14/-1 (15 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +4/-1 (5 lines)；`python/tokenspeed/runtime/execution/multimodal_runtime.py` modified +1/-1 (2 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +69/-2 (71 lines)
  - `python/tokenspeed/runtime/configs/model_config.py` modified +14/-1 (15 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +4/-1 (5 lines)
  - `python/tokenspeed/runtime/execution/multimodal_runtime.py` modified +1/-1 (2 lines)
  - `tokenspeed-engine/crates/ts-control/src/ingress.rs` modified +64/-7 (71 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +69/-2
  - runtime: `python/tokenspeed/runtime/configs/model_config.py` modified +14/-1; `python/tokenspeed/runtime/execution/model_executor.py` modified +4/-1; `python/tokenspeed/runtime/execution/multimodal_runtime.py` modified +1/-1; `tokenspeed-engine/crates/ts-control/src/ingress.rs` modified +64/-7; `python/tokenspeed/runtime/execution/input_buffer.py` modified +19/-3; `python/tokenspeed/runtime/execution/model_runner.py` modified +19/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #2662 - feat(monokernel): opt-in decode monokernels on gfx950 for Qwen3.8-Flash-Next-Quark-MXFP4

- 链接: https://github.com/lightseekorg/tokenspeed/pull/2662
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `bcd94c1f7294`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 72 个文件，+16356/-51，可读 patch 16855 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -945,6 +945,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`；`python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0 (753 lines); hunks: -0,0 +1,753; symbols: Qwen4ExpMonokernelState, __init__, start_step, draft_lengths，涉及 `Qwen4ExpMonokernelState, __init__, start_step`；`python/tokenspeed/runtime/models/monokernel.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: with, MonokernelState, __init__, start_step，涉及 `with, MonokernelState, __init__`；`python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3 (84 lines); hunks: -28,6 +28,13; -49,6 +56,10; symbols: forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel, _decode_monokernel，涉及 `forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -945,6 +945,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
  - `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0 (753 lines); hunks: -0,0 +1,753; symbols: Qwen4ExpMonokernelState, __init__, start_step, draft_lengths
  - `python/tokenspeed/runtime/models/monokernel.py` added +167/-0 (167 lines); hunks: -0,0 +1,167; symbols: with, MonokernelState, __init__, start_step
  - `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3 (84 lines); hunks: -28,6 +28,13; -49,6 +56,10; symbols: forward, Qwen4ExpMonokernelDraftAttentionDecoderLayer, Qwen4ExpDraftModel, _decode_monokernel
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +76/-0 (76 lines); hunks: -1002,6 +1002,82 @@ def start_prefetch(self, input_ids: torch.Tensor, ctx: Fo...; symbols: start_prefetch, fused_operands, forward
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -945,6 +945,7 @@ class ConfigArgs(SimpleNamespace):
+        decode_monokernel=False,
diff -- python/tokenspeed/runtime/models/qwen4_exp_monokernel.py
@@ -0,0 +1,753 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/monokernel.py
@@ -0,0 +1,167 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/models/qwen4_exp_monokernel.py` added +753/-0; `python/tokenspeed/runtime/models/monokernel.py` added +167/-0; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +81/-3; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +76/-0; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +60/-4; `python/tokenspeed/runtime/layers/attention/backends/state/mamba.py` modified +46/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3006 - refactor(kernel): centralize optional-package probes in tokenspeed_kernel._optional

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3006
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py`；关联提交 `7d94a5c8d6f9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+189/-150，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +7/-11 (18 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +5/-5 (10 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +2/-5 (7 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/deep_gemm.py` modified +4/-3 (7 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +7/-11 (18 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +5/-5 (10 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +2/-5 (7 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/deep_gemm.py` modified +4/-3 (7 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +2/-3 (5 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +7/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +5/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +2/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/deep_gemm.py` modified +4/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +2/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/residual/deep_gemm.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3102 - perf: fuse V4.1 decode attention with FP8 output

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3102
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py` 等 10 个文件；关联提交 `df2818e680bf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1549/-20，可读 patch 1861 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18 (117 lines); hunks: -80,6 +80,7; -96,6 +97,7; symbols: __init__, warmup_output_projections, prepare_fused_decode, _kernel_attn_sink，涉及 `__init__, warmup_output_projections, prepare_fused_decode`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1 (51 lines); hunks: -2011,6 +2011,11 @@ def _decode_schedule(self, swa_lens, global_lens):; -2028,14 +2033,19 @@ def forward_v41(; symbols: _decode_schedule, supports_fused_attention, forward_v41，涉及 `_decode_schedule, supports_fused_attention, forward_v41`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0 (30 lines); hunks: -126,6 +126,10 @@ def __init__(; -171,16 +175,42 @@ def forward_v41(; symbols: __init__, query_metadata, supports_fused_attention, _workspace，涉及 `__init__, query_metadata, supports_fused_attention`；`test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: pdl_for_fp8_gemm, _supported_config, _attention, _random_codes，涉及 `pdl_for_fp8_gemm, _supported_config, _attention`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18 (117 lines); hunks: -80,6 +80,7; -96,6 +97,7; symbols: __init__, warmup_output_projections, prepare_fused_decode, _kernel_attn_sink
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1 (51 lines); hunks: -2011,6 +2011,11 @@ def _decode_schedule(self, swa_lens, global_lens):; -2028,14 +2033,19 @@ def forward_v41(; symbols: _decode_schedule, supports_fused_attention, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0 (30 lines); hunks: -126,6 +126,10 @@ def __init__(; -171,16 +175,42 @@ def forward_v41(; symbols: __init__, query_metadata, supports_fused_attention, _workspace
  - `test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: pdl_for_fp8_gemm, _supported_config, _attention, _random_codes
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_fused_decode.py` added +412/-0 (412 lines); hunks: -0,0 +1,412; symbols: projection_dependencies, _weights, _rotate, _selected_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -80,6 +80,7 @@
+    prepare_fused_decode_weights,
@@ -96,6 +97,7 @@
+    prepare_mxfp8_weight_scales,
@@ -1035,6 +1037,10 @@ def __init__(
+        self.register_buffer("fused_q_weight", None, persistent=False)
+        self.register_buffer("fused_q_scales", None, persistent=False)
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2011,6 +2011,11 @@ def _decode_schedule(self, swa_lens, global_lens):
+    @property
+    def supports_fused_attention(self) -> bool:
+        # FP8 output must follow the complete softmax, not a DCP partial.
+        return self.kvp_size == 1
@@ -2028,14 +2033,19 @@ def forward_v41(
+        fused_decode_groups: int | None,
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -126,6 +126,10 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +271/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +75/-0
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_fused_decode.py` added +412/-0; `test/runtime/test_deepseek_v41_cache.py` modified +11/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_fused_decode.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_fused_decode.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3126 - perf(dsv41): batch prefill indexer requests into one call

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3126
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` 等 11 个文件；关联提交 `daef4d906952`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+771/-94，可读 patch 1278 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15 (173 lines); hunks: -1400,9 +1400,9 @@ def select_global(; -1583,24 +1583,31 @@ def select_global(; symbols: select_global，涉及 `select_global`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13 (63 lines); hunks: -298,6 +298,8 @@ def workspace_bytes(self) -> int:; -331,8 +333,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes，涉及 `workspace_bytes`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +221/-13 (234 lines); hunks: -29,6 +29,7; -43,9 +44,11; symbols: test_full_score_bf16_producer_masking_and_selection, test_mask_invalid_pages_in_place_without_recompiling, run，涉及 `test_full_score_bf16_producer_masking_and_selection, test_mask_invalid_pages_in_place_without_recompiling, run`；`test/runtime/test_deepseek_v41_cache.py` modified +119/-1 (120 lines); hunks: -28,6 +28,7; -1055,7 +1056,8 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk, test_one_request_full_window_splits_when_logits_exceed_budget，涉及 `test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15 (173 lines); hunks: -1400,9 +1400,9 @@ def select_global(; -1583,24 +1583,31 @@ def select_global(; symbols: select_global
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13 (63 lines); hunks: -298,6 +298,8 @@ def workspace_bytes(self) -> int:; -331,8 +333,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +221/-13 (234 lines); hunks: -29,6 +29,7; -43,9 +44,11; symbols: test_full_score_bf16_producer_masking_and_selection, test_mask_invalid_pages_in_place_without_recompiling, run
  - `test/runtime/test_deepseek_v41_cache.py` modified +119/-1 (120 lines); hunks: -28,6 +28,7; -1055,7 +1056,8 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk, test_one_request_full_window_splits_when_logits_exceed_budget
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +68/-27 (95 lines); hunks: -34,7 +34,10; -59,6 +62,7; symbols: _paged_scores, _pack_index_keys, _dense_scores, index_topk
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1400,9 +1400,9 @@ def select_global(
-        owner-local history retains per-request windows. Prefill bounds query
-        tiles and score scratch. TP gathers Q/weight tiles once, not scores per
-        history tile.
+        owner-local history retains per-request windows. Canonical replicated-cache
+        prefill batches request windows into one index_topk call within the
+        index_logit_rows budget. TP gathers Q/weight once per call.
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -298,6 +298,8 @@ def workspace_bytes(self) -> int:
+        from tokenspeed_kernel.ops.attention.dsv41 import index_logit_rows
@@ -331,8 +333,7 @@ def workspace_bytes(self) -> int:
-        # Prefill bounds its logits tile; paged decode scores the whole batch.
-        # Reserve native BF16 logits plus cleaning and selection copies.
+        # Packed index Q (32 global heads, one packed row each).
@@ -341,24 +342,60 @@ def workspace_bytes(self) -> int:
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -29,6 +29,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +68/-27; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +80/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +29/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_metadata.py` modified +19/-1
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +221/-13; `test/runtime/test_deepseek_v41_cache.py` modified +119/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3135 - perf(dsv41): batch prefill attention requests into one call

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3135
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 8 个文件；关联提交 `0e39289ea04d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1634/-167，可读 patch 2409 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80 (543 lines); hunks: -71,8 +71,11; -251,6 +254,43 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout, V41IndexGeometry，涉及 `V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20 (88 lines); hunks: -47,6 +47,7; -298,6 +299,8 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes，涉及 `workspace_bytes`；`python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0 (31 lines); hunks: -48,6 +48,8; -221,3 +223,32 @@ def v41_table_widths(context_len: int, reservation_tokens:...; symbols: v41_table_widths, v41_prefill_kv_workspace_rows，涉及 `v41_table_widths, v41_prefill_kv_workspace_rows`；`test/runtime/test_deepseek_v41_cache.py` modified +279/-2 (281 lines); hunks: -28,6 +28,7; -1051,11 +1052,13 @@ def test_packed_config_and_recipe_capacity(verify_width,...; symbols: test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches, counting，涉及 `test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80 (543 lines); hunks: -71,8 +71,11; -251,6 +254,43 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout, V41IndexGeometry
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20 (88 lines); hunks: -47,6 +47,7; -298,6 +299,8 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0 (31 lines); hunks: -48,6 +48,8; -221,3 +223,32 @@ def v41_table_widths(context_len: int, reservation_tokens:...; symbols: v41_table_widths, v41_prefill_kv_workspace_rows
  - `test/runtime/test_deepseek_v41_cache.py` modified +279/-2 (281 lines); hunks: -28,6 +28,7; -1051,11 +1052,13 @@ def test_packed_config_and_recipe_capacity(verify_width,...; symbols: test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches, counting
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +172/-5 (177 lines); hunks: -2789,24 +2789,99 @@ def clean_logits(values, lengths, table, pages, capacity...; -3540,6 +3615,96 @@ def global_slots(rows, positions, requests, table, ratio,...; symbols: clean_logits, _dense_ranges, _mask_invalid_pages, mask_invalid_pages
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -71,8 +71,11 @@
+    V41_HEAD_DIM,
+    V41_WINDOW_SIZE,
+    v41_prefill_kv_workspace_rows,
@@ -251,6 +254,43 @@ class V41SWAQueryPlan:
+@dataclass
+class V41PrefillBatch:
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -47,6 +47,7 @@
+    v41_prefill_kv_workspace_rows,
@@ -298,6 +299,8 @@ def workspace_bytes(self) -> int:
+        from tokenspeed_kernel.ops.attention.dsv41 import index_logit_rows
@@ -317,22 +320,31 @@ def workspace_bytes(self) -> int:
-        query_tile = min(queries, V41_PREFILL_QUERY_TILE)
-        # Native Q and output coexist for one tile. Previous tiles release the
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py
@@ -48,6 +48,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +172/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +79/-9
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +279/-2; `tokenspeed-kernel/test/ops/test_attention_dsv41_prefill_indices.py` added +134/-0; `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_flash_mla.py` added +73/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_prefill_indices.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_flash_mla.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3093 - feat(rl): support rl

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3093
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py` 等 9 个文件；关联提交 `b9415081e503`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 91 个文件，+3461/-1005，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +21/-35 (56 lines)；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-7 (17 lines)；`python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +1/-1 (2 lines)；`test/runtime/test_deepseek_v41_cache.py` modified +62/-38 (100 lines)。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +21/-35 (56 lines)
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-7 (17 lines)
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +1/-1 (2 lines)
  - `test/runtime/test_deepseek_v41_cache.py` modified +62/-38 (100 lines)
  - `test/runtime/test_deepseek_v41_engram.py` modified +19/-11 (30 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +21/-35; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-7; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +1/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +62/-38; `test/runtime/test_deepseek_v41_engram.py` modified +19/-11; `test/runtime/test_deepseek_v41_kvp.py` modified +19/-11; `test/runtime/test_deepseek_v41_attention.py` modified +18/-11; `test/runtime/test_deepseek_v41_model.py` modified +17/-12
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_kvp.py`, `test/runtime/test_deepseek_v41_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3149 - fix(test): pass fused_decode_groups in the V4.1 batched-prefill tests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3149
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`；关联提交 `2724f0a4e4ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 16 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1799,6 +1799,7 @@ def run(rows_budget):; -1865,6 +1866,7 @@ def run(layer):; symbols: run，涉及 `run`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1799,6 +1799,7 @@ def run(rows_budget):; -1865,6 +1866,7 @@ def run(layer):; symbols: run
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1799,6 +1799,7 @@ def run(rows_budget):
+                    fused_decode_groups=None,
@@ -1865,6 +1866,7 @@ def run(layer):
+            fused_decode_groups=None,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3122 - perf(spec): shorten the dflash2 draft step and keep sampling vocab-sharded

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3122
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `885ede9ebc1f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 58 个文件，+4764/-530，可读 patch 6578 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -987,6 +987,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/layers/logits_processor.py` modified +184/-46 (230 lines); hunks: -21,6 +21,7; -71,6 +72,7; symbols: __init__, require_full_vocab_logits, fuse_argmax, keep_sampled_logits_vocab_sharded，涉及 `__init__, require_full_vocab_logits, fuse_argmax`；`python/tokenspeed/runtime/layers/sampled_vocab_shard.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: gather_topk_pairs, SampledVocabShard, rows, full_logits，涉及 `gather_topk_pairs, SampledVocabShard, rows`；`python/tokenspeed/runtime/models/dflash2.py` modified +122/-7 (129 lines); hunks: -23,20 +23,28; -47,6 +55,16; symbols: _dflash2_config_value, _reduce_norm, __init__, forward，涉及 `_dflash2_config_value, _reduce_norm, __init__`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -987,6 +987,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `python/tokenspeed/runtime/layers/logits_processor.py` modified +184/-46 (230 lines); hunks: -21,6 +21,7; -71,6 +72,7; symbols: __init__, require_full_vocab_logits, fuse_argmax, keep_sampled_logits_vocab_sharded
  - `python/tokenspeed/runtime/layers/sampled_vocab_shard.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: gather_topk_pairs, SampledVocabShard, rows, full_logits
  - `python/tokenspeed/runtime/models/dflash2.py` modified +122/-7 (129 lines); hunks: -23,20 +23,28; -47,6 +55,16; symbols: _dflash2_config_value, _reduce_norm, __init__, forward
  - `python/tokenspeed/runtime/layers/dense/fp8_weight_only.py` added +106/-0 (106 lines); hunks: -0,0 +1,106; symbols: quantize_fp8_weight_rows, Fp8WeightOnlyLinearMethod, create_weights, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -987,6 +987,7 @@ def forward(ctx, input_ids, positions, **kwargs):
+    executor._samples_from_vocab_shard = False
diff -- python/tokenspeed/runtime/layers/logits_processor.py
@@ -21,6 +21,7 @@
+import functools
@@ -71,6 +72,7 @@
+from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
@@ -392,6 +394,9 @@ def __init__(
+        # Global token id of this rank's first vocabulary column when the
+        # sampled rows stay vocab-sharded; see keep_sampled_logits_vocab_sharded.
diff -- python/tokenspeed/runtime/layers/sampled_vocab_shard.py
@@ -0,0 +1,151 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/logits_processor.py` modified +184/-46; `python/tokenspeed/runtime/layers/sampled_vocab_shard.py` added +151/-0; `python/tokenspeed/runtime/models/dflash2.py` modified +122/-7; `python/tokenspeed/runtime/layers/dense/fp8_weight_only.py` added +106/-0; `python/tokenspeed/runtime/layers/quantization/fp8_weight_only.py` added +95/-0; `python/tokenspeed/runtime/layers/vocab_parallel_topk.py` modified +53/-28
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3139 - perf(dsv41): fuse prefill attention FP8 output, DeepGEMM front GEMMs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3139
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `a12c14de44aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+962/-103，可读 patch 1657 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42 (260 lines); hunks: -98,6 +98,7; -109,6 +110,7; symbols: process_weights_after_loading, prepare_weight_scales, apply_into, apply，涉及 `process_weights_after_loading, prepare_weight_scales, apply_into`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8 (103 lines); hunks: -291,6 +291,26 @@ class V41PrefillLayout:; -2246,6 +2266,15 @@ def supports_fused_attention(self) -> bool:; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, supports_fused_attention，涉及 `V41PrefillLayout, zeroed_fused_output, V41IndexGeometry`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0 (7 lines); hunks: -130,6 +130,13 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_fused_prefill, _workspace，涉及 `query_metadata, supports_fused_attention, supports_fused_prefill`；`test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2 (150 lines); hunks: -20,7 +20,11; -37,7 +41,7; symbols: projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout, test_fused_prefill_support_follows_the_query_group，涉及 `projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42 (260 lines); hunks: -98,6 +98,7; -109,6 +110,7; symbols: process_weights_after_loading, prepare_weight_scales, apply_into, apply
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8 (103 lines); hunks: -291,6 +291,26 @@ class V41PrefillLayout:; -2246,6 +2266,15 @@ def supports_fused_attention(self) -> bool:; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, supports_fused_attention
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0 (7 lines); hunks: -130,6 +130,13 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_fused_prefill, _workspace
  - `test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2 (150 lines); hunks: -20,7 +20,11; -37,7 +41,7; symbols: projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout, test_fused_prefill_support_follows_the_query_group
  - `test/runtime/test_deepseek_v41_model.py` modified +9/-4 (13 lines); hunks: -2374,15 +2374,16 @@ def prepare_global_selection(; -2405,9 +2406,13 @@ def run():; symbols: prepare_global_selection, recording, run
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -98,6 +98,7 @@
+    warmup_fp8_projection,
@@ -109,6 +110,7 @@
+    try_mhc_shifted_post_pre_norm_quantize_fp8,
@@ -345,6 +347,43 @@ def process_weights_after_loading(self, layer: nn.Module) -> None:
+    @torch.no_grad()
+    def prepare_weight_scales(self, layer: nn.Module) -> None:
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -291,6 +291,26 @@ class V41PrefillLayout:
+def zeroed_fused_output(
+    q: torch.Tensor, groups: int, rows: int
+) -> tuple[torch.Tensor, torch.Tensor]:
+    """Zeroed grouped FP8 attention output in the fused kernel's own layout.
+    Batches of one prefill step fill disjoint rows, so the destination has to
+    match what the kernel returns for one batch. The codes are contiguous
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -130,6 +130,13 @@ def query_metadata(self, mode):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2; `test/runtime/test_deepseek_v41_model.py` modified +9/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3178 - feat(model): mask DeepSeek V4.1 control tokens

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3178
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `ea7353dc3a68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+184/-5，可读 patch 313 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -154,6 +154,7; -2988,10 +2989,60 @@ def _image_mask_from_spans(; symbols: _image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__, _project_logits，涉及 `_image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -47,6 +47,7; -494,6 +495,10 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target，涉及 `forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target`；`test/runtime/test_deepseek_v41_model.py` modified +108/-4 (112 lines); hunks: -387,8 +387,11 @@ def begin_indexer_stage(self):; -410,8 +413,8 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; symbols: begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype，涉及 `begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -154,6 +154,7; -2988,10 +2989,60 @@ def _image_mask_from_spans(; symbols: _image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__, _project_logits
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -47,6 +47,7; -494,6 +495,10 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target
  - `test/runtime/test_deepseek_v41_model.py` modified +108/-4 (112 lines); hunks: -387,8 +387,11 @@ def begin_indexer_stage(self):; -410,8 +413,8 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; symbols: begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -154,6 +154,7 @@
+from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
@@ -2988,10 +2989,60 @@ def _image_mask_from_spans(
+class _DeepseekV41LogitsProcessor(LogitsProcessor):
+    """Keep V4.1 control and image-placeholder tokens out of generated text."""
+    _token_blacklist = (0, 2, 129262, 129263, 129264)
+    def __init__(self, *args, **kwargs) -> None:
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -47,6 +47,7 @@
+from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
@@ -494,6 +495,10 @@ def forward_backbone(
+    # Match the target-only blacklist: proposals stay unmasked; target verify
+    # still rejects them through the target's masked distribution.
+    logits_processor_cls = LogitsProcessor
diff -- test/runtime/test_deepseek_v41_model.py
@@ -387,8 +387,11 @@ def begin_indexer_stage(self):
-    device, fused, dtype, rank, tp_size, world_size
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +108/-4
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3168 - feat(dev): reload edited forward code into a running engine

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3168
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `c967f30f1569`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 41 个文件，+3889/-105，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines)；`python/tokenspeed/runtime/execution/model_executor.py` modified +21/-3 (24 lines)；`python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` modified +11/-0 (11 lines)；`tokenspeed-kernel/python/tokenspeed_kernel/hot_reload.py` added +954/-0 (954 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines)
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +21/-3 (24 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` modified +11/-0 (11 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/hot_reload.py` added +954/-0 (954 lines)
  - `tokenspeed-engine/crates/ts-control/src/control.rs` modified +352/-7 (359 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +21/-3; `python/tokenspeed/runtime/layers/attention/backends/paged/tree_verify.py` modified +11/-0; `tokenspeed-kernel/python/tokenspeed_kernel/hot_reload.py` added +954/-0; `tokenspeed-engine/crates/ts-control/src/control.rs` modified +352/-7; `python/tokenspeed/runtime/execution/forward_reload.py` added +268/-0; `python/tokenspeed/runtime/execution/device.py` modified +125/-33
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3202 - test: match grouped FP8 projection hardware support

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3202
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py`；关联提交 `46ce8c88974e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+31/-5，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +31/-5 (36 lines)。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +31/-5 (36 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +31/-5
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3209 - ci: skip a model's tasks when a pull request changes only other models

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3209
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`；关联提交 `b1987d9914b4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 29 个文件，+511/-11，可读 patch 764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +8/-0 (8 lines); hunks: -5,6 +5,14 @@ workflow_stage: model-test；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +8/-0 (8 lines); hunks: -5,6 +5,14 @@ workflow_stage: model-test；`test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +8/-0 (8 lines); hunks: -4,6 +4,14 @@ type: eval。
- 代码 diff 细节:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +8/-0 (8 lines); hunks: -5,6 +5,14 @@ workflow_stage: model-test
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +8/-0 (8 lines); hunks: -5,6 +5,14 @@ workflow_stage: model-test
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +8/-0 (8 lines); hunks: -4,6 +4,14 @@ type: eval
- 关键代码摘录:

```diff
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -5,6 +5,14 @@ workflow_stage: model-test
+# The model modules this task serves; pull requests changing only other models skip it.
+model_sources:
+  - python/tokenspeed/runtime/models/deepseek_v41.py
+  - python/tokenspeed/runtime/models/deepseek_v41_dspark.py
+  - python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
+  - python/tokenspeed/runtime/models/deepseek_v41_engram.py
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml
@@ -5,6 +5,14 @@ workflow_stage: model-test
+# The model modules this task serves; pull requests changing only other models skip it.
+model_sources:
+  - python/tokenspeed/runtime/models/deepseek_v41.py
+  - python/tokenspeed/runtime/models/deepseek_v41_dspark.py
+  - python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
+  - python/tokenspeed/runtime/models/deepseek_v41_engram.py
diff -- test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml
@@ -4,6 +4,14 @@ type: eval
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +8/-0; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +8/-0; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3230 - fix(runtime): read HF metadata from the local cache in offline mode

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3230
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_tokenizer.py`；关联提交 `aadcb0f05932`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+41/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_tokenizer.py` modified +2/-0 (2 lines)；`python/tokenspeed/runtime/utils/hf_transformers_utils.py` modified +4/-0 (4 lines)。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_tokenizer.py` modified +2/-0 (2 lines)
  - `python/tokenspeed/runtime/utils/hf_transformers_utils.py` modified +4/-0 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/utils/hf_transformers_utils.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_tokenizer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3241 - ci: run every model task when a pull request changes a speculative-decoding model module

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3241
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`；关联提交 `5df9416bb1ca`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 24 个文件，+39/-32，可读 patch 292 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-2 (2 lines); hunks: -8,8 +8,6 @@ triggers:；`test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-2 (2 lines); hunks: -8,8 +8,6 @@ triggers:；`test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-2 (2 lines); hunks: -7,8 +7,6 @@ triggers:。
- 代码 diff 细节:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-2 (2 lines); hunks: -8,8 +8,6 @@ triggers:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-2 (2 lines); hunks: -8,8 +8,6 @@ triggers:
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-2 (2 lines); hunks: -7,8 +7,6 @@ triggers:
- 关键代码摘录:

```diff
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -8,8 +8,6 @@ triggers:
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark.py
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml
@@ -8,8 +8,6 @@ triggers:
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark.py
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
diff -- test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml
@@ -7,8 +7,6 @@ triggers:
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark.py
-  - python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-2; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-2
- 验证与风险: 选中的变更文件包含测试 `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3247 - fix(dsv41): keep cache gather output offsets 64-bit

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3247
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `1eea7819fb70`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+37/-2，可读 patch 53 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +33/-0 (33 lines); hunks: -195,6 +195,39 @@ def test_paged_field_strides_padding_and_invalid_slots(devi...; symbols: test_paged_field_strides_padding_and_invalid_slots, test_cache_gather_output_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking，涉及 `test_paged_field_strides_padding_and_invalid_slots, test_cache_gather_output_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-2 (6 lines); hunks: -289,8 +289,10 @@ def _gather_kernel(; symbols: _gather_kernel，涉及 `_gather_kernel`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +33/-0 (33 lines); hunks: -195,6 +195,39 @@ def test_paged_field_strides_padding_and_invalid_slots(devi...; symbols: test_paged_field_strides_padding_and_invalid_slots, test_cache_gather_output_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-2 (6 lines); hunks: -289,8 +289,10 @@ def _gather_kernel(; symbols: _gather_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -195,6 +195,39 @@ def test_paged_field_strides_padding_and_invalid_slots(device, fmt):
+def test_cache_gather_output_rows_past_int32(device):
+    """Gather output rows whose offsets pass 2**31 elements land in place.
+    The prefill workspace gathers a batch's whole owner history, more than
+    2**31 / 512 rows near a 1M-token context.
+    """
+    fmt, dim, tail = "global", 512, 3
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -289,8 +289,10 @@ def _gather_kernel(
-    row = tl.program_id(0)
-    slot = tl.load(Slots + row).to(tl.int64) if GATHER else row.to(tl.int64)
+    # A batch's gathered history can pass 2**31 / D output rows (the prefill
+    # workspace near a 1M-token context), so the row offset is 64-bit.
+    row = tl.program_id(0).to(tl.int64)
+    slot = tl.load(Slots + row).to(tl.int64) if GATHER else row
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +33/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3252 - fix(dsv41): compute the remaining cache and query copy offsets in int64

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3252
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `1b67bad7441d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+95/-6，可读 patch 145 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +83/-0 (83 lines); hunks: -228,6 +228,35 @@ def test_cache_gather_output_rows_past_int32(device):; -1226,6 +1255,60 @@ def test_native_prefill_workspace_matches_joint_softmax(q...; symbols: test_cache_gather_output_rows_past_int32, test_cache_scatter_input_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking, test_native_prefill_workspace_matches_joint_softmax，涉及 `test_cache_gather_output_rows_past_int32, test_cache_scatter_input_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +12/-6 (18 lines); hunks: -177,8 +177,10 @@ def _pack_kernel(; -581,7 +583,7 @@ def _compressor_tail_scatter_kernel(; symbols: _pack_kernel, _compressor_tail_scatter_kernel, _compressor_pool, _copy_attention_heads_kernel，涉及 `_pack_kernel, _compressor_tail_scatter_kernel, _compressor_pool`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +83/-0 (83 lines); hunks: -228,6 +228,35 @@ def test_cache_gather_output_rows_past_int32(device):; -1226,6 +1255,60 @@ def test_native_prefill_workspace_matches_joint_softmax(q...; symbols: test_cache_gather_output_rows_past_int32, test_cache_scatter_input_rows_past_int32, test_selected_attention_joint_sink_masking_and_chunking, test_native_prefill_workspace_matches_joint_softmax
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +12/-6 (18 lines); hunks: -177,8 +177,10 @@ def _pack_kernel(; -581,7 +583,7 @@ def _compressor_tail_scatter_kernel(; symbols: _pack_kernel, _compressor_tail_scatter_kernel, _compressor_pool, _copy_attention_heads_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -228,6 +228,35 @@ def test_cache_gather_output_rows_past_int32(device):
+def test_cache_scatter_input_rows_past_int32(device):
+    """Scatter reads input rows whose offsets pass 2**31 elements.
+    The codec's cache side addresses slots in 64 bits; the input rows follow a
+    caller-sized buffer, so their offsets do too. Three rows a 2**30 stride
+    apart put the last read at 2**31 elements, and a guard before the base
+    holds a sentinel a wrapped read would return instead.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -177,8 +177,10 @@ def _pack_kernel(
-    row = tl.program_id(0)
-    slot = tl.load(Slots + row * SS).to(tl.int64) if SCATTER else row.to(tl.int64)
+    # The row reads a caller-sized input, so its offset is 64-bit like the
+    # gather's output offset; the cache side is already 64-bit through slot.
+    row = tl.program_id(0).to(tl.int64)
+    slot = tl.load(Slots + row * SS).to(tl.int64) if SCATTER else row
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +83/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +12/-6
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3303 - feat(dflash): support dflash for PD

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3303
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `22b9db337c45`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 38 个文件，+2135/-76，可读 patch 3233 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-0 (3 lines); hunks: -102,6 +102,9 @@ def generate(cls, server_args, model_config, is_draft: bool)...; symbols: generate，涉及 `generate`；`test/runtime/test_deepseek_v4_config.py` modified +10/-0 (10 lines); hunks: -789,6 +789,8 @@ def test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_...; -824,6 +826,8 @@ def test_cuda_graph_replay_forwards_group_tables_to_draft_ba...; symbols: test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_group_tables, FakeBackend, refresh_decode_metadata, test_cuda_graph_replay_forwards_group_tables_to_draft_backend，涉及 `test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_group_tables, FakeBackend, refresh_decode_metadata`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-0 (3 lines); hunks: -102,6 +102,9 @@ def generate(cls, server_args, model_config, is_draft: bool)...; symbols: generate
  - `test/runtime/test_deepseek_v4_config.py` modified +10/-0 (10 lines); hunks: -789,6 +789,8 @@ def test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_...; -824,6 +826,8 @@ def test_cuda_graph_replay_forwards_group_tables_to_draft_ba...; symbols: test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_group_tables, FakeBackend, refresh_decode_metadata, test_cuda_graph_replay_forwards_group_tables_to_draft_backend
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py
@@ -102,6 +102,9 @@ def generate(cls, server_args, model_config, is_draft: bool) -> AttnConfig:
+            # V4.1 publishes packed KV from gathered projections, so its
+            # draft computes the target's query-context shard too.
+            shards_query_context=True,
diff -- test/runtime/test_deepseek_v4_config.py
@@ -789,6 +789,8 @@ def test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_group_tables(self):
+            # The runner asks a draft side whether it takes a query shard.
+            query_sharded = False
@@ -824,6 +826,8 @@ def test_cuda_graph_replay_forwards_group_tables_to_draft_backend(self):
+            # The runner asks a draft side whether it takes a query shard.
+            query_sharded = False
@@ -870,6 +874,8 @@ def test_cuda_graph_eager_draft_extend_round_runs_init_then_refresh(self):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-0
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +10/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3320 - test: isolate DSV4.1 copy offsets and update index expectations

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3320
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `f1e7d1006703`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+11/-38，可读 patch 77 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +10/-37 (47 lines); hunks: -1255,11 +1255,8 @@ def test_native_prefill_workspace_matches_joint_softmax(q...; -1268,45 +1265,21 @@ def test_native_prefill_output_rows_past_int32():; symbols: test_native_prefill_workspace_matches_joint_softmax, test_native_prefill_output_rows_past_int32, test_attention_head_copy_output_rows_past_int32，涉及 `test_native_prefill_workspace_matches_joint_softmax, test_native_prefill_output_rows_past_int32, test_attention_head_copy_output_rows_past_int32`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +10/-37 (47 lines); hunks: -1255,11 +1255,8 @@ def test_native_prefill_workspace_matches_joint_softmax(q...; -1268,45 +1265,21 @@ def test_native_prefill_output_rows_past_int32():; symbols: test_native_prefill_workspace_matches_joint_softmax, test_native_prefill_output_rows_past_int32, test_attention_head_copy_output_rows_past_int32
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -1255,11 +1255,8 @@ def test_native_prefill_workspace_matches_joint_softmax(query_chunk_size):
-@pytest.mark.skipif(
-    not _native_available(), reason="FlashMLA V4.1 on Hopper or newer required"
-)
-def test_native_prefill_output_rows_past_int32():
-    """Copy native prefill results into rows whose offsets pass 2**31 elements.
+def test_attention_head_copy_output_rows_past_int32(device):
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +10/-37
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3367 - test(runtime): give the autotune executor doubles a serving stream

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3367
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `b2783456cd9e`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+6/-0，可读 patch 20 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -965,6 +965,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -965,6 +965,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -965,6 +965,9 @@ def forward(ctx, input_ids, positions, **kwargs):
+    # autotune() runs its dummy forwards on the serving stream.
+    executor.device_module = torch.get_device_module(ib.device)
+    executor.execution_stream = executor.device_module.Stream()
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3371 - feat(model): day 0 support for Inkling 2 Small

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3371
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`；关联提交 `c485a46a1364`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 201 个文件，+30682/-903，可读 patch 36311 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-1 (4 lines); hunks: -78,7 +78,9 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; symbols: generate，涉及 `generate`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-1 (4 lines); hunks: -78,7 +78,9 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; symbols: generate
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py
@@ -78,7 +78,9 @@ def generate(cls, server_args, model_config, is_draft: bool) -> AttnConfig:
-            resolve_speculative_num_tokens(server_args, is_draft)
+            resolve_speculative_num_tokens(
+                server_args, is_draft, sample_from_anchor=False
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3161 - perf(dsv41): gather each packed Engram host row once on the BF16 path

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3161
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`；关联提交 `eeb4224d1d55`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+105/-9，可读 patch 175 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4 (9 lines); hunks: -737,11 +737,12 @@ def forward(; symbols: forward，涉及 `forward`；`test/runtime/test_deepseek_v41_engram.py` modified +74/-0 (74 lines); hunks: -973,6 +973,47 @@ def reduce_local(tensor, group, backend, op):; -1091,6 +1132,39 @@ def test_cuda_host_table_gather_matches_device_shard():; symbols: reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather, test_host_sharded_meta_keeps_rank_rows，涉及 `reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4 (9 lines); hunks: -737,11 +737,12 @@ def forward(; symbols: forward
  - `test/runtime/test_deepseek_v41_engram.py` modified +74/-0 (74 lines); hunks: -973,6 +973,47 @@ def reduce_local(tensor, group, backend, op):; -1091,6 +1132,39 @@ def test_cuda_host_table_gather_matches_device_shard():; symbols: reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather, test_host_sharded_meta_keeps_rank_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -737,11 +737,12 @@ def forward(
-                codes = host_gather.uint8_row_gather(
-                    self.weight.view(torch.uint8), local_ids, None
+                # Gather whole packed rows and split them: a gather per column
+                # view would pay each random row's host page translation twice.
+                rows = host_gather.uint8_row_gather(self.packed, local_ids, None)
+                values = _dequant_fp8_e8m0(
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -973,6 +973,47 @@ def reduce_local(tensor, group, backend, op):
+@pytest.mark.parametrize("layout, tp_size", [("sharded", 4), ("shared", 1)])
+def test_host_table_gathers_each_packed_row_once(monkeypatch, layout, tp_size):
+    """The BF16 host path makes one gather per forward over the packed table:
+    every host pass costs one random-row lookup per id, so gathering the codes
+    and scales views separately would fetch each row twice. On CPU the gather
+    is a torch index, so counting calls through the real gather is the only
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +74/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3405 - build: upgrade FlashInfer to 0.7.4

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3405
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`；关联提交 `71bbddb15fdc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+155/-65，可读 patch 577 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +14/-4 (18 lines); hunks: -11,6 +11,7; -164,7 +165,6 @@ def pd_server():; symbols: pd_server, test_quality，涉及 `pd_server, test_quality`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.patch` modified +19/-19 (38 lines); hunks: -1293,10 +1293,10 @@ index 9a6e12e23d3cd79bb179401484d4be2db1be1ae4..0fd87439...; -1320,7 +1320,7 @@ index caf3d019bc7cc83189e64e53812bfe9dbe099c1b..1aa77331d4...; symbols: CutlassMoeFCRunner, _validate_cutlass_moe_expected_m, get_cutlass_fused_moe_module，涉及 `CutlassMoeFCRunner, _validate_cutlass_moe_expected_m, get_cutlass_fused_moe_module`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/trtllm_moe.py` modified +17/-2 (19 lines); hunks: -257,6 +257,7 @@ def _install_profile_cache_key(tuner_type: type, runner_type...; -264,9 +265,23 @@ def _install_profile_cache_key(tuner_type: type, runner_typ...; symbols: _install_profile_cache_key, profile_cache_key，涉及 `_install_profile_cache_key, profile_cache_key`；`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/qsa_prims.py` modified +11/-7 (18 lines); hunks: -219,7 +219,7 @@ def run(; -276,7 +276,11 @@ def _run(; symbols: run, _run，涉及 `run, _run`。
- 代码 diff 细节:
  - `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +14/-4 (18 lines); hunks: -11,6 +11,7; -164,7 +165,6 @@ def pd_server():; symbols: pd_server, test_quality
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.patch` modified +19/-19 (38 lines); hunks: -1293,10 +1293,10 @@ index 9a6e12e23d3cd79bb179401484d4be2db1be1ae4..0fd87439...; -1320,7 +1320,7 @@ index caf3d019bc7cc83189e64e53812bfe9dbe099c1b..1aa77331d4...; symbols: CutlassMoeFCRunner, _validate_cutlass_moe_expected_m, get_cutlass_fused_moe_module
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/trtllm_moe.py` modified +17/-2 (19 lines); hunks: -257,6 +257,7 @@ def _install_profile_cache_key(tuner_type: type, runner_type...; -264,9 +265,23 @@ def _install_profile_cache_key(tuner_type: type, runner_typ...; symbols: _install_profile_cache_key, profile_cache_key
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/qsa_prims.py` modified +11/-7 (18 lines); hunks: -219,7 +219,7 @@ def run(; -276,7 +276,11 @@ def _run(; symbols: run, _run
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/dsa_prims.py` modified +3/-3 (6 lines); hunks: -83,14 +83,14 @@ def _get_plan(; symbols: _get_plan
- 关键代码摘录:

```diff
diff -- test/runtime/distributed/test_deepseek_v41_pd_1p1d.py
@@ -11,6 +11,7 @@
+import re
@@ -164,7 +165,6 @@ def pd_server():
-    accepted = 0
@@ -176,8 +176,18 @@ def test_quality(pd_server):
-        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
-        accepted += int(details.get("accepted_prediction_tokens") or 0)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.patch
@@ -1293,10 +1293,10 @@ index 9a6e12e23d3cd79bb179401484d4be2db1be1ae4..0fd87439c869dfbe11a957494e4d7fd4
-index caf3d019bc7cc83189e64e53812bfe9dbe099c1b..1aa77331d4811179b440d00a176e8be2483741de 100644
+index 3f17afe2f8f26c9e74902850031df24f37865bd8..6a92edb1946603ea8f94292e92f053066a079a32 100644
-@@ -636,0 +637,23 @@
+@@ -885,0 +886,23 @@
@@ -1320,7 +1320,7 @@ index caf3d019bc7cc83189e64e53812bfe9dbe099c1b..1aa77331d4811179b440d00a176e8be2
-@@ -638 +661,9 @@
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/trtllm_moe.py
@@ -257,6 +257,7 @@ def _install_profile_cache_key(tuner_type: type, runner_type: type) -> None:
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` modified +14/-4
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.patch` modified +19/-19; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/trtllm_moe.py` modified +17/-2; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/qsa_prims.py` modified +11/-7; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/dsa_prims.py` modified +3/-3; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/gdn_compat.py` modified +3/-3; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/flashinfer/sm90_moe.py` modified +3/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3407 - fix(runtime): release persistent buffers during memory-saver sleep

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3407
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `cff8263007cf`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 28 个文件，+889/-175，可读 patch 1713 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -812,6 +812,7 @@ def stop_before_model_setup(*args):; symbols: stop_before_model_setup，涉及 `stop_before_model_setup`；`python/tokenspeed/runtime/layers/attention/registry.py` modified +78/-72 (150 lines); hunks: -1052,38 +1052,39 @@ def _create_target_components(; -1128,36 +1129,37 @@ def _create_draft_components(; symbols: _create_target_components, _create_draft_components, _prepare_fixed_workspaces, create_attn_components，涉及 `_create_target_components, _create_draft_components, _prepare_fixed_workspaces`；`python/tokenspeed/runtime/execution/model_executor.py` modified +63/-49 (112 lines); hunks: -148,6 +148,7; -620,6 +621,9 @@ def __init__(; symbols: __init__, _compact_accepted_tree, _configure_for_pools, _build_graph_owners，涉及 `__init__, _compact_accepted_tree, _configure_for_pools`；`python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-2 (5 lines); hunks: -112,17 +112,18 @@ def _force_env(owner: str, key: str, value: str) -> None:; symbols: _force_env, _set_envs_and_config，涉及 `_force_env, _set_envs_and_config`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -812,6 +812,7 @@ def stop_before_model_setup(*args):; symbols: stop_before_model_setup
  - `python/tokenspeed/runtime/layers/attention/registry.py` modified +78/-72 (150 lines); hunks: -1052,38 +1052,39 @@ def _create_target_components(; -1128,36 +1129,37 @@ def _create_draft_components(; symbols: _create_target_components, _create_draft_components, _prepare_fixed_workspaces, create_attn_components
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +63/-49 (112 lines); hunks: -148,6 +148,7; -620,6 +621,9 @@ def __init__(; symbols: __init__, _compact_accepted_tree, _configure_for_pools, _build_graph_owners
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-2 (5 lines); hunks: -112,17 +112,18 @@ def _force_env(owner: str, key: str, value: str) -> None:; symbols: _force_env, _set_envs_and_config
  - `python/tokenspeed/runtime/distributed/cuda_stack.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: _driver, _set_stack, trim_cuda_stack, restore_cuda_stack
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -812,6 +812,7 @@ def stop_before_model_setup(*args):
+        enable_memory_saver=False,
diff -- python/tokenspeed/runtime/layers/attention/registry.py
@@ -1052,38 +1052,39 @@ def _create_target_components(
-    if linear_attention is not None:
-        backend = _create_hybrid_linear_attn_backend(
-            server_args,
-            model_config,
-            config,
-            pool=pool,
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -148,6 +148,7 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
@@ -620,6 +621,9 @@ def __init__(
+        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
+            enable=config.enable_memory_saver
+        )
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/registry.py` modified +78/-72; `python/tokenspeed/runtime/execution/model_executor.py` modified +63/-49; `python/tokenspeed/runtime/entrypoints/engine.py` modified +3/-2; `python/tokenspeed/runtime/distributed/cuda_stack.py` added +61/-0; `python/tokenspeed/runtime/utils/torch_memory_saver_adapter.py` modified +59/-0; `tokenspeed-engine/crates/ts-control/src/event_loop.rs` modified +39/-9
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3165 - perf(dsv41): keep shared Engram host tables in 2 MiB-page host-NUMA memory

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3165
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `a439df467540`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 12 个文件，+2005/-71，可读 patch 2586 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25 (317 lines); hunks: -1,3 +1,7; -33,10 +37,13; symbols: resolve_engram_host_layout, EngramHostAlloc, __post_init__, resolve_engram_host_alloc，涉及 `resolve_engram_host_layout, EngramHostAlloc, __post_init__`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -179,7 +179,9; -2009,6 +2011,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location，涉及 `__init__, get_model_config_for_expert_location`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1 (4 lines); hunks: -327,7 +327,9 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__，涉及 `__init__`；`test/runtime/test_deepseek_v41_engram.py` modified +812/-20 (832 lines); hunks: -24,27 +24,38; -54,6 +65,7; symbols: _mapping, _weights, reduce_local, __getitem__，涉及 `_mapping, _weights, reduce_local`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25 (317 lines); hunks: -1,3 +1,7; -33,10 +37,13; symbols: resolve_engram_host_layout, EngramHostAlloc, __post_init__, resolve_engram_host_alloc
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -179,7 +179,9; -2009,6 +2011,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1 (4 lines); hunks: -327,7 +327,9 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__
  - `test/runtime/test_deepseek_v41_engram.py` modified +812/-20 (832 lines); hunks: -24,27 +24,38; -54,6 +65,7; symbols: _mapping, _weights, reduce_local, __getitem__
  - `test/runtime/test_deepseek_v41_model.py` modified +39/-9 (48 lines); hunks: -579,7 +579,17 @@ def test_empty_decoder_rows_complete_hc_and_preserve_ep_par...; -664,7 +674,9 @@ def test_idle_model_calls_every_ep_layer_with_completed_empt...; symbols: test_empty_decoder_rows_complete_hc_and_preserve_ep_participation, test_idle_model_calls_every_ep_layer_with_completed_empty_state, test_cache_only_narrowing_handoff_has_no_pending_hc, test_attention_reduction_precedes_hc_join_unless_fusible
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -1,3 +1,7 @@
+# SPDX-License-Identifier: MIT AND Apache-2.0
+# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+#
@@ -33,10 +37,13 @@
-  Host tables stay in anonymous or shared host memory, one packed
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -179,7 +179,9 @@
+    EngramHostAlloc,
+    resolve_engram_host_alloc,
@@ -2009,6 +2011,7 @@ def __init__(
+        host_alloc: EngramHostAlloc | None,
@@ -2056,6 +2059,7 @@ def __init__(
+                host_alloc,
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -327,7 +327,9 @@ def __init__(self, config, mapping, quant_config, prefix):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +812/-20; `test/runtime/test_deepseek_v41_model.py` modified +39/-9
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3361 - fix(scheduler): identify slot state by request admission

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3361
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `21b0805bdd27`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 58 个文件，+1006/-311，可读 patch 3034 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-2 (5 lines); hunks: -407,12 +407,12 @@ def test_snapshot_restore_reseeds_engram_before_commit(buf...; -1200,6 +1200,7 @@ def execute(forward_op, sampling_params_list, **kwargs):; symbols: test_snapshot_restore_reseeds_engram_before_commit, execute，涉及 `test_snapshot_restore_reseeds_engram_before_commit, execute`；`python/tokenspeed/runtime/layers/attention/backends/base.py` modified +4/-4 (8 lines); hunks: -246,17 +246,17 @@ def slot_state_bytes(self) -> int:; symbols: slot_state_bytes, export_slot_state, import_slot_state, prepare_cache_batch，涉及 `slot_state_bytes, export_slot_state, import_slot_state`；`python/tokenspeed/runtime/execution/model_executor.py` modified +3/-2 (5 lines); hunks: -2592,6 +2592,7 @@ def execute_forward_op(; -2620,7 +2621,7 @@ def execute_forward_op(; symbols: execute_forward_op, settle，涉及 `execute_forward_op, settle`；`python/tokenspeed/runtime/sampling/backends/base.py` modified +35/-39 (74 lines); hunks: -22,6 +22,7; -190,7 +191,7 @@ class SamplingBackend(ABC):; symbols: SamplingBackend, __init__, maybe_broadcast, prepare_step，涉及 `SamplingBackend, __init__, maybe_broadcast`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-2 (5 lines); hunks: -407,12 +407,12 @@ def test_snapshot_restore_reseeds_engram_before_commit(buf...; -1200,6 +1200,7 @@ def execute(forward_op, sampling_params_list, **kwargs):; symbols: test_snapshot_restore_reseeds_engram_before_commit, execute
  - `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +4/-4 (8 lines); hunks: -246,17 +246,17 @@ def slot_state_bytes(self) -> int:; symbols: slot_state_bytes, export_slot_state, import_slot_state, prepare_cache_batch
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +3/-2 (5 lines); hunks: -2592,6 +2592,7 @@ def execute_forward_op(; -2620,7 +2621,7 @@ def execute_forward_op(; symbols: execute_forward_op, settle
  - `python/tokenspeed/runtime/sampling/backends/base.py` modified +35/-39 (74 lines); hunks: -22,6 +22,7; -190,7 +191,7 @@ class SamplingBackend(ABC):; symbols: SamplingBackend, __init__, maybe_broadcast, prepare_step
  - `tokenspeed-engine/crates/ts-control/src/output.rs` modified +36/-13 (49 lines); hunks: -502,7 +502,7 @@ pub struct OutputProcessor {; -775,10 +775,23 @@ impl OutputProcessor {
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -407,12 +407,12 @@ def test_snapshot_restore_reseeds_engram_before_commit(buffers, destination):
-    runtime.export_slot_state(source, image, None, request_id="a")
+    runtime.export_slot_state(source, image, None, admission_id=1)
-    runtime.import_slot_state(destination, image, None, request_id="a")
+    runtime.import_slot_state(destination, image, None, admission_id=1)
@@ -1200,6 +1200,7 @@ def execute(forward_op, sampling_params_list, **kwargs):
+        admission_ids=(1,),
diff -- python/tokenspeed/runtime/layers/attention/backends/base.py
@@ -246,17 +246,17 @@ def slot_state_bytes(self) -> int:
-        self, slot: int, out: torch.Tensor, stream, *, request_id: str
+        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
-        del request_id
+        del admission_id
-        self, slot: int, src: torch.Tensor, stream, *, request_id: str
+        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -2592,6 +2592,7 @@ def execute_forward_op(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-2
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +4/-4; `python/tokenspeed/runtime/execution/model_executor.py` modified +3/-2; `python/tokenspeed/runtime/sampling/backends/base.py` modified +35/-39; `tokenspeed-engine/crates/ts-control/src/output.rs` modified +36/-13; `python/tokenspeed/runtime/execution/runtime_states.py` modified +22/-21; `python/tokenspeed/runtime/execution/slot_state.py` modified +21/-18
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3184 - feat(k3.1): mxfp4 DSA index keys and a faster top-k on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3184
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`；关联提交 `38228940914d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 33 个文件，+1445/-244，可读 patch 3436 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +63/-19 (82 lines); hunks: -33,6 +33,7; -3700,7 +3701,7 @@ def index_k_layernorm_scatter(; symbols: index_k_layernorm_scatter, _index_k_layernorm_fp8_scatter_row，涉及 `index_k_layernorm_scatter, _index_k_layernorm_fp8_scatter_row`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-9 (29 lines); hunks: -2606,12 +2606,14 @@ def triton_dsv41_dspark_block(; -2685,18 +2687,27 @@ def quantize_index_queries(index_q, weights):; symbols: triton_dsv41_dspark_block, _pack_index_queries, quantize_index_queries, pack_index_queries，涉及 `triton_dsv41_dspark_block, _pack_index_queries, quantize_index_queries`；`tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +19/-0 (19 lines); hunks: -646,6 +646,25 @@ def test_index_pack_matches_independent_fp4_oracle(; symbols: test_index_pack_matches_independent_fp4_oracle, test_index_query_pack_reads_projection_column_slice, test_index_pack_large_inner_stride，涉及 `test_index_pack_matches_independent_fp4_oracle, test_index_query_pack_reads_projection_column_slice, test_index_pack_large_inner_stride`；`test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -945,6 +945,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +63/-19 (82 lines); hunks: -33,6 +33,7; -3700,7 +3701,7 @@ def index_k_layernorm_scatter(; symbols: index_k_layernorm_scatter, _index_k_layernorm_fp8_scatter_row
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-9 (29 lines); hunks: -2606,12 +2606,14 @@ def triton_dsv41_dspark_block(; -2685,18 +2687,27 @@ def quantize_index_queries(index_q, weights):; symbols: triton_dsv41_dspark_block, _pack_index_queries, quantize_index_queries, pack_index_queries
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +19/-0 (19 lines); hunks: -646,6 +646,25 @@ def test_index_pack_matches_independent_fp4_oracle(; symbols: test_index_pack_matches_independent_fp4_oracle, test_index_query_pack_reads_projection_column_slice, test_index_pack_large_inner_stride
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -945,6 +945,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/triton.py` modified +1/-0 (1 lines); hunks: -1276,6 +1276,7 @@ def triton_dsa_merge_candidates(; symbols: triton_dsa_merge_candidates, triton_dsa_sharded_index_candidates
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py
@@ -33,6 +33,7 @@
+from tokenspeed_kernel.ops.attention.dsv41.triton import _mxfp4_index_rows, _ue8m0_word
@@ -3700,7 +3701,7 @@ def index_k_layernorm_scatter(
-    scale_buf_ptr,  # float32 flat view of the same storage
+    scale_buf_ptr,  # float32 (int32 for MXFP4) flat view of the same storage
@@ -3709,7 +3710,7 @@ def _index_k_layernorm_fp8_scatter_row(
-    scale_base_off,  # float32 offset of a page's scales ((ps*hd)//4)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -2606,12 +2606,14 @@ def triton_dsv41_dspark_block(
-@triton.jit(do_not_specialize=["X0", "X1"])
-def _pack_index_queries(X, V, S, X0, X1):
+@triton.jit(do_not_specialize=["X0", "X1", "X2"])
+def _pack_index_queries(X, V, S, X0, X1, X2, HEADS: tl.constexpr):
-    x = tl.load(X + row * X0 + d.to(tl.int64) * X1).to(tl.float32)
+    x = tl.load(X + (row // HEADS) * X0 + (row % HEADS) * X1 + d.to(tl.int64) * X2).to(
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py
@@ -646,6 +646,25 @@ def test_index_pack_matches_independent_fp4_oracle(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +63/-19; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +20/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/triton.py` modified +1/-0
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py` modified +19/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41_index_scan.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3455 - fix(kernel): break Hopper KV cache import cycle

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3455
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `6d7d29b918d1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+148/-60，可读 patch 235 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +7/-59 (66 lines); hunks: -24,6 +24,13; -78,65 +85,6 @@ def _paged_format(cache, role):; symbols: _paged_format, _e2m1_encode, _e2m1_decode, _ue8m0_exponent，涉及 `_paged_format, _e2m1_encode, _e2m1_decode`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +4/-1 (5 lines); hunks: -33,7 +33,10。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +7/-59 (66 lines); hunks: -24,6 +24,13; -78,65 +85,6 @@ def _paged_format(cache, role):; symbols: _paged_format, _e2m1_encode, _e2m1_decode, _ue8m0_exponent
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +4/-1 (5 lines); hunks: -33,7 +33,10
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -24,6 +24,13 @@
+from tokenspeed_kernel.ops.quantization._triton_mxfp4 import (
+    _e2m1_decode,
+    _e2m1_encode,
+    _mxfp4_index_rows,
+    _ue8m0_exponent,
+    _ue8m0_word,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py
@@ -33,7 +33,10 @@
-from tokenspeed_kernel.ops.attention.dsv41.triton import _mxfp4_index_rows, _ue8m0_word
+from tokenspeed_kernel.ops.quantization._triton_mxfp4 import (
+    _mxfp4_index_rows,
+    _ue8m0_word,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +7/-59; `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3452 - build(deps): upgrade tokenspeed-deepgemm to 2.8.2

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3452
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；关联提交 `87136a24f95f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 35 个文件，+714/-321，可读 patch 2339 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +86/-14 (100 lines); hunks: -2,6 +2,7; -33,6 +34,7; symbols: _row_invariant_topk, _widen_logits_rows, _resolve_prefill_tile_max_seqlen_k, _grown_constant，涉及 `_row_invariant_topk, _widen_logits_rows, _resolve_prefill_tile_max_seqlen_k`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +19/-29 (48 lines); hunks: -83,7 +83,6 @@ def _warmup_fp8_fp4_mqa_logits(; -124,34 +123,25 @@ def _warmup_fp8_fp4_paged_mqa_logits(; symbols: _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits，涉及 `_warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +16/-16 (32 lines); hunks: -160,8 +160,13 @@ def _paged_scores(; -194,7 +199,6 @@ def _paged_scores(; symbols: _paged_scores, _dense_scores, _warmup_hopper_indexer, _hopper_dense_scores，涉及 `_paged_scores, _dense_scores, _warmup_hopper_indexer`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +8/-6 (14 lines); hunks: -428,8 +428,10 @@ def test_full_score_bf16_producer_masking_and_selection(pag...; -441,8 +443,8 @@ def test_full_score_bf16_producer_masking_and_selection(page...; symbols: test_full_score_bf16_producer_masking_and_selection, run，涉及 `test_full_score_bf16_producer_masking_and_selection, run`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +86/-14 (100 lines); hunks: -2,6 +2,7; -33,6 +34,7; symbols: _row_invariant_topk, _widen_logits_rows, _resolve_prefill_tile_max_seqlen_k, _grown_constant
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +19/-29 (48 lines); hunks: -83,7 +83,6 @@ def _warmup_fp8_fp4_mqa_logits(; -124,34 +123,25 @@ def _warmup_fp8_fp4_paged_mqa_logits(; symbols: _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +16/-16 (32 lines); hunks: -160,8 +160,13 @@ def _paged_scores(; -194,7 +199,6 @@ def _paged_scores(; symbols: _paged_scores, _dense_scores, _warmup_hopper_indexer, _hopper_dense_scores
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +8/-6 (14 lines); hunks: -428,8 +428,10 @@ def test_full_score_bf16_producer_masking_and_selection(pag...; -441,8 +443,8 @@ def test_full_score_bf16_producer_masking_and_selection(page...; symbols: test_full_score_bf16_producer_masking_and_selection, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +2/-1 (3 lines); hunks: -26,6 +26,7; -51,7 +52,7 @@ def _kpool_cache_views(; symbols: _kpool_cache_views
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py
@@ -2,6 +2,7 @@
+from collections.abc import Callable
@@ -33,6 +34,7 @@
+from tokenspeed_kernel.ops.kvcache.index_k_scale import UNIT_UE8M0_X4
@@ -104,7 +106,7 @@ def _row_invariant_topk(
-    DeepGEMM's ``fp8_mqa_logits`` family allocates ``[rows, aligned_cols]``
+    DeepGEMM's ``fp8_fp4_mqa_logits`` family allocates ``[rows, aligned_cols]``
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py
@@ -83,7 +83,6 @@ def _warmup_fp8_fp4_mqa_logits(
-            clean_logits=False,
@@ -124,34 +123,25 @@ def _warmup_fp8_fp4_paged_mqa_logits(
-        # capture. Queries in a group share one physical history table. The
-        # group density is only a sample: DeepGEMM's optional ``indices``
-        # argument enters the host metadata builder, so a grouped call proves
-        # the installed build supports it and fails at startup instead of on
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -160,8 +160,13 @@ def _paged_scores(
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/deep_gemm.py` modified +86/-14; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +19/-29; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +16/-16; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/kpool/deep_gemm.py` modified +2/-1
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +8/-6
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3386 - fix(dsv41): reduce prefill indexer workspace on Hopper

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3386
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 6 个文件；关联提交 `9b4014e76d78`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+116/-16，可读 patch 239 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3 (12 lines); hunks: -299,7 +299,10 @@ def workspace_bytes(self) -> int:; -310,6 +313,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes，涉及 `workspace_bytes`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0 (7 lines); hunks: -2946,6 +2946,13 @@ def _merge_index_windows(self, windows, ratio, reindex):; symbols: _merge_index_windows，涉及 `_merge_index_windows`；`test/runtime/test_deepseek_v41_cache.py` modified +67/-5 (72 lines); hunks: -985,7 +985,13 @@ def test_gpu_backend_decode_capture_replay_and_above_ladder...; -1059,7 +1065,7 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored，涉及 `test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +22/-7 (29 lines); hunks: -641,6 +641,27 @@ def index_score(; -745,9 +766,7 @@ def index_topk(; symbols: index_score, prefill_indexer_batching_supported, index_topk，涉及 `index_score, prefill_indexer_batching_supported, index_topk`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3 (12 lines); hunks: -299,7 +299,10 @@ def workspace_bytes(self) -> int:; -310,6 +313,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0 (7 lines); hunks: -2946,6 +2946,13 @@ def _merge_index_windows(self, windows, ratio, reindex):; symbols: _merge_index_windows
  - `test/runtime/test_deepseek_v41_cache.py` modified +67/-5 (72 lines); hunks: -985,7 +985,13 @@ def test_gpu_backend_decode_capture_replay_and_above_ladder...; -1059,7 +1065,7 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +22/-7 (29 lines); hunks: -641,6 +641,27 @@ def index_score(; -745,9 +766,7 @@ def index_topk(; symbols: index_score, prefill_indexer_batching_supported, index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +6/-0 (6 lines); hunks: -46,3 +46,9 @@ scores may select different valid boundary ties from an FP32-s...
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -299,7 +299,10 @@ def workspace_bytes(self) -> int:
-        from tokenspeed_kernel.ops.attention.dsv41 import index_logit_rows
+        from tokenspeed_kernel.ops.attention.dsv41 import (
+            index_logit_rows,
+            prefill_indexer_batching_supported,
+        )
@@ -310,6 +313,7 @@ def workspace_bytes(self) -> int:
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2946,6 +2946,13 @@ def _merge_index_windows(self, windows, ratio, reindex):
+        # Hopper and portable scorers tile each request internally; merging
+        # histories would turn their broadcast dense tables into paged tables.
+        if not dsv41.prefill_indexer_batching_supported(
+            self.spec.row_layout().index_row_bytes
+        ):
+            return windows
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -985,7 +985,13 @@ def test_gpu_backend_decode_capture_replay_and_above_ladder(shared_pool, verify_
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +22/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +6/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +67/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3216 - perf(dsv41): add adaptive DSpark verification

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3216
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` 等 14 个文件；关联提交 `47daf2b3addb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+6041/-147，可读 patch 7140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41 (141 lines); hunks: -129,6 +129,9; -2116,9 +2119,12 @@ def forward(; symbols: forward, _forward_ffn, _ced_decoder_start, _exchange_decoder_counts，涉及 `forward, _forward_ffn, _ced_decoder_start`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4 (55 lines); hunks: -442,13 +442,22 @@ def write_context_kv(self, captured_hidden_states, positio...; -489,9 +498,47 @@ def forward_backbone(; symbols: write_context_kv, forward_backbone, confidence_logits, DeepseekV41ForCausalLMDSpark，涉及 `write_context_kv, forward_backbone, confidence_logits`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12 (38 lines); hunks: -373,7 +373,7 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; -447,7 +447,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, _decode_view，涉及 `__init__, _publish_cache_pool, init_cuda_graph_state`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6 (842 lines); hunks: -32,13 +32,36; -52,6 +75,7; symbols: _VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark, __init__，涉及 `_VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41 (141 lines); hunks: -129,6 +129,9; -2116,9 +2119,12 @@ def forward(; symbols: forward, _forward_ffn, _ced_decoder_start, _exchange_decoder_counts
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4 (55 lines); hunks: -442,13 +442,22 @@ def write_context_kv(self, captured_hidden_states, positio...; -489,9 +498,47 @@ def forward_backbone(; symbols: write_context_kv, forward_backbone, confidence_logits, DeepseekV41ForCausalLMDSpark
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12 (38 lines); hunks: -373,7 +373,7 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; -447,7 +447,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, _decode_view
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6 (842 lines); hunks: -32,13 +32,36; -52,6 +75,7; symbols: _VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark, __init__
  - `test/runtime/test_deepseek_v41_dspark.py` modified +730/-9 (739 lines); hunks: -45,6 +45,7; -150,6 +151,7 @@ def forward(; symbols: forward, test_draft_forward_graph_and_context_seeding, _assert_drafts_follow_their_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -129,6 +129,9 @@
+from tokenspeed.runtime.distributed.process_group_manager import (
+    process_group_manager as pg_manager,
+)
@@ -2116,9 +2119,12 @@ def forward(
-            if (rows.query_shard is None and self.ffn.owns_ep_communication) or (
-                rows.query_shard is not None and rows.query_shard.total_rows
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -442,13 +442,22 @@ def write_context_kv(self, captured_hidden_states, positions, slots, cache_pool)
-        self, bonus_token_ids, start_pos, history_slots, cache_pool, ctx
+        self,
+        bonus_token_ids,
+        start_pos,
+        history_slots,
+        cache_pool,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -373,7 +373,7 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +192/-16
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +730/-9; `tokenspeed-kernel/test/test_dsv41_verify_layout.py` added +417/-0; `test/runtime/test_deepseek_v41_packed_attention.py` added +300/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`, `tokenspeed-kernel/test/test_dsv41_verify_layout.py`, `test/runtime/test_deepseek_v41_packed_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3492 - fix(dsv41): guard ordinary DP/EP layouts and add collective CI coverage

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3492
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `8ae01e408188`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+879/-13，可读 patch 994 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3 (11 lines); hunks: -47,8 +47,9; -2501,6 +2502,10 @@ def __init__(; symbols: __init__, encoder_forward, decoder_collective_counts，涉及 `__init__, encoder_forward, decoder_collective_counts`；`test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _GlooCommTransport, __init__, token_all_gather, token_reduce_scatter，涉及 `_GlooCommTransport, __init__, token_all_gather`；`test/runtime/test_deepseek_v41_model.py` modified +286/-10 (296 lines); hunks: -256,6 +256,8 @@ def __init__(self, config, mapping, quant_config, layer_inde...; -573,14 +575,27 @@ def test_decoder_layer_requires_explicit_forward_mode():; symbols: __init__, forward, test_decoder_layer_requires_explicit_forward_mode, test_empty_decoder_rows_complete_hc_and_preserve_ep_participation，涉及 `__init__, forward, test_decoder_layer_requires_explicit_forward_mode`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3 (11 lines); hunks: -47,8 +47,9; -2501,6 +2502,10 @@ def __init__(; symbols: __init__, encoder_forward, decoder_collective_counts
  - `test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _GlooCommTransport, __init__, token_all_gather, token_reduce_scatter
  - `test/runtime/test_deepseek_v41_model.py` modified +286/-10 (296 lines); hunks: -256,6 +256,8 @@ def __init__(self, config, mapping, quant_config, layer_inde...; -573,14 +575,27 @@ def test_decoder_layer_requires_explicit_forward_mode():; symbols: __init__, forward, test_decoder_layer_requires_explicit_forward_mode, test_empty_decoder_rows_complete_hc_and_preserve_ep_participation
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -47,8 +47,9 @@
-Attention and MoE TPxEP widths match, or fused EP keeps attention/dense/MoE
-TP1 rows local. Its dispatch exchanges actual counts after CED narrowing.
+Attention and MoE TPxEP widths match, or attention/dense/MoE use TP1.
+Fused EP keeps rows local and exchanges actual counts after CED narrowing.
+Ordinary attention DP/EP requires attention/dense/MoE TP1 and eager prefill.
@@ -2501,6 +2502,10 @@ def __init__(
diff -- test/runtime/test_deepseek_v41_dp_collectives.py
@@ -0,0 +1,564 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_deepseek_v41_model.py
@@ -256,6 +256,8 @@ def __init__(self, config, mapping, quant_config, layer_index, prefix, aux_strea
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3
  - tests: `test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0; `test/runtime/test_deepseek_v41_model.py` modified +286/-10
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3362 - feat(pd): decode-extra-slots

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3362
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`；关联提交 `34eaef6da1e7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 181 个文件，+2329/-170，可读 patch 5368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_cache.py` modified +12/-2 (14 lines); hunks: -123,6 +123,7 @@ def _config(device):; -198,6 +199,7 @@ def _verify_backend(device, max_bs, verify_width):; symbols: _config, _verify_backend, test_workspace_reserves_full_paged_decode_scores, test_workspace_reserves_windowless_paged_prefill_scores，涉及 `_config, _verify_backend, test_workspace_reserves_full_paged_decode_scores`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits，涉及 `setup_for_layers, scheduler_limits`；`python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs，涉及 `AttnConfig, __post_init__, model_wide_kwargs`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options，涉及 `workspace_bytes, pool_options`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_cache.py` modified +12/-2 (14 lines); hunks: -123,6 +123,7 @@ def _config(device):; -198,6 +199,7 @@ def _verify_backend(device, max_bs, verify_width):; symbols: _config, _verify_backend, test_workspace_reserves_full_paged_decode_scores, test_workspace_reserves_windowless_paged_prefill_scores
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits
  - `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2 (6 lines); hunks: -145,7 +145,8 @@ class SchedulerLimits:; -177,7 +178,8 @@ def capacity_model(; symbols: SchedulerLimits, capacity_model
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -123,6 +123,7 @@ def _config(device):
+        max_resident_requests=2,
@@ -198,6 +199,7 @@ def _verify_backend(device, max_bs, verify_width):
+        max_resident_requests=max_bs,
@@ -1098,6 +1100,7 @@ def test_workspace_reserves_full_paged_decode_scores(chunk, overlap_depth):
+        max_resident_requests=max_bs,
@@ -1114,7 +1117,9 @@ def test_workspace_reserves_full_paged_decode_scores(chunk, overlap_depth):
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py
@@ -178,8 +178,12 @@ def setup_for_layers(
-                request_slots=RequestSlotLayout(self.attn_config.max_bs).capacity,
-                device_rows=RequestSlotLayout(self.attn_config.max_bs).capacity
+                request_slots=RequestSlotLayout(
+                    self.attn_config.max_resident_requests
+                ).capacity,
+                device_rows=RequestSlotLayout(
diff -- python/tokenspeed/runtime/layers/attention/configs/base.py
@@ -204,6 +204,8 @@ class AttnConfig:
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +12/-2
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/inkling.py` modified +2/-2; `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3508 - fix(dsv41): keep the native indexer on every Blackwell part

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3508
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`；关联提交 `328277ea1cbe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+4/-8，可读 patch 40 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5 (6 lines); hunks: -97,11 +97,7; symbols: is_native_indexer_available，涉及 `is_native_indexer_available`；`test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines); hunks: -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):; symbols: test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture，涉及 `test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1 (2 lines); hunks: -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets...；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1 (2 lines); hunks: -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int)...; symbols: prefill_indexer_batching_supported，涉及 `prefill_indexer_batching_supported`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5 (6 lines); hunks: -97,11 +97,7; symbols: is_native_indexer_available
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines); hunks: -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):; symbols: test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1 (2 lines); hunks: -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets...
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1 (2 lines); hunks: -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int)...; symbols: prefill_indexer_batching_supported
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -97,11 +97,7 @@
-    return (
-        platform.is_blackwell
-        and platform.arch_version.minor <= 3
-        and has_optional_package("deep_gemm")
-    )
+    return platform.is_blackwell and has_optional_package("deep_gemm")
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):
-    [(9, 0, False), (10, 0, True), (10, 3, True), (10, 7, False), (12, 0, False)],
+    [(9, 0, False), (10, 0, True), (10, 3, True), (10, 7, True), (12, 0, False)],
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md
@@ -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets against the
-Prefill request-history batching is enabled only for the native SM100–SM103
+Prefill request-history batching is enabled only for the native Blackwell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py
@@ -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int) -> bool:
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3504 - perf(dsv41): exact decode indexer fast paths

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3504
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py` 等 15 个文件；关联提交 `377b78287924`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+3545/-207，可读 patch 4316 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14 (251 lines); hunks: -387,6 +387,13 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -460,6 +467,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, refresh_decode_metadata，涉及 `__init__, _publish_cache_pool, init_cuda_graph_state`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0 (70 lines); hunks: -1691,6 +1691,26 @@ def forward(; -2662,6 +2682,17 @@ def forward(; symbols: forward, _index_geometry_branch, _run_layer，涉及 `forward, _index_geometry_branch, _run_layer`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +958/-1 (959 lines); hunks: -94,7 +94,7 @@ def test_public_argument_defaults():; -1835,3 +1835,960 @@ def test_indexer_rope_weight_dispatch_graph_replay(devic...; symbols: test_public_argument_defaults, test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference, _mask_table_pages_reference，涉及 `test_public_argument_defaults, test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference`；`test/runtime/test_deepseek_v41_cache.py` modified +732/-3 (735 lines); hunks: -255,6 +255,174 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -713,7 +881,7 @@ def test_decoder_view_keeps_compute_rows_and_selects_only_va...; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write, scatter，涉及 `test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14 (251 lines); hunks: -387,6 +387,13 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -460,6 +467,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, refresh_decode_metadata
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0 (70 lines); hunks: -1691,6 +1691,26 @@ def forward(; -2662,6 +2682,17 @@ def forward(; symbols: forward, _index_geometry_branch, _run_layer
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +958/-1 (959 lines); hunks: -94,7 +94,7 @@ def test_public_argument_defaults():; -1835,3 +1835,960 @@ def test_indexer_rope_weight_dispatch_graph_replay(devic...; symbols: test_public_argument_defaults, test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference, _mask_table_pages_reference
  - `test/runtime/test_deepseek_v41_cache.py` modified +732/-3 (735 lines); hunks: -255,6 +255,174 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -713,7 +881,7 @@ def test_decoder_view_keeps_compute_rows_and_selects_only_va...; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write, scatter
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +355/-2 (357 lines); hunks: -45,13 +45,17; -371,7 +375,7 @@ def test_reindex_unaligned_pages_keep_candidate_filtering(mo...; symbols: test_reindex_unaligned_pages_keep_candidate_filtering, forbid_sparse, run, test_mask_invalid_table_pages_matches_the_cleaned_copy
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -387,6 +387,13 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
+        # Decode SWA rows a layer wrote before its forward_v41
+        # (write_decode_swa), keyed like _prepared_selections: positions and
+        # requests pin the ids in the key, and forward_v41 checks it attends
+        # the rows written.
+        self._prepared_swa_writes: dict[
+            tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1691,6 +1691,26 @@ def forward(
+            if (
+                mode.is_decode()
+                and self.is_index_source
+                and rows.keep_rows is None
+                and query_gather is None
+            ):
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -94,7 +94,7 @@ def test_public_argument_defaults():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +271/-78; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +321/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +201/-43
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +958/-1; `test/runtime/test_deepseek_v41_cache.py` modified +732/-3; `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +355/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3479 - feat(dspark): support sampled adaptive verification

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3479
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_packed_attention.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 6 个文件；关联提交 `0350392a4de7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+4061/-489，可读 patch 5506 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +476/-49 (525 lines); hunks: -20,21 +20,23; -81,6 +83,7; symbols: _VerifyBudgetBuffers, DeepseekV41DSpark, __init__，涉及 `_VerifyBudgetBuffers, DeepseekV41DSpark, __init__`；`test/runtime/test_deepseek_v41_dspark.py` modified +142/-25 (167 lines); hunks: -42,6 +42,7; -143,6 +144,7 @@ def forward(; symbols: forward, _registered_here, test_draft_forward_graph_and_context_seeding，涉及 `forward, _registered_here, test_draft_forward_graph_and_context_seeding`；`test/runtime/test_deepseek_v41_packed_attention.py` modified +97/-0 (97 lines); hunks: -298,3 +298,100 @@ def run():; symbols: run, test_startup_profile_restores_real_decode_metadata, test_startup_profile_replays_the_requested_graph_capacity，涉及 `run, test_startup_profile_restores_real_decode_metadata, test_startup_profile_replays_the_requested_graph_capacity`；`docs/guides/dsv41-adaptive-dspark.md` modified +67/-8 (75 lines); hunks: -19,10 +19,47 @@ that a shorter graph will be selected.; -34,12 +71,21 @@ weight reload invalidates the costs.。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +476/-49 (525 lines); hunks: -20,21 +20,23; -81,6 +83,7; symbols: _VerifyBudgetBuffers, DeepseekV41DSpark, __init__
  - `test/runtime/test_deepseek_v41_dspark.py` modified +142/-25 (167 lines); hunks: -42,6 +42,7; -143,6 +144,7 @@ def forward(; symbols: forward, _registered_here, test_draft_forward_graph_and_context_seeding
  - `test/runtime/test_deepseek_v41_packed_attention.py` modified +97/-0 (97 lines); hunks: -298,3 +298,100 @@ def run():; symbols: run, test_startup_profile_restores_real_decode_metadata, test_startup_profile_replays_the_requested_graph_capacity
  - `docs/guides/dsv41-adaptive-dspark.md` modified +67/-8 (75 lines); hunks: -19,10 +19,47 @@ that a shorter graph will be selected.; -34,12 +71,21 @@ weight reload invalidates the costs.
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +14/-10 (24 lines); hunks: -61,7 +61,10; -1967,15 +1970,15 @@ def verify_layout(; symbols: verify_layout
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -20,21 +20,23 @@
-Every stage's context window is a field of the target's SWA cache group, so
-the drafter holds no per-request state: rows are written at the target's SWA
+Every stage's context window is a field of the target's SWA cache group:
+rows are written at the target's SWA
-transfer and L2 therefore carry the draft state with the KV.
+transfer and L2 therefore carry the draft context with the KV. Sampled proposal
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -42,6 +42,7 @@
+from tokenspeed_kernel.platform import current_platform
@@ -143,6 +144,7 @@ def forward(
+    target.model.mapping = _mapping(0, 1, 1)
@@ -151,7 +153,6 @@ def forward(
-    target.model.mapping = _mapping(0, 1, 1)
@@ -588,7 +589,21 @@ def _registered_here(name: str) -> bool:
diff -- test/runtime/test_deepseek_v41_packed_attention.py
@@ -298,3 +298,100 @@ def run():
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +476/-49; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +14/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/_cute_dsl/__init__.py` added +21/-0
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +142/-25; `test/runtime/test_deepseek_v41_packed_attention.py` modified +97/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +2/-0
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +67/-8
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_packed_attention.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3516 - feat(dspark): select decode graphs per attention-DP rank

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3516
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_packed_attention.py` 等 6 个文件；关联提交 `a887ffbc4c48`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+916/-63，可读 patch 1606 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +59/-18 (77 lines); hunks: -114,6 +114,7 @@ class _PendingVerifyFeedback:; -233,6 +234,28 @@ def __init__(; symbols: _PendingVerifyFeedback, DeepseekV41DSpark, __init__, slot_state_rows，涉及 `_PendingVerifyFeedback, DeepseekV41DSpark, __init__`；`docs/guides/dsv41-adaptive-dspark.md` modified +39/-12 (51 lines); hunks: -12,10 +12,11 @@ Add these options to a supported DeepSeek V4.1 DSpark deploy...; -66,15 +67,37 @@ verification. Mixed prefill/decode steps retain the existing...；`test/runtime/test_deepseek_v41_dspark.py` modified +31/-1 (32 lines); hunks: -1384,8 +1384,12 @@ def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monke...; -1425,6 +1429,27 @@ def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monke...; symbols: test_tp1_ep2_draft_checkpoint_and_idle_schedule, test_v41_confidence_uses_predecessor_embeddings_and_fp32, test_adaptive_v41_launch_contract, test_verify_graph_token_capacity，涉及 `test_tp1_ep2_draft_checkpoint_and_idle_schedule, test_v41_confidence_uses_predecessor_embeddings_and_fp32, test_adaptive_v41_launch_contract`；`test/ci/ut/ut-dsv41-dp-local-graphs.yaml` added +28/-0 (28 lines); hunks: -0,0 +1,28。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +59/-18 (77 lines); hunks: -114,6 +114,7 @@ class _PendingVerifyFeedback:; -233,6 +234,28 @@ def __init__(; symbols: _PendingVerifyFeedback, DeepseekV41DSpark, __init__, slot_state_rows
  - `docs/guides/dsv41-adaptive-dspark.md` modified +39/-12 (51 lines); hunks: -12,10 +12,11 @@ Add these options to a supported DeepSeek V4.1 DSpark deploy...; -66,15 +67,37 @@ verification. Mixed prefill/decode steps retain the existing...
  - `test/runtime/test_deepseek_v41_dspark.py` modified +31/-1 (32 lines); hunks: -1384,8 +1384,12 @@ def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monke...; -1425,6 +1429,27 @@ def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monke...; symbols: test_tp1_ep2_draft_checkpoint_and_idle_schedule, test_v41_confidence_uses_predecessor_embeddings_and_fp32, test_adaptive_v41_launch_contract, test_verify_graph_token_capacity
  - `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` added +28/-0 (28 lines); hunks: -0,0 +1,28
  - `test/runtime/test_deepseek_v4_config.py` modified +5/-0 (5 lines); hunks: -798,6 +798,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; -837,6 +838,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: refresh_decode_metadata
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -114,6 +114,7 @@ class _PendingVerifyFeedback:
+    supports_dp_local_graph: bool = True
@@ -233,6 +234,28 @@ def __init__(
+    def configure_decode_graph_scope(self, *, local: bool) -> None:
+        if local:
+            from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
+            if self.target_model is None:
diff -- docs/guides/dsv41-adaptive-dspark.md
@@ -12,10 +12,11 @@ Add these options to a supported DeepSeek V4.1 DSpark deployment:
-The threshold is the largest actual local batch among attention ranks, not client
-concurrency. For balanced DP8, C32 gives local BS4. For TP8 with DP1, C32 gives
-local BS32. Reaching the threshold permits adaptation but does not guarantee
-that a shorter graph will be selected.
+With shared graph capacities, the threshold is the largest actual local batch
+among attention ranks, not client concurrency. With DP-local graphs, each rank
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1384,8 +1384,12 @@ def test_tp1_ep2_draft_checkpoint_and_idle_schedule(monkeypatch, rank, mode):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +59/-18
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +39/-12
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +31/-1; `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` added +28/-0; `test/runtime/test_deepseek_v4_config.py` modified +5/-0; `test/runtime/test_deepseek_v41_packed_attention.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`, `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_packed_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3539 - feat(dspark): support grammar and logprobs in adaptive verify

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3539
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `e43d3bf6a2bb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 13 个文件，+547/-38，可读 patch 854 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +66/-3 (69 lines); hunks: -78,7 +78,7; -1691,6 +1691,22 @@ def packed_step():; symbols: packed_step, test_packed_grammar_mask_gather_uses_published_verify_rows, test_adaptive_v41_launch_contract, _adaptive_dp_local_cli，涉及 `packed_step, test_packed_grammar_mask_gather_uses_published_verify_rows, test_adaptive_v41_launch_contract`；`docs/guides/dsv41-adaptive-dspark.md` modified +18/-1 (19 lines); hunks: -34,7 +34,7 @@ the CuTe DSL probability sampler and DeepInfer-style chain rej...; -55,6 +55,14 @@ existing FlashInfer temperature and sequential top-k/top-p re...；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +8/-0 (8 lines); hunks: -312,6 +312,14 @@ def verify_candidates(self) -> torch.Tensor:; symbols: verify_candidates, pack_grammar_vocab_mask, decode_graph_query_capacities，涉及 `verify_candidates, pack_grammar_vocab_mask, decode_graph_query_capacities`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +66/-3 (69 lines); hunks: -78,7 +78,7; -1691,6 +1691,22 @@ def packed_step():; symbols: packed_step, test_packed_grammar_mask_gather_uses_published_verify_rows, test_adaptive_v41_launch_contract, _adaptive_dp_local_cli
  - `docs/guides/dsv41-adaptive-dspark.md` modified +18/-1 (19 lines); hunks: -34,7 +34,7 @@ the CuTe DSL probability sampler and DeepInfer-style chain rej...; -55,6 +55,14 @@ existing FlashInfer temperature and sequential top-k/top-p re...
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +8/-0 (8 lines); hunks: -312,6 +312,14 @@ def verify_candidates(self) -> torch.Tensor:; symbols: verify_candidates, pack_grammar_vocab_mask, decode_graph_query_capacities
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -78,7 +78,7 @@
-from tokenspeed.runtime.utils.server_args import ServerArgs
+from tokenspeed.runtime.utils.server_args import ServerArgs, prepare_server_args
@@ -1691,6 +1691,22 @@ def packed_step():
+def test_packed_grammar_mask_gather_uses_published_verify_rows():
+    drafter = object.__new__(DeepseekV41DSpark)
+    drafter.device = torch.device("cpu")
diff -- docs/guides/dsv41-adaptive-dspark.md
@@ -34,7 +34,7 @@ the CuTe DSL probability sampler and DeepInfer-style chain rejection:
+--sampling-stream per-request --disable-prefill-graph
@@ -55,6 +55,14 @@ existing FlashInfer temperature and sequential top-k/top-p renormalization.
+Both greedy and sampled adaptive verification support
+`--grammar-backend xgrammar` and `--enable-output-logprobs`, including
+attention DP with DP-local CUDA graphs. The grammar mask is applied before
+target argmax or probability filtering; ordinary prefill sampling applies the
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -312,6 +312,14 @@ def verify_candidates(self) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +66/-3
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +18/-1
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3630 - test(runtime): give synthetic cache fixtures the memory saver adapter

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3630
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `dbba1c70e95c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+23/-2，可读 patch 123 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +6/-0 (6 lines); hunks: -69,6 +69,7; -798,6 +799,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: _fake_pool, refresh_decode_metadata，涉及 `_fake_pool, refresh_decode_metadata`；`test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -62,6 +62,7; -993,6 +994,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +6/-0 (6 lines); hunks: -69,6 +69,7; -798,6 +799,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: _fake_pool, refresh_decode_metadata
  - `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -62,6 +62,7; -993,6 +994,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -69,6 +69,7 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
@@ -798,6 +799,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
@@ -838,6 +840,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
@@ -890,6 +893,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -62,6 +62,7 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
@@ -993,6 +994,7 @@ def forward(ctx, input_ids, positions, **kwargs):
+    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +6/-0; `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3626 - feat(dwdp): share MXFP4 SiTU expert weights across prefill ranks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3626
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `c24bc5545f49`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 9 个文件，+156/-54，可读 patch 375 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines); hunks: -69,6 +69,7; -894,6 +895,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: _fake_pool, refresh_decode_metadata，涉及 `_fake_pool, refresh_decode_metadata`；`test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -62,6 +62,7; -997,6 +998,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/layers/moe/expert.py` modified +2/-2 (4 lines); hunks: -616,12 +616,12 @@ def __init__(; symbols: __init__，涉及 `__init__`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer.py` modified +26/-1 (27 lines); hunks: -2217,7 +2217,32 @@ def _flashinfer_trtllm_mxfp4_moe_weights(; symbols: _flashinfer_trtllm_mxfp4_moe_weights, flashinfer_trtllm_mxfp4_moe_weights，涉及 `_flashinfer_trtllm_mxfp4_moe_weights, flashinfer_trtllm_mxfp4_moe_weights`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +3/-0 (3 lines); hunks: -69,6 +69,7; -894,6 +895,7 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: _fake_pool, refresh_decode_metadata
  - `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -62,6 +62,7; -997,6 +998,7 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `python/tokenspeed/runtime/layers/moe/expert.py` modified +2/-2 (4 lines); hunks: -616,12 +616,12 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer.py` modified +26/-1 (27 lines); hunks: -2217,7 +2217,32 @@ def _flashinfer_trtllm_mxfp4_moe_weights(; symbols: _flashinfer_trtllm_mxfp4_moe_weights, flashinfer_trtllm_mxfp4_moe_weights
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -69,6 +69,7 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
@@ -894,6 +895,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
@@ -953,6 +955,7 @@ def refresh_decode_metadata(self, *args, **kwargs):
+        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -62,6 +62,7 @@
+from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
@@ -997,6 +998,7 @@ def forward(ctx, input_ids, positions, **kwargs):
+    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
diff -- python/tokenspeed/runtime/layers/moe/expert.py
@@ -616,12 +616,12 @@ def __init__(
-                self._quant_kind == "nvfp4"
+                self._quant_kind in ("nvfp4", "mxfp4")
-                    "Peer weights currently require FlashInfer TRTLLM NVFP4 SiTU"
+                    "Peer weights currently require FlashInfer TRTLLM NVFP4 or MXFP4 SiTU"
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +3/-0; `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/layers/moe/expert.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer.py` modified +26/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3575 - feat(qwen4-exp): use per-tensor FP8 for online PLE quantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3575
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`；关联提交 `697e842eb123`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+335/-295，可读 patch 975 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-3 (8 lines); hunks: -178,7 +178,10; -3267,8 +3270,7 @@ def resolve_model(self, config, mapping, quant_config, pre...; symbols: resolve_model, bind_checkpoint_dir, checkpoint_weight_name_filter，涉及 `resolve_model, bind_checkpoint_dir, checkpoint_weight_name_filter`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-3 (8 lines); hunks: -178,7 +178,10; -3267,8 +3270,7 @@ def resolve_model(self, config, mapping, quant_config, pre...; symbols: resolve_model, bind_checkpoint_dir, checkpoint_weight_name_filter
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -178,7 +178,10 @@
-from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
+from tokenspeed.runtime.model_loader.weight_utils import (
+    bind_checkpoint_dir,
+    default_weight_loader,
+)
@@ -3267,8 +3270,7 @@ def resolve_model(self, config, mapping, quant_config, prefix):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `python/tokenspeed/runtime/models/deepseek_v41.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3638 - fix: prepare Iris all-reduce before short prefills

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3638
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`；关联提交 `415a87aee387`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 16 个文件，+290/-35，可读 patch 465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +4/-2 (6 lines); hunks: -20,9 +20,11 @@ ut:；`python/tokenspeed/runtime/distributed/comm_ops.py` modified +23/-0 (23 lines); hunks: -505,6 +505,29 @@ def prepare_all_reduce_buffers(; symbols: prepare_all_reduce_buffers, prepare_all_reduce_runtime, prepare_all_reduce_fusion，涉及 `prepare_all_reduce_buffers, prepare_all_reduce_runtime, prepare_all_reduce_fusion`；`python/tokenspeed/runtime/distributed/mapping.py` modified +19/-0 (19 lines); hunks: -836,6 +836,25 @@ def has_attn_tp(self) -> bool:; symbols: has_attn_tp, has_attn_dp, all_reduce_groups, node_rank，涉及 `has_attn_tp, has_attn_dp, all_reduce_groups`；`python/tokenspeed/runtime/distributed/comm_backend/iris.py` modified +7/-0 (7 lines); hunks: -231,6 +231,13 @@ def _get_or_create(self, group: Group, dtype: torch.dtype)...; symbols: _get_or_create, prepare_all_reduce_runtime, prepare_all_reduce_buffers，涉及 `_get_or_create, prepare_all_reduce_runtime, prepare_all_reduce_buffers`。
- 代码 diff 细节:
  - `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +4/-2 (6 lines); hunks: -20,9 +20,11 @@ ut:
  - `python/tokenspeed/runtime/distributed/comm_ops.py` modified +23/-0 (23 lines); hunks: -505,6 +505,29 @@ def prepare_all_reduce_buffers(; symbols: prepare_all_reduce_buffers, prepare_all_reduce_runtime, prepare_all_reduce_fusion
  - `python/tokenspeed/runtime/distributed/mapping.py` modified +19/-0 (19 lines); hunks: -836,6 +836,25 @@ def has_attn_tp(self) -> bool:; symbols: has_attn_tp, has_attn_dp, all_reduce_groups, node_rank
  - `python/tokenspeed/runtime/distributed/comm_backend/iris.py` modified +7/-0 (7 lines); hunks: -231,6 +231,13 @@ def _get_or_create(self, group: Group, dtype: torch.dtype)...; symbols: _get_or_create, prepare_all_reduce_runtime, prepare_all_reduce_buffers
  - `python/tokenspeed/runtime/execution/device.py` modified +7/-0 (7 lines); hunks: -1583,6 +1583,7 @@ def build_device_side(; -1650,6 +1651,12 @@ def prepare_multimodal():; symbols: build_device_side, prepare_multimodal
- 关键代码摘录:

```diff
diff -- test/ci/ut/ut-dsv41-dp-local-graphs.yaml
@@ -20,9 +20,11 @@ ut:
+    # Dump rank stacks before a stalled collective consumes the job's budget.
-      python3 -m torch.distributed.run --standalone --nproc_per_node=2
-      -m pytest -q --import-mode=importlib --disable-warnings --maxfail=1
+      timeout -k 30 600 python3 -m torch.distributed.run --standalone --nproc_per_node=2
+      -m pytest -q -s --import-mode=importlib --disable-warnings --maxfail=1
+      -o faulthandler_timeout=180
diff -- python/tokenspeed/runtime/distributed/comm_ops.py
@@ -505,6 +505,29 @@ def prepare_all_reduce_buffers(
+def prepare_all_reduce_runtime(
+    groups: tuple[Group, ...],
+    dtype: torch.dtype,
+    backend: CommBackend | None,
+) -> bool:
+    """Prepare ordinary reductions before profiling memory or capturing graphs.
diff -- python/tokenspeed/runtime/distributed/mapping.py
@@ -836,6 +836,25 @@ def has_attn_tp(self) -> bool:
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +4/-2
  - runtime: `python/tokenspeed/runtime/distributed/comm_ops.py` modified +23/-0; `python/tokenspeed/runtime/distributed/mapping.py` modified +19/-0; `python/tokenspeed/runtime/distributed/comm_backend/iris.py` modified +7/-0; `python/tokenspeed/runtime/execution/device.py` modified +7/-0; `python/tokenspeed/runtime/distributed/comm_backend/auto.py` modified +5/-0; `python/tokenspeed/runtime/distributed/comm_backend/base.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3618 - refactor(npu): rework Ascend attention metadata, Prefill workspaces and MoE execution contracts

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3618
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_packed_attention.py`；关联提交 `3786263e1bbe`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 77 个文件，+5787/-4170，可读 patch 12564 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_packed_attention.py` modified +22/-2 (24 lines); hunks: -20,6 +20,7; -28,6 +29,8; symbols: device, test_startup_profile_restores_real_decode_metadata，涉及 `device, test_startup_profile_restores_real_decode_metadata`；`test/runtime/test_deepseek_v41_cache.py` modified +3/-2 (5 lines); hunks: -4824,8 +4824,9 @@ def test_pd_prefill_to_sharded_decode_contract(dspark, pre...; symbols: test_pd_prefill_to_sharded_decode_contract，涉及 `test_pd_prefill_to_sharded_decode_contract`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -1519,7 +1519,7 @@ def prepare():; symbols: prepare，涉及 `prepare`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_packed_attention.py` modified +22/-2 (24 lines); hunks: -20,6 +20,7; -28,6 +29,8; symbols: device, test_startup_profile_restores_real_decode_metadata
  - `test/runtime/test_deepseek_v41_cache.py` modified +3/-2 (5 lines); hunks: -4824,8 +4824,9 @@ def test_pd_prefill_to_sharded_decode_contract(dspark, pre...; symbols: test_pd_prefill_to_sharded_decode_contract
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -1519,7 +1519,7 @@ def prepare():; symbols: prepare
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_packed_attention.py
@@ -20,6 +20,7 @@
+from test.ci_system.ci_register import register_cuda_ci
@@ -28,6 +29,8 @@
+register_cuda_ci(est_time=15, suite="runtime-1gpu")
@@ -311,10 +314,14 @@ def test_startup_profile_restores_real_decode_metadata(fail_measurement):
+    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
+        TorchMemorySaverAdapter,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4824,8 +4824,9 @@ def test_pd_prefill_to_sharded_decode_contract(dspark, prefill_kvp):
-    source_pool, destination_pool = _pool(source_recipe, "cpu"), _pool(
-        destination_recipe, "cpu"
+    source_pool, destination_pool = (
+        _pool(source_recipe, "cpu"),
+        _pool(destination_recipe, "cpu"),
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -1519,7 +1519,7 @@ def prepare():
-                                    prepare_metadata()
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_packed_attention.py` modified +22/-2; `test/runtime/test_deepseek_v41_cache.py` modified +3/-2
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_packed_attention.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3381 - perf(ple): optimize rank-local host gather and verify state writes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3381
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `87a6c2995a05`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 36 个文件，+2289/-431，可读 patch 3581 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1177,6 +1177,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`；`python/tokenspeed/runtime/layers/ple_lookup.py` modified +54/-2 (56 lines); hunks: -29,6 +29,8; -108,6 +110,7 @@ def host_gather_ngram_rows(; symbols: host_gather_ngram_rows, __init__, make_layout，涉及 `host_gather_ngram_rows, __init__, make_layout`；`python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +41/-12 (53 lines); hunks: -33,6 +33,7; -343,6 +344,7 @@ def preallocate_verify_workspace(self, max_bs: int, draft_to...; symbols: preallocate_verify_workspace, _build_verify_tables, commit_verified_state，涉及 `preallocate_verify_workspace, _build_verify_tables, commit_verified_state`；`python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +17/-24 (41 lines); hunks: -31,7 +31,6; -219,6 +218,7 @@ def __init__(; symbols: __init__, _read_pages, _write_pages, _conv_sequences，涉及 `__init__, _read_pages, _write_pages`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1177,6 +1177,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
  - `python/tokenspeed/runtime/layers/ple_lookup.py` modified +54/-2 (56 lines); hunks: -29,6 +29,8; -108,6 +110,7 @@ def host_gather_ngram_rows(; symbols: host_gather_ngram_rows, __init__, make_layout
  - `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +41/-12 (53 lines); hunks: -33,6 +33,7; -343,6 +344,7 @@ def preallocate_verify_workspace(self, max_bs: int, draft_to...; symbols: preallocate_verify_workspace, _build_verify_tables, commit_verified_state
  - `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +17/-24 (41 lines); hunks: -31,7 +31,6; -219,6 +218,7 @@ def __init__(; symbols: __init__, _read_pages, _write_pages, _conv_sequences
  - `python/tokenspeed/runtime/configs/model_config.py` modified +10/-0 (10 lines); hunks: -923,6 +923,16 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1177,6 +1177,7 @@ class ConfigArgs(SimpleNamespace):
+        enable_ple_hot_cache=False,
diff -- python/tokenspeed/runtime/layers/ple_lookup.py
@@ -29,6 +29,8 @@
+    from tokenspeed_kernel.ops.ple.host_cache import PLEHostCache
@@ -108,6 +110,7 @@ def host_gather_ngram_rows(
+        table_shards=embedding.tp_size,
@@ -122,9 +125,14 @@ def __init__(
+        enable_hot_cache: bool,
+        if enable_hot_cache and not offload:
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py
@@ -33,6 +33,7 @@
+    copy_state_rows_compact,
@@ -343,6 +344,7 @@ def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int
+            + self._ple_verify_tables["conv_dst_stride"].nbytes
@@ -402,17 +404,30 @@ def _build_verify_tables(self) -> dict:
+            "conv_compact": (
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/ple_lookup.py` modified +54/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/qwen4_exp_ple.py` modified +41/-12; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +17/-24; `python/tokenspeed/runtime/configs/model_config.py` modified +10/-0; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +5/-3; `python/tokenspeed/runtime/models/qwen4_exp_nextn.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3682 - feat(model): day 0 support for Inkling 2 Mini

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3682
- 状态/时间: merged / 2026-11-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `c2ab053770c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 114 个文件，+17658/-1435，可读 patch 21746 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -1178,6 +1178,8 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`；`python/tokenspeed/runtime/models/inkling2_monokernel.py` added +645/-0 (645 lines); hunks: -0,0 +1,645; symbols: launch_rows, launch_requests, verify_positions, Inkling2Monokernel，涉及 `launch_rows, launch_requests, verify_positions`；`python/tokenspeed/runtime/models/inkling2.py` modified +270/-27 (297 lines); hunks: -24,17 +24,23; -66,6 +72,7; symbols: __init__, fuse_argmax, keep_sampled_logits_vocab_sharded, sampled_shard_dtype，涉及 `__init__, fuse_argmax, keep_sampled_logits_vocab_sharded`；`python/tokenspeed/runtime/models/inkling2_attention.py` modified +166/-49 (215 lines); hunks: -26,6 +26,7; -117,22 +118,34 @@ def apply(; symbols: apply, project, apply_into, Inkling2DynamicTaps，涉及 `apply, project, apply_into`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -1178,6 +1178,8 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
  - `python/tokenspeed/runtime/models/inkling2_monokernel.py` added +645/-0 (645 lines); hunks: -0,0 +1,645; symbols: launch_rows, launch_requests, verify_positions, Inkling2Monokernel
  - `python/tokenspeed/runtime/models/inkling2.py` modified +270/-27 (297 lines); hunks: -24,17 +24,23; -66,6 +72,7; symbols: __init__, fuse_argmax, keep_sampled_logits_vocab_sharded, sampled_shard_dtype
  - `python/tokenspeed/runtime/models/inkling2_attention.py` modified +166/-49 (215 lines); hunks: -26,6 +26,7; -117,22 +118,34 @@ def apply(; symbols: apply, project, apply_into, Inkling2DynamicTaps
  - `python/tokenspeed/runtime/configs/inkling2.py` modified +206/-5 (211 lines); hunks: -23,6 +23,15; -57,8 +66,11 @@ def __init__(; symbols: __init__, _validate_loop_config
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1178,6 +1178,8 @@ class ConfigArgs(SimpleNamespace):
+        inkling2_loop_num_passes=None,
+        inkling2_loop_share_cache=False,
diff -- python/tokenspeed/runtime/models/inkling2_monokernel.py
@@ -0,0 +1,645 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/inkling2.py
@@ -24,17 +24,23 @@
+A looped Inkling2 runs its core layers once per pass. The first pass is the
+ordinary layer; later passes restart the residual state from the core's entry
+and gate messages from the previous pass into the core layers' inputs
+(``inkling2_loop``). Each pass of a core layer has its own caches.
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/models/inkling2_monokernel.py` added +645/-0; `python/tokenspeed/runtime/models/inkling2.py` modified +270/-27; `python/tokenspeed/runtime/models/inkling2_attention.py` modified +166/-49; `python/tokenspeed/runtime/configs/inkling2.py` modified +206/-5; `python/tokenspeed/runtime/models/inkling2_loop.py` added +205/-0; `python/tokenspeed/runtime/layers/sampled_vocab_shard.py` modified +95/-15
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3706 - fix(ci): avoid unused multicast setup in MegaMoE graph UT

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3706
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`；关联提交 `6e0ce4216e66`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+2/-0，可读 patch 10 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +2/-0 (2 lines); hunks: -21,7 +21,9 @@ ut:。
- 代码 diff 细节:
  - `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +2/-0 (2 lines); hunks: -21,7 +21,9 @@ ut:
- 关键代码摘录:

```diff
diff -- test/ci/ut/ut-dsv41-dp-local-graphs.yaml
@@ -21,7 +21,9 @@ ut:
+    # MegaMoE uses peer buffer pointers; unused multicast setup can hang on B200.
+      env TORCH_SYMM_MEM_DISABLE_MULTICAST=1
```

- 提取文件（未人工审阅）:
  - tests: `test/ci/ut/ut-dsv41-dp-local-graphs.yaml` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `test/ci/ut/ut-dsv41-dp-local-graphs.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3755 - perf(k3.1): fuse and speed up the c1 decode's small DSA and KDA kernels on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3755
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；关联提交 `c75135ef64ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+3654/-473，可读 patch 5470 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +488/-4 (492 lines); hunks: -23,6 +23,15; -31,7 +40,12; symbols: triton_dsv41_dspark_block, _pack_index_queries, _pack_index_query_row，涉及 `triton_dsv41_dspark_block, _pack_index_queries, _pack_index_query_row`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +274/-140 (414 lines); hunks: -22,7 +22,7; -164,6 +164,163 @@ def _sanitize_for_store(x, MAX_FINITE: tl.constexpr):; symbols: _sanitize_for_store, _mla_rope_set_kv_buffer_lanes, _mla_rope_set_kv_buffer_token, _mla_rope_set_kv_buffer_kernel，涉及 `_sanitize_for_store, _mla_rope_set_kv_buffer_lanes, _mla_rope_set_kv_buffer_token`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-0 (111 lines); hunks: -36,6 +36,13; -666,3 +673,107 @@ def test_index_query_planes_do_not_specialize_on_rows_or_r...; symbols: test_index_query_planes_do_not_specialize_on_rows_or_row_strides, test_index_k_scatter_and_pack_query_matches_separate_ops, mla_write，涉及 `test_index_query_planes_do_not_specialize_on_rows_or_row_strides, test_index_k_scatter_and_pack_query_matches_separate_ops, mla_write`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +488/-4 (492 lines); hunks: -23,6 +23,15; -31,7 +40,12; symbols: triton_dsv41_dspark_block, _pack_index_queries, _pack_index_query_row
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +274/-140 (414 lines); hunks: -22,7 +22,7; -164,6 +164,163 @@ def _sanitize_for_store(x, MAX_FINITE: tl.constexpr):; symbols: _sanitize_for_store, _mla_rope_set_kv_buffer_lanes, _mla_rope_set_kv_buffer_token, _mla_rope_set_kv_buffer_kernel
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-0 (111 lines); hunks: -36,6 +36,13; -666,3 +673,107 @@ def test_index_query_planes_do_not_specialize_on_rows_or_r...; symbols: test_index_query_planes_do_not_specialize_on_rows_or_row_strides, test_index_k_scatter_and_pack_query_matches_separate_ops, mla_write
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -23,6 +23,15 @@
+from tokenspeed_kernel.ops.embedding.triton import (
+    MLARopeSetKVBufferLaunch,
+    _mla_rope_set_kv_buffer_lanes,
+    _mla_rope_set_kv_buffer_token,
+)
+from tokenspeed_kernel.ops.kvcache.triton import (
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py
@@ -22,7 +22,7 @@
-from typing import TYPE_CHECKING, Any
+from typing import TYPE_CHECKING, Any, NamedTuple
@@ -164,6 +164,163 @@ def _sanitize_for_store(x, MAX_FINITE: tl.constexpr):
+@triton.jit
+def _mla_rope_set_kv_buffer_lanes(
+    nope_dim: tl.constexpr,
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -36,6 +36,13 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +488/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +274/-140
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +111/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3656 - feat(qwen4-exp): support configurable PLE table layouts and NUMA-aware host allocation

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3656
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `67573412bcd6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+460/-39，可读 patch 893 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1178,6 +1178,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`；`python/tokenspeed/runtime/layers/ple_shared_table.py` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: _prefer_local_numa, PLESharedTable, __init__, _mmap_tables，涉及 `_prefer_local_numa, PLESharedTable, __init__`；`python/tokenspeed/runtime/layers/ple_lookup.py` modified +78/-18 (96 lines); hunks: -26,8 +26,11; -78,12 +81,20 @@ class PendingLookup:; symbols: PendingLookup, materialize_ngram_table_on_host, host_gather_ngram_rows, __init__，涉及 `PendingLookup, materialize_ngram_table_on_host, host_gather_ngram_rows`；`python/tokenspeed/runtime/configs/model_config.py` modified +9/-0 (9 lines); hunks: -954,6 +954,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1178,6 +1178,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
  - `python/tokenspeed/runtime/layers/ple_shared_table.py` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: _prefer_local_numa, PLESharedTable, __init__, _mmap_tables
  - `python/tokenspeed/runtime/layers/ple_lookup.py` modified +78/-18 (96 lines); hunks: -26,8 +26,11; -78,12 +81,20 @@ class PendingLookup:; symbols: PendingLookup, materialize_ngram_table_on_host, host_gather_ngram_rows, __init__
  - `python/tokenspeed/runtime/configs/model_config.py` modified +9/-0 (9 lines); hunks: -954,6 +954,15 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/models/qwen4_exp.py` modified +4/-0 (4 lines); hunks: -877,6 +877,10 @@ def checkpoint_shard(original_name, table_name):; symbols: checkpoint_shard
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1178,6 +1178,7 @@ class ConfigArgs(SimpleNamespace):
+        ple_table_layout=ServerArgs.ple_table_layout,
diff -- python/tokenspeed/runtime/layers/ple_shared_table.py
@@ -0,0 +1,174 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/ple_lookup.py
@@ -26,8 +26,11 @@
+from tokenspeed_kernel.ops.ple import ple_host_gather
+from tokenspeed.runtime.layers.ple_shared_table import PLESharedTable
@@ -78,12 +81,20 @@ class PendingLookup:
-def materialize_ngram_table_on_host(embedding: VocabParallelEmbedding) -> None:
+def materialize_ngram_table_on_host(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/ple_shared_table.py` added +174/-0; `python/tokenspeed/runtime/layers/ple_lookup.py` modified +78/-18; `python/tokenspeed/runtime/configs/model_config.py` modified +9/-0; `python/tokenspeed/runtime/models/qwen4_exp.py` modified +4/-0; `python/tokenspeed/runtime/configs/qwen4_exp_config.py` modified +2/-0; `python/tokenspeed/runtime/layers/qwen4_exp_ple.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3667 - feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3667
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_packed_attention.py`, `test/runtime/test_deepseek_v4_config.py`；关联提交 `382da4455144`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 107 个文件，+5702/-568，可读 patch 9083 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v4_config.py` modified +21/-7 (28 lines); hunks: -799,7 +799,9 @@ def refresh_decode_metadata(self, *args, **kwargs):; -840,7 +842,9 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: refresh_decode_metadata，涉及 `refresh_decode_metadata`；`test/runtime/test_deepseek_v41_inputs.py` modified +2/-2 (4 lines); hunks: -994,12 +994,12 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`test/runtime/test_deepseek_v41_packed_attention.py` modified +3/-1 (4 lines); hunks: -321,7 +321,9 @@ def test_startup_profile_restores_real_decode_metadata(fail_...; symbols: test_startup_profile_restores_real_decode_metadata，涉及 `test_startup_profile_restores_real_decode_metadata`；`python/tokenspeed/runtime/models/qwen3.py` modified +60/-0 (60 lines); hunks: -232,6 +232,66 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str...; symbols: get_stacked_params_mapping, supports_weight_discard, required_weight_update_names, weight_discard_redundant_checkpoint_names，涉及 `get_stacked_params_mapping, supports_weight_discard, required_weight_update_names`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v4_config.py` modified +21/-7 (28 lines); hunks: -799,7 +799,9 @@ def refresh_decode_metadata(self, *args, **kwargs):; -840,7 +842,9 @@ def refresh_decode_metadata(self, *args, **kwargs):; symbols: refresh_decode_metadata
  - `test/runtime/test_deepseek_v41_inputs.py` modified +2/-2 (4 lines); hunks: -994,12 +994,12 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `test/runtime/test_deepseek_v41_packed_attention.py` modified +3/-1 (4 lines); hunks: -321,7 +321,9 @@ def test_startup_profile_restores_real_decode_metadata(fail_...; symbols: test_startup_profile_restores_real_decode_metadata
  - `python/tokenspeed/runtime/models/qwen3.py` modified +60/-0 (60 lines); hunks: -232,6 +232,66 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str...; symbols: get_stacked_params_mapping, supports_weight_discard, required_weight_update_names, weight_discard_redundant_checkpoint_names
  - `python/tokenspeed/runtime/models/base/causal_lm.py` modified +30/-3 (33 lines); hunks: -209,6 +209,7 @@ def routed_experts_weights_of_layer(self) -> dict[int, list[...; -241,6 +242,7 @@ def __init__(; symbols: routed_experts_weights_of_layer, __init__, weight_discard_preserved_tensors, weight_discard_redundant_checkpoint_names
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -799,7 +799,9 @@ def refresh_decode_metadata(self, *args, **kwargs):
-        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
+        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(
+            enable=False, device="cpu"
+        )
@@ -840,7 +842,9 @@ def refresh_decode_metadata(self, *args, **kwargs):
-        wrapper.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -994,12 +994,12 @@ def forward(ctx, input_ids, positions, **kwargs):
-    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
+    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
-    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
+    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
diff -- test/runtime/test_deepseek_v41_packed_attention.py
@@ -321,7 +321,9 @@ def test_startup_profile_restores_real_decode_metadata(fail_measurement):
-    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
+    runner.memory_saver_adapter = TorchMemorySaverAdapter.create(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +21/-7; `test/runtime/test_deepseek_v41_inputs.py` modified +2/-2; `test/runtime/test_deepseek_v41_packed_attention.py` modified +3/-1
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +60/-0; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +30/-3; `python/tokenspeed/runtime/execution/model_executor.py` modified +19/-7; `python/tokenspeed/runtime/layers/attention/kv_cache/arena.py` modified +17/-7; `python/tokenspeed/runtime/models/llama_eagle3.py` modified +6/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_packed_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3810 - feat(model-loader): add Run:ai Model Streamer support for local and object-store safetensors

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3810
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `b903d5461b93`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 25 个文件，+3433/-47，可读 patch 3989 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-4 (14 lines); hunks: -3685,9 +3685,10 @@ def _load_missing_engram_tables(self, loaded: set[str]) -...; -3697,6 +3698,7 @@ def _load_missing_engram_tables(self, loaded: set[str]) ->...; symbols: _load_missing_engram_tables，涉及 `_load_missing_engram_tables`；`test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -1243,6 +1243,7 @@ def get_tokenizer(path, **kwargs):; -1256,6 +1257,7 @@ def get_tokenizer(path, **kwargs):; symbols: get_tokenizer，涉及 `get_tokenizer`；`test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1175,6 +1175,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs，涉及 `ConfigArgs`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-4 (14 lines); hunks: -3685,9 +3685,10 @@ def _load_missing_engram_tables(self, loaded: set[str]) -...; -3697,6 +3698,7 @@ def _load_missing_engram_tables(self, loaded: set[str]) ->...; symbols: _load_missing_engram_tables
  - `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0 (2 lines); hunks: -1243,6 +1243,7 @@ def get_tokenizer(path, **kwargs):; -1256,6 +1257,7 @@ def get_tokenizer(path, **kwargs):; symbols: get_tokenizer
  - `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -1175,6 +1175,7 @@ class ConfigArgs(SimpleNamespace):; symbols: ConfigArgs
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -3685,9 +3685,10 @@ def _load_missing_engram_tables(self, loaded: set[str]) -> None:
-        from safetensors import safe_open
+        from tokenspeed.runtime.model_loader.weight_utils import open_safetensors_slice
@@ -3697,6 +3698,7 @@ def _load_missing_engram_tables(self, loaded: set[str]) -> None:
+        remote_file_cache: dict[str, object] = {}
@@ -3710,10 +3712,14 @@ def _load_missing_engram_tables(self, loaded: set[str]) -> None:
-            shard = os.path.join(checkpoint_dir, weight_map[mapped])
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -1243,6 +1243,7 @@ def get_tokenizer(path, **kwargs):
+            download_dir=None,
@@ -1256,6 +1257,7 @@ def get_tokenizer(path, **kwargs):
+        model_loader_extra_config={},
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1175,6 +1175,7 @@ class ConfigArgs(SimpleNamespace):
+        download_dir=None,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-4
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +2/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3908 - test(amd): trim low-value AMD kernel tests

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3908
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`, `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`；关联提交 `674a1660443b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 101 个文件，+2397/-1638，可读 patch 6584 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +44/-135 (179 lines); hunks: -22,10 +22,8; -112,9 +110,16 @@ def test_index_scan_graph_oracle_gluon(device, dtype, requi...; symbols: test_index_scan_graph_oracle_gluon, test_index_topk_full_and_reindex_gluon, test_index_topk_large_head_count_auto_fallback, test_indexer_launch_metadata，涉及 `test_index_scan_graph_oracle_gluon, test_index_topk_full_and_reindex_gluon, test_index_topk_large_head_count_auto_fallback`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +30/-11 (41 lines); hunks: -71,8 +71,15 @@ def _make_cache(x, fmt):; -206,19 +213,31 @@ def _padded_query(tokens, real_heads, heads, device, seed):; symbols: _make_cache, test_fused_selected_attention_matches_gather_softmax, _padded_query, _decode_shape，涉及 `_make_cache, test_fused_selected_attention_matches_gather_softmax, _padded_query`；`tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` modified +12/-4 (16 lines); hunks: -86,12 +86,20 @@ def _run(fixture, visible, reindex, make_blocks):; -183,7 +191,7 @@ def test_block_visibility_capacity_does_not_recompile(width):; symbols: _run, test_gluon_raw_visibility_matches_preclamped_inputs, test_block_visibility_capacity_does_not_recompile, test_row_selector_live_width_strides_match_dense_without_recompile，涉及 `_run, test_gluon_raw_visibility_matches_preclamped_inputs, test_block_visibility_capacity_does_not_recompile`；`tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +2/-1 (3 lines); hunks: -131,7 +131,8 @@ def _assert_bf16_rounding_equivalent(actual, expected, refer...; symbols: _assert_bf16_rounding_equivalent, test_gluon_mhc_post_matches_triton_bitwise，涉及 `_assert_bf16_rounding_equivalent, test_gluon_mhc_post_matches_triton_bitwise`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +44/-135 (179 lines); hunks: -22,10 +22,8; -112,9 +110,16 @@ def test_index_scan_graph_oracle_gluon(device, dtype, requi...; symbols: test_index_scan_graph_oracle_gluon, test_index_topk_full_and_reindex_gluon, test_index_topk_large_head_count_auto_fallback, test_indexer_launch_metadata
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +30/-11 (41 lines); hunks: -71,8 +71,15 @@ def _make_cache(x, fmt):; -206,19 +213,31 @@ def _padded_query(tokens, real_heads, heads, device, seed):; symbols: _make_cache, test_fused_selected_attention_matches_gather_softmax, _padded_query, _decode_shape
  - `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` modified +12/-4 (16 lines); hunks: -86,12 +86,20 @@ def _run(fixture, visible, reindex, make_blocks):; -183,7 +191,7 @@ def test_block_visibility_capacity_does_not_recompile(width):; symbols: _run, test_gluon_raw_visibility_matches_preclamped_inputs, test_block_visibility_capacity_does_not_recompile, test_row_selector_live_width_strides_match_dense_without_recompile
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +2/-1 (3 lines); hunks: -131,7 +131,8 @@ def _assert_bf16_rounding_equivalent(actual, expected, refer...; symbols: _assert_bf16_rounding_equivalent, test_gluon_mhc_post_matches_triton_bitwise
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -22,10 +22,8 @@
-import importlib
-from types import SimpleNamespace
@@ -112,9 +110,16 @@ def test_index_scan_graph_oracle_gluon(device, dtype, require, monkeypatch):
-@pytest.mark.parametrize("heads", [1, 8, 32])
-@pytest.mark.parametrize("candidate_topk", [0, 17])
-@pytest.mark.parametrize("topk", [65, 512])
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py
@@ -71,8 +71,15 @@ def _make_cache(x, fmt):
-@pytest.mark.parametrize("heads", [1, 7, 16])
-@pytest.mark.parametrize("with_global", [False, True])
+# Each head count once, with and without the global reader.
+@pytest.mark.parametrize(
+    ("heads", "with_global"),
+    [
diff -- tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py
@@ -86,12 +86,20 @@ def _run(fixture, visible, reindex, make_blocks):
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +44/-135; `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py` modified +30/-11; `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py` modified +12/-4; `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_selected.py`, `tokenspeed-kernel/test/amd/ops/attention/test_dsv41_visible_bounds.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_mhc_v41_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3856 - feat(plugins): add post-model-init startup hooks

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3856
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `efb35ed98477`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 18 个文件，+1127/-119，可读 patch 1655 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +10/-1 (11 lines); hunks: -1248,7 +1248,16 @@ def get_tokenizer(path, **kwargs):; symbols: get_tokenizer, FixtureLoader, __init__, load_model，涉及 `get_tokenizer, FixtureLoader, __init__`；`python/tokenspeed/runtime/model_loader/loader.py` modified +86/-18 (104 lines); hunks: -68,6 +68,7; -207,6 +208,16 @@ class CheckpointFileSelection(Protocol):; symbols: CheckpointFileSelection, CheckpointShapeProvider, checkpoint_shapes, KVCacheScaleLoader，涉及 `CheckpointFileSelection, CheckpointShapeProvider, checkpoint_shapes`；`python/tokenspeed/runtime/execution/weight_loader.py` modified +90/-12 (102 lines); hunks: -18,14 +18,26; -38,6 +50,14; symbols: LoadedModel, weights_region, WeightLoader, is，涉及 `LoadedModel, weights_region, WeightLoader`；`python/tokenspeed/runtime/plugins/registry.py` modified +70/-2 (72 lines); hunks: -53,11 +53,14; -90,6 +93,10 @@ def register_drafter(; symbols: register_drafter, record_external, PostModelInitContext, register_post_model_init_hook，涉及 `register_drafter, record_external, PostModelInitContext`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +10/-1 (11 lines); hunks: -1248,7 +1248,16 @@ def get_tokenizer(path, **kwargs):; symbols: get_tokenizer, FixtureLoader, __init__, load_model
  - `python/tokenspeed/runtime/model_loader/loader.py` modified +86/-18 (104 lines); hunks: -68,6 +68,7; -207,6 +208,16 @@ class CheckpointFileSelection(Protocol):; symbols: CheckpointFileSelection, CheckpointShapeProvider, checkpoint_shapes, KVCacheScaleLoader
  - `python/tokenspeed/runtime/execution/weight_loader.py` modified +90/-12 (102 lines); hunks: -18,14 +18,26; -38,6 +50,14; symbols: LoadedModel, weights_region, WeightLoader, is
  - `python/tokenspeed/runtime/plugins/registry.py` modified +70/-2 (72 lines); hunks: -53,11 +53,14; -90,6 +93,10 @@ def register_drafter(; symbols: register_drafter, record_external, PostModelInitContext, register_post_model_init_hook
  - `python/tokenspeed/runtime/execution/model_runner.py` modified +6/-22 (28 lines); hunks: -155,9 +155,8 @@ def __init__(; -243,7 +242,7 @@ def __init__(; symbols: __init__, load_model, _counted
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -1248,7 +1248,16 @@ def get_tokenizer(path, **kwargs):
-    monkeypatch.setattr(weight_loader, "get_model", load)
+    class FixtureLoader:
+        def __init__(self):
+            self.checkpoint_shapes = {}
+        def load_model(self, **kwargs):
+            return load(**kwargs)
diff -- python/tokenspeed/runtime/model_loader/loader.py
@@ -68,6 +68,7 @@
+    safetensors_tensor_shapes,
@@ -207,6 +208,16 @@ class CheckpointFileSelection(Protocol):
+@runtime_checkable
+class CheckpointShapeProvider(Protocol):
+    """A loader retaining canonical shapes from its selected checkpoint files."""
+    @property
diff -- python/tokenspeed/runtime/execution/weight_loader.py
@@ -18,14 +18,26 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +10/-1
  - runtime: `python/tokenspeed/runtime/model_loader/loader.py` modified +86/-18; `python/tokenspeed/runtime/execution/weight_loader.py` modified +90/-12; `python/tokenspeed/runtime/plugins/registry.py` modified +70/-2; `python/tokenspeed/runtime/execution/model_runner.py` modified +6/-22; `python/tokenspeed/runtime/execution/device.py` modified +27/-0; `python/tokenspeed/runtime/engine/rust_host.py` modified +10/-9
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3949 - test(kernel): unify duplicated torch references under numerics/torch

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3949
- 状态/时间: merged / 2026-11-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；关联提交 `60509dc6a9b4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 47 个文件，+979/-918，可读 patch 3103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` modified +75/-0 (75 lines); hunks: -446,3 +446,78 @@ def torch_dsv41_sparse_scores(; symbols: torch_dsv41_sparse_scores, dsv41_mask_table_pages, dsv41_clean_logits, dsv41_clean_logits_for_selection，涉及 `torch_dsv41_sparse_scores, dsv41_mask_table_pages, dsv41_clean_logits`；`tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-32 (40 lines); hunks: -27,6 +27,8; -1839,30 +1841,6 @@ def test_indexer_rope_weight_dispatch_graph_replay(device...; symbols: test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference, _mask_table_pages_reference, test_paged_scores_mask_native_rows_in_place，涉及 `test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference, _mask_table_pages_reference`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +4/-28 (32 lines); hunks: -26,6 +26,8; -642,16 +644,6 @@ def run(rows, poison):; symbols: run, _mask_table_pages_reference, test_mask_invalid_table_pages_graph_replay_matches_the_reference, check，涉及 `run, _mask_table_pages_reference, test_mask_invalid_table_pages_graph_replay_matches_the_reference`；`tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +2/-7 (9 lines); hunks: -30,6 +30,7; -81,13 +82,7 @@ def _reference(values, positions, cache, groups):; symbols: _reference, _quantize_group32, _unpack，涉及 `_reference, _quantize_group32, _unpack`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` modified +75/-0 (75 lines); hunks: -446,3 +446,78 @@ def torch_dsv41_sparse_scores(; symbols: torch_dsv41_sparse_scores, dsv41_mask_table_pages, dsv41_clean_logits, dsv41_clean_logits_for_selection
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-32 (40 lines); hunks: -27,6 +27,8; -1839,30 +1841,6 @@ def test_indexer_rope_weight_dispatch_graph_replay(device...; symbols: test_indexer_rope_weight_dispatch_graph_replay, _clean_selection_reference, _mask_table_pages_reference, test_paged_scores_mask_native_rows_in_place
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +4/-28 (32 lines); hunks: -26,6 +26,8; -642,16 +644,6 @@ def run(rows, poison):; symbols: run, _mask_table_pages_reference, test_mask_invalid_table_pages_graph_replay_matches_the_reference, check
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +2/-7 (9 lines); hunks: -30,6 +30,7; -81,13 +82,7 @@ def _reference(values, positions, cache, groups):; symbols: _reference, _quantize_group32, _unpack
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py
@@ -446,3 +446,78 @@ def torch_dsv41_sparse_scores(
+def dsv41_mask_table_pages(
+    values: torch.Tensor,
+    lengths: torch.Tensor,
+    table: torch.Tensor,
+    pages: int,
+    page_size: int,
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -27,6 +27,8 @@
+    dsv41_clean_logits_for_selection,
+    dsv41_mask_table_pages,
@@ -1839,30 +1841,6 @@ def test_indexer_rope_weight_dispatch_graph_replay(device, rows):
-def _clean_selection_reference(values, lengths, table, pages, capacity, size, align):
-    """clean_logits_for_selection on [0, end); NaN marks what it leaves unspecified."""
-    width = (capacity + align - 1) // align * align
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -26,6 +26,8 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` modified +75/-0
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +8/-32; `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +4/-28; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py` modified +2/-7
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_grouped_fp8_projection.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3989 - feat: add opt-in full-vocabulary binary output

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3989
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `183791d31ecb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 89 个文件，+5348/-92，可读 patch 6972 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +27/-2 (29 lines); hunks: -43,7 +43,10; -809,7 +812,7 @@ def stop_before_model_setup(*args):; symbols: stop_before_model_setup，涉及 `stop_before_model_setup`；`test/runtime/test_deepseek_v41_dspark.py` modified +27/-0 (27 lines); hunks: -1802,6 +1802,33 @@ def test_adaptive_dp_local_still_rejects_cumulative_probs...; symbols: test_adaptive_dp_local_still_rejects_cumulative_probs, test_full_vocab_output_rejects_only_adaptive_dspark，涉及 `test_adaptive_dp_local_still_rejects_cumulative_probs, test_full_vocab_output_rejects_only_adaptive_dspark`；`python/tokenspeed/runtime/execution/model_executor.py` modified +82/-1 (83 lines); hunks: -147,7 +147,7; -458,6 +458,9 @@ class ModelExecutorConfig:; symbols: ModelExecutorConfig, from_server_args, __init__，涉及 `ModelExecutorConfig, from_server_args, __init__`；`python/tokenspeed/runtime/entrypoints/wire_driver.py` modified +23/-0 (23 lines); hunks: -93,6 +93,10 @@ class Completion:; -114,6 +118,11 @@ def add(self, chunk: dict) -> None:; symbols: Completion, add, _generate, control，涉及 `Completion, add, _generate`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +27/-2 (29 lines); hunks: -43,7 +43,10; -809,7 +812,7 @@ def stop_before_model_setup(*args):; symbols: stop_before_model_setup
  - `test/runtime/test_deepseek_v41_dspark.py` modified +27/-0 (27 lines); hunks: -1802,6 +1802,33 @@ def test_adaptive_dp_local_still_rejects_cumulative_probs...; symbols: test_adaptive_dp_local_still_rejects_cumulative_probs, test_full_vocab_output_rejects_only_adaptive_dspark
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +82/-1 (83 lines); hunks: -147,7 +147,7; -458,6 +458,9 @@ class ModelExecutorConfig:; symbols: ModelExecutorConfig, from_server_args, __init__
  - `python/tokenspeed/runtime/entrypoints/wire_driver.py` modified +23/-0 (23 lines); hunks: -93,6 +93,10 @@ class Completion:; -114,6 +118,11 @@ def add(self, chunk: dict) -> None:; symbols: Completion, add, _generate, control
  - `python/tokenspeed/runtime/layers/logits_processor_output.py` modified +7/-0 (7 lines); hunks: -28,6 +28,8; -67,6 +69,11 @@ class LogitsProcessorOutput:; symbols: LogitsProcessorOutput
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -43,7 +43,10 @@
-from tokenspeed.runtime.execution.model_executor import ModelExecutor
+from tokenspeed.runtime.execution.model_executor import (
+    ModelExecutor,
+    ModelExecutorConfig,
+)
@@ -809,7 +812,7 @@ def stop_before_model_setup(*args):
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1802,6 +1802,33 @@ def test_adaptive_dp_local_still_rejects_cumulative_probs(sampling_backend):
+@pytest.mark.parametrize("sampling_backend", ["greedy", "flashinfer"])
+@pytest.mark.parametrize("adaptive", [False, True])
+@pytest.mark.parametrize("full_vocab_top_k", [0, 128])
+def test_full_vocab_output_rejects_only_adaptive_dspark(
+    sampling_backend, adaptive, full_vocab_top_k
+):
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -147,7 +147,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +27/-2; `test/runtime/test_deepseek_v41_dspark.py` modified +27/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +82/-1; `python/tokenspeed/runtime/entrypoints/wire_driver.py` modified +23/-0; `python/tokenspeed/runtime/layers/logits_processor_output.py` modified +7/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/full_vocab_scoring_topk.cuh` added +616/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/triton/full_vocab.py` added +472/-0; `tokenspeed-engine/crates/ts-control/src/output.rs` modified +388/-20
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3939 - refactor(plugins): unify registration with lazy implementation references

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3939
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`；关联提交 `86a6ee2efe11`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 76 个文件，+2909/-1070，可读 patch 5765 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-5 (5 lines); hunks: -50,7 +50,6; -91,7 +90,6; symbols: _selection_geometry，涉及 `_selection_geometry`；`test/runtime/test_deepseek_v41_cache.py` modified +4/-3 (7 lines); hunks: -71,6 +71,7; -134,7 +135,8 @@ def _config(device):; symbols: _config, _recipe, test_recipe_exact_geometry_capacity_and_dispatch，涉及 `_config, _recipe, test_recipe_exact_geometry_capacity_and_dispatch`；`test/runtime/test_deepseek_v41_config.py` modified +4/-3 (7 lines); hunks: -57,7 +57,7; -407,8 +407,8 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_config_selects_flash_recipe_and_checks_geometry，涉及 `test_config_selects_flash_recipe_and_checks_geometry`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-5 (5 lines); hunks: -50,7 +50,6; -91,7 +90,6; symbols: _selection_geometry
  - `test/runtime/test_deepseek_v41_cache.py` modified +4/-3 (7 lines); hunks: -71,6 +71,7; -134,7 +135,8 @@ def _config(device):; symbols: _config, _recipe, test_recipe_exact_geometry_capacity_and_dispatch
  - `test/runtime/test_deepseek_v41_config.py` modified +4/-3 (7 lines); hunks: -57,7 +57,7; -407,8 +407,8 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_config_selects_flash_recipe_and_checks_geometry
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -50,7 +50,6 @@
-from tokenspeed.runtime.configs.model_config import AttentionArch
@@ -91,7 +90,6 @@
-from tokenspeed.runtime.layers.attention.registry import register_backend
@@ -3347,6 +3345,3 @@ def _selection_geometry(
-register_backend("deepseek_v41", {AttentionArch.MLA}, DeepseekV41AttentionBackend)
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -71,6 +71,7 @@
+from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import cache_recipe
@@ -134,7 +135,8 @@ def _config(device):
-    return DeepseekV41Recipe(
+    return cache_recipe(
+        "deepseek_v41",
@@ -1593,14 +1595,13 @@ def test_recipe_exact_geometry_capacity_and_dispatch():
diff -- test/runtime/test_deepseek_v41_config.py
@@ -57,7 +57,7 @@
-    _RECIPES,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +0/-5
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +4/-3; `test/runtime/test_deepseek_v41_config.py` modified +4/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3986 - refactor(cache): use int64 token write slots across backends

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3986
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `d41c0b3927fb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 67 个文件，+1125/-375，可读 patch 3078 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-0 (20 lines); hunks: -439,6 +439,26 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:; symbols: validate_cache_pool, _publish_cache_pool，涉及 `validate_cache_pool, _publish_cache_pool`；`test/runtime/test_deepseek_v41_cache.py` modified +63/-0 (63 lines); hunks: -4955,3 +4955,66 @@ def test_prefill_indexer_native_architecture(monkeypatch,...; symbols: test_prefill_indexer_native_architecture, _meta_read_capacity_pool, test_v41_read_range_checks_raw_stored_rows, test_v41_read_range_leaves_wide_compressor_tail_writes_available，涉及 `test_prefill_indexer_native_architecture, _meta_read_capacity_pool, test_v41_read_range_checks_raw_stored_rows`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-0 (20 lines); hunks: -439,6 +439,26 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:; symbols: validate_cache_pool, _publish_cache_pool
  - `test/runtime/test_deepseek_v41_cache.py` modified +63/-0 (63 lines); hunks: -4955,3 +4955,66 @@ def test_prefill_indexer_native_architecture(monkeypatch,...; symbols: test_prefill_indexer_native_architecture, _meta_read_capacity_pool, test_v41_read_range_checks_raw_stored_rows, test_v41_read_range_leaves_wide_compressor_tail_writes_available
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -439,6 +439,26 @@ def validate_cache_pool(self, cache_pool: CachePool) -> None:
+        # V4.1 readers consume raw group page IDs at stored-row granularity,
+        # not the router's logical-token atom pages. Limit only the fields this
+        # layer view actually reads; compressor tails are addressed in int64.
+        read_groups = {
+            cache_pool.arena.plan.field(field_id).group_id
+            for (_, plane), field_id in cache_pool.layer_fields.items()
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4955,3 +4955,66 @@ def test_prefill_indexer_native_architecture(monkeypatch, major, minor, expected
+def _meta_read_capacity_pool(recipe, parents, *, packing_overrides=None):
+    declarations = recipe.groups()
+    packing = {group.group_id: 1 for group, _ in declarations}
+    packing.update(packing_overrides or {})
+    layout = pack(
+        declarations,
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +63/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3591 - perf(graph): reduce CUDA graph memory across DeepSeek V4.1 capture buckets

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3591
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `d28be1af931c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+191/-30，可读 patch 368 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -138,6 +138,7; -2480,6 +2481,20 @@ def leading(self, rows: int) -> V41RowState:; symbols: leading, encoder_replay_view, land_into，涉及 `leading, encoder_replay_view, land_into`；`test/runtime/test_deepseek_v41_model.py` modified +1/-0 (1 lines); hunks: -3597,6 +3597,7 @@ def encoder(ctx):; symbols: encoder，涉及 `encoder`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -138,6 +138,7; -2480,6 +2481,20 @@ def leading(self, rows: int) -> V41RowState:; symbols: leading, encoder_replay_view, land_into
  - `test/runtime/test_deepseek_v41_model.py` modified +1/-0 (1 lines); hunks: -3597,6 +3597,7 @@ def encoder(ctx):; symbols: encoder
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -138,6 +138,7 @@
+    weak_ref_tensor,
@@ -2480,6 +2481,20 @@ def leading(self, rows: int) -> V41RowState:
+    def encoder_replay_view(self) -> V41RowState:
+        """Borrow the activations rewritten by this encoder graph on every replay.
+        Positions, masks and Engram hashes already refer to the runner's inputs.
+        Narrowing consumes the graph-pool tensors before another graph uses the
diff -- test/runtime/test_deepseek_v41_model.py
@@ -3597,6 +3597,7 @@ def encoder(ctx):
+        encoder_state = encoder_state.encoder_replay_view()
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3969 - perf(dsv41): add opt-in BF16 head reduction for the Blackwell MQA indexer

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3969
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` 等 6 个文件；关联提交 `5a719ca502e3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+66/-23，可读 patch 273 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2 (3 lines); hunks: -946,8 +946,7 @@ def forward(; symbols: forward，涉及 `forward`；`tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +26/-7 (33 lines); hunks: -117,6 +117,7 @@ def expand(tensor):; -424,11 +425,26 @@ def _check_selection(scores, ends, selected):; symbols: expand, test_deferred_query_preprocessing_matches_explicit_rope, _check_selection, full_mqa_dtype，涉及 `expand, test_deferred_query_preprocessing_matches_explicit_rope, _check_selection`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +21/-4 (25 lines); hunks: -20,6 +20,7; -101,8 +102,23 @@ def is_native_indexer_available() -> bool:; symbols: is_native_indexer_available, _full_mqa_weights_dtype, _warmup_indexer，涉及 `is_native_indexer_available, _full_mqa_weights_dtype, _warmup_indexer`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +8/-5 (13 lines); hunks: -1,10 +1,13; -17,7 +20,7 @@ view's [0, end) using the padded row stride; dense Full, inclu...。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2 (3 lines); hunks: -946,8 +946,7 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +26/-7 (33 lines); hunks: -117,6 +117,7 @@ def expand(tensor):; -424,11 +425,26 @@ def _check_selection(scores, ends, selected):; symbols: expand, test_deferred_query_preprocessing_matches_explicit_rope, _check_selection, full_mqa_dtype
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +21/-4 (25 lines); hunks: -20,6 +20,7; -101,8 +102,23 @@ def is_native_indexer_available() -> bool:; symbols: is_native_indexer_available, _full_mqa_weights_dtype, _warmup_indexer
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +8/-5 (13 lines); hunks: -1,10 +1,13; -17,7 +20,7 @@ view's [0, end) using the padded row stride; dense Full, inclu...
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +7/-2 (9 lines); hunks: -60,6 +60,7 @@ def _warmup_fp8_fp4_mqa_logits(; -73,7 +74,7 @@ def _warmup_fp8_fp4_mqa_logits(; symbols: _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits, warmup_mqa_logits
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -946,8 +946,7 @@ def forward(
-                # The scorer chooses BF16 sparse or FP32 Full weights, so it
-                # fuses their conversion with RoPE and Q packing in one launch.
+                # The scorer fuses the head-weight conversion with RoPE and Q packing.
diff -- tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py
@@ -117,6 +117,7 @@ def expand(tensor):
+@pytest.mark.usefixtures("full_mqa_dtype")
@@ -424,11 +425,26 @@ def _check_selection(scores, ends, selected):
+@pytest.fixture(
+    params=[torch.float32, torch.bfloat16], ids=["fp32_reduce", "bf16_reduce"]
+)
+def full_mqa_dtype(request, monkeypatch):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -20,6 +20,7 @@
+import os
@@ -101,8 +102,23 @@ def is_native_indexer_available() -> bool:
+@lru_cache(maxsize=1)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +21/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +8/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` modified +7/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +1/-1
  - tests: `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +26/-7
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3892 - feat(dsv41): read Engram shards directly over NVLink within and across engines

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3892
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_dp_collectives.py` 等 7 个文件；关联提交 `3e41a30c5733`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 16 个文件，+906/-299，可读 patch 2122 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102 (387 lines); hunks: -37,6 +37,8; -64,19 +66,29; symbols: _is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc, __post_init__，涉及 `_is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19 (47 lines); hunks: -186,11 +186,11; -2036,9 +2036,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3 (4 lines); hunks: -327,9 +327,7 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__，涉及 `__init__`；`test/runtime/test_deepseek_v41_engram.py` modified +71/-117 (188 lines); hunks: -181,7 +181,8 @@ def _mapping(rank, tp_size, world_size):; -334,7 +335,7 @@ def reduce_local(tensor, group, backend, op):; symbols: _mapping, _weights, reduce_local, __getitem__，涉及 `_mapping, _weights, reduce_local`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102 (387 lines); hunks: -37,6 +37,8; -64,19 +66,29; symbols: _is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc, __post_init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19 (47 lines); hunks: -186,11 +186,11; -2036,9 +2036,7 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3 (4 lines); hunks: -327,9 +327,7 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__
  - `test/runtime/test_deepseek_v41_engram.py` modified +71/-117 (188 lines); hunks: -181,7 +181,8 @@ def _mapping(rank, tp_size, world_size):; -334,7 +335,7 @@ def reduce_local(tensor, group, backend, op):; symbols: _mapping, _weights, reduce_local, __getitem__
  - `test/runtime/test_deepseek_v41_model.py` modified +41/-36 (77 lines); hunks: -617,8 +617,6 @@ def test_empty_decoder_rows_complete_hc_and_preserve_ep_part...; -751,7 +749,7 @@ def scatter(x, group, scattered_num_tokens):; symbols: test_empty_decoder_rows_complete_hc_and_preserve_ep_participation, scatter, test_ordinary_dp_ep_rejects_tensor_parallel_layouts, test_model_constructor_accepts_supported_parallel_layouts
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -37,6 +37,8 @@
+  With an Engram group, every process maps all packed row shards and reads its
+  own query rows directly. Only the local shard is loaded from the checkpoint.
@@ -64,19 +66,29 @@
+import json
+import math
+import time
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -186,11 +186,11 @@
+    EngramGroup,
-    EngramHostAlloc,
+    EngramStorage,
-    resolve_engram_host_layout,
@@ -2036,9 +2036,7 @@ def __init__(
-        host_table: bool,
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -327,9 +327,7 @@ def __init__(self, config, mapping, quant_config, prefix):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +71/-117; `test/runtime/test_deepseek_v41_model.py` modified +41/-36; `test/runtime/test_deepseek_v41_dp_collectives.py` modified +1/-1
  - docs: `docs/design/deepseek-v41-context-parallelism.md` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3599 - perf(graph): enable DeepSeek V4.1 CED prefill graph replay under attention DP

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3599
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `5bb83ea374cc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+1073/-318，可读 patch 2152 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5 (33 lines); hunks: -102,7 +102,7; -1758,7 +1758,9 @@ def forward(; symbols: forward, _v41_hc_post_pre, decoder_rows, dp_prefill_graph_live_counts，涉及 `forward, _v41_hc_post_pre, decoder_rows`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0 (10 lines); hunks: -44,6 +44,7; -3153,6 +3154,15 @@ def indexer_needs_scores(self, layer_id, positions, reque...; symbols: indexer_needs_scores, prefill_graph_scope, begin_indexer_forward，涉及 `indexer_needs_scores, prefill_graph_scope, begin_indexer_forward`；`test/runtime/test_deepseek_v41_model.py` modified +42/-4 (46 lines); hunks: -826,7 +826,18 @@ def test_model_constructor_accepts_supported_parallel_layouts(; -1597,10 +1608,13 @@ class Layer(SimpleNamespace):; symbols: test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer, shifted，涉及 `test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer`；`test/runtime/test_deepseek_v41_inputs.py` modified +26/-7 (33 lines); hunks: -908,7 +908,7 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -1125,7 +1125,8 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views，涉及 `forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5 (33 lines); hunks: -102,7 +102,7; -1758,7 +1758,9 @@ def forward(; symbols: forward, _v41_hc_post_pre, decoder_rows, dp_prefill_graph_live_counts
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0 (10 lines); hunks: -44,6 +44,7; -3153,6 +3154,15 @@ def indexer_needs_scores(self, layer_id, positions, reque...; symbols: indexer_needs_scores, prefill_graph_scope, begin_indexer_forward
  - `test/runtime/test_deepseek_v41_model.py` modified +42/-4 (46 lines); hunks: -826,7 +826,18 @@ def test_model_constructor_accepts_supported_parallel_layouts(; -1597,10 +1608,13 @@ class Layer(SimpleNamespace):; symbols: test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer, shifted
  - `test/runtime/test_deepseek_v41_inputs.py` modified +26/-7 (33 lines); hunks: -908,7 +908,7 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -1125,7 +1125,8 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -102,7 +102,7 @@
-from tokenspeed_kernel.ops.moe import moe_topk
+from tokenspeed_kernel.ops.moe import deep_gemm, moe_topk
@@ -1758,7 +1758,9 @@ def forward(
-            if out.shape[0] == 0 and query_gather is not None:
+            # Zero rows arise from an empty query shard or an idle DP peer's
+            # stage replay; every head-TP rank sees the same row count.
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -44,6 +44,7 @@
+from contextlib import contextmanager
@@ -3153,6 +3154,15 @@ def indexer_needs_scores(self, layer_id, positions, requests, mode) -> bool:
+    @contextmanager
+    def prefill_graph_scope(self):
+        """Use the eager forward's indexer scratch lifetime across graph stages."""
+        self.begin_indexer_forward()
diff -- test/runtime/test_deepseek_v41_model.py
@@ -826,7 +826,18 @@ def test_model_constructor_accepts_supported_parallel_layouts(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +42/-4; `test/runtime/test_deepseek_v41_inputs.py` modified +26/-7
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3642 - perf(attention): keep DeepSeek V4.1 mixed-batch outputs in FP8

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3642
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_fused_decode.py` 等 9 个文件；关联提交 `74347655646d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+630/-128，可读 patch 1179 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29 (135 lines); hunks: -80,6 +80,7; -137,6 +138,7; symbols: warmup_output_projections, prepare_fused_decode, _q_scale_layout, _uses_fused_attention，涉及 `warmup_output_projections, prepare_fused_decode, _q_scale_layout`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45 (98 lines); hunks: -290,26 +290,6 @@ class V41PrefillLayout:; -2531,18 +2511,20 @@ def forward_v41(; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, forward_v41，涉及 `V41PrefillLayout, zeroed_fused_output, V41IndexGeometry`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -186,11 +186,14 @@ def forward_v41(; -218,6 +221,7 @@ def forward_v41(; symbols: forward_v41，涉及 `forward_v41`；`test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24 (301 lines); hunks: -45,7 +45,13; -169,7 +175,7 @@ def _load_decode_projections(attn, *, seed):; symbols: _load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode，涉及 `_load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29 (135 lines); hunks: -80,6 +80,7; -137,6 +138,7; symbols: warmup_output_projections, prepare_fused_decode, _q_scale_layout, _uses_fused_attention
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45 (98 lines); hunks: -290,26 +290,6 @@ class V41PrefillLayout:; -2531,18 +2511,20 @@ def forward_v41(; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -186,11 +186,14 @@ def forward_v41(; -218,6 +221,7 @@ def forward_v41(; symbols: forward_v41
  - `test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24 (301 lines); hunks: -45,7 +45,13; -169,7 +175,7 @@ def _load_decode_projections(attn, *, seed):; symbols: _load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode
  - `test/runtime/test_deepseek_v41_cache.py` modified +40/-17 (57 lines); hunks: -306,10 +306,10 @@ def scatter(values, cache, slots, positions):; -2399,44 +2399,56 @@ def test_gpu_swa_prefill_cross_chunk_matches_full_and_nu...; symbols: scatter, fused_attention, attention, test_gpu_swa_prefill_cross_chunk_matches_full_and_null_is_untouched
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -80,6 +80,7 @@
+    allocate_fp8_output,
@@ -137,6 +138,7 @@
+    scrub_padding_tail,
@@ -1218,8 +1220,8 @@ def warmup_output_projections(self, max_tokens: int) -> None:
-        Decode and pure prefill both read these; the canonical weights stay for
-        every other mode and for the indexer.
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -290,26 +290,6 @@ class V41PrefillLayout:
-def zeroed_fused_output(
-    q: torch.Tensor, groups: int, rows: int
-) -> tuple[torch.Tensor, torch.Tensor]:
-    """Zeroed grouped FP8 attention output in the fused kernel's own layout.
-    Batches of one prefill step fill disjoint rows, so the destination has to
-    match what the kernel returns for one batch. The codes are contiguous
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -186,11 +186,14 @@ def forward_v41(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +49/-1
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24; `test/runtime/test_deepseek_v41_cache.py` modified +40/-17; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +56/-1; `tokenspeed-kernel/test/nvidia/ops/test_dsv41_fused_decode.py` modified +31/-3
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv41_fused_decode.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3980 - perf(k3.1): faster DSA prefill top-k and MXFP4 MoE prefill stage 1 on gfx950

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3980
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `9bdb146b8c2d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 24 个文件，+1815/-234，可读 patch 3161 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -1012,6 +1012,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward，涉及 `forward`；`python/tokenspeed/runtime/execution/model_executor.py` modified +45/-22 (67 lines); hunks: -40,6 +40,7; -88,6 +89,7; symbols: _extra_eager_extend_warmup_tokens, _last_packed_token_rows, _warm_kernels, _warm_extend，涉及 `_extra_eager_extend_warmup_tokens, _last_packed_token_rows, _warm_kernels`；`python/tokenspeed/runtime/models/glm5.py` modified +29/-3 (32 lines); hunks: -198,6 +198,11 @@ class GlmDsaPrefillTopK:; -987,6 +992,7 @@ def _compute_prefill_topk_indices(; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices, _select_prefill_topk_rows，涉及 `GlmDsaPrefillTopK, _compute_prefill_topk_indices, _select_prefill_topk_rows`；`python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6 (19 lines); hunks: -5414,14 +5414,13 @@ def _dspark_capture_stream(; -5542,9 +5541,10 @@ def capture_tap(layer_idx: int) -> None:; symbols: _dspark_capture_stream, _sharded_residual_stream, capture_tap，涉及 `_dspark_capture_stream, _sharded_residual_stream, capture_tap`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -1012,6 +1012,9 @@ def forward(ctx, input_ids, positions, **kwargs):; symbols: forward
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +45/-22 (67 lines); hunks: -40,6 +40,7; -88,6 +89,7; symbols: _extra_eager_extend_warmup_tokens, _last_packed_token_rows, _warm_kernels, _warm_extend
  - `python/tokenspeed/runtime/models/glm5.py` modified +29/-3 (32 lines); hunks: -198,6 +198,11 @@ class GlmDsaPrefillTopK:; -987,6 +992,7 @@ def _compute_prefill_topk_indices(; symbols: GlmDsaPrefillTopK, _compute_prefill_topk_indices, _select_prefill_topk_rows
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6 (19 lines); hunks: -5414,14 +5414,13 @@ def _dspark_capture_stream(; -5542,9 +5541,10 @@ def capture_tap(layer_idx: int) -> None:; symbols: _dspark_capture_stream, _sharded_residual_stream, capture_tap
  - `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +9/-2 (11 lines); hunks: -295,10 +295,14 @@ class HistoryPrefillPlan:; -1640,8 +1644,9 @@ def _plan_history_prefill(; symbols: HistoryPrefillPlan, _make_dense_leaf, _plan_history_prefill, _upload_history_plan
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -1012,6 +1012,9 @@ def forward(ctx, input_ids, positions, **kwargs):
+        disable_prefill_graph=False,
+        prefill_graph_max_tokens=7,
+        prefill_graph_capture_sizes=None,
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -40,6 +40,7 @@
+    extra_warmup_forward_rows,
@@ -88,6 +89,7 @@
+    get_prefill_token_buckets,
@@ -170,6 +172,15 @@
+def _extra_eager_extend_warmup_tokens(
+    config: ModelExecutorConfig, max_num_tokens: int
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -198,6 +198,11 @@ class GlmDsaPrefillTopK:
+    # Each row's request, and the page table and page size kv_workspace_slots
+    # was built from, which the slot conversion reads instead.
+    row_requests: torch.Tensor | None = None
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/execution/model_executor.py` modified +45/-22; `python/tokenspeed/runtime/models/glm5.py` modified +29/-3; `python/tokenspeed/runtime/models/kimi_k3.py` modified +13/-6; `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +9/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsa/sparse_mla.py` modified +717/-53; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +257/-75
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3821 - feat(kda): index retained decode records by execution slot

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3821
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `4d2e824cccb1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 48 个文件，+1370/-414，可读 patch 3767 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -97,6 +97,9 @@ def _op(states, rids, slots, lengths, prefixes, replays, overr...; symbols: _op，涉及 `_op`；`python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +84/-76 (160 lines); hunks: -164,9 +164,10 @@ class KdaAttnBackend(CapacityPrefillBackend):; -181,10 +182,8 @@ class KdaAttnBackend(CapacityPrefillBackend):; symbols: KdaAttnBackend, __init__, _reset_replay_state，涉及 `KdaAttnBackend, __init__, _reset_replay_state`；`python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kda.py` modified +19/-14 (33 lines); hunks: -18,7 +18,7; -71,7 +71,7 @@ def kda_state_fields(; symbols: kda_state_fields, kda_history_capacity, _kda_layer_count, kda_request_slot_bytes，涉及 `kda_state_fields, kda_history_capacity, _kda_layer_count`；`python/tokenspeed/runtime/layers/attention/backends/base.py` modified +18/-8 (26 lines); hunks: -361,19 +361,29 @@ def bind_request_stop_flags(; symbols: bind_request_stop_flags, bind_execution_slots, reset_execution_workspace, fold_deferred_state，涉及 `bind_request_stop_flags, bind_execution_slots, reset_execution_workspace`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0 (3 lines); hunks: -97,6 +97,9 @@ def _op(states, rids, slots, lengths, prefixes, replays, overr...; symbols: _op
  - `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +84/-76 (160 lines); hunks: -164,9 +164,10 @@ class KdaAttnBackend(CapacityPrefillBackend):; -181,10 +182,8 @@ class KdaAttnBackend(CapacityPrefillBackend):; symbols: KdaAttnBackend, __init__, _reset_replay_state
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kda.py` modified +19/-14 (33 lines); hunks: -18,7 +18,7; -71,7 +71,7 @@ def kda_state_fields(; symbols: kda_state_fields, kda_history_capacity, _kda_layer_count, kda_request_slot_bytes
  - `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +18/-8 (26 lines); hunks: -361,19 +361,29 @@ def bind_request_stop_flags(; symbols: bind_request_stop_flags, bind_execution_slots, reset_execution_workspace, fold_deferred_state
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +15/-0 (15 lines); hunks: -872,6 +872,8 @@ def __init__(; -1046,6 +1048,12 @@ def forget_served_inputs(self) -> None:; symbols: __init__, forget_served_inputs, release_graphs, execute_forward_op
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -97,6 +97,9 @@ def _op(states, rids, slots, lengths, prefixes, replays, overrides):
+        # A fused node's execution slot is the request row.
+        execution_slots=slots,
+        execution_slot_fresh=[i < len(prefixes) for i in range(len(rids))],
diff -- python/tokenspeed/runtime/layers/attention/backends/state/kda.py
@@ -164,9 +164,10 @@ class KdaAttnBackend(CapacityPrefillBackend):
-    Active requests keep FP32 replay records in their own request slots,
-    outside the cache arena, and one accepted count per slot that every layer
-    shares; cache pages hold only dense checkpoints. A decode commit only
+    Executing requests keep FP32 replay records and one shared accepted count
+    per execution slot (``bind_execution_slots``), outside the cache arena, so
+    the workspace scales with ``max_bs`` rather than resident requests; cache
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kda.py
@@ -18,7 +18,7 @@
-"""KDA checkpoint fields and request-slot decode workspace."""
+"""KDA checkpoint fields and execution-slot decode workspace."""
@@ -71,7 +71,7 @@ def kda_state_fields(
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +3/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/state/kda.py` modified +84/-76; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kda.py` modified +19/-14; `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +18/-8; `python/tokenspeed/runtime/execution/model_executor.py` modified +15/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +1/-1; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3872 - perf(attention): capture DeepSeek V4.1 prefill projections and KV writes

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3872
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py` 等 13 个文件；关联提交 `832bc8b74b72`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 20 个文件，+1785/-313，可读 patch 3076 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48 (422 lines); hunks: -43,15 +43,22; -149,6 +156,105 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillStage, __init__, decoder_swa_current，涉及 `V41Metadata, V41PrefillStage, __init__`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78 (396 lines); hunks: -51,16 +51,12; -149,6 +145,9; symbols: forward, query_from_projections, _write_global_kv，涉及 `forward, query_from_projections, _write_global_kv`；`test/runtime/test_deepseek_v41_attention.py` modified +207/-1 (208 lines); hunks: -24,6 +24,17; -42,7 +53,12; symbols: prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv, staged，涉及 `prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +144/-15 (159 lines); hunks: -22,6 +22,7; -762,15 +763,42 @@ def _score(q, weights, cache, slots, process_group):; symbols: _score, _index_inputs, _index_topk_outputs, _swa_rope_insert，涉及 `_score, _index_inputs, _index_topk_outputs`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48 (422 lines); hunks: -43,15 +43,22; -149,6 +156,105 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillStage, __init__, decoder_swa_current
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78 (396 lines); hunks: -51,16 +51,12; -149,6 +145,9; symbols: forward, query_from_projections, _write_global_kv
  - `test/runtime/test_deepseek_v41_attention.py` modified +207/-1 (208 lines); hunks: -24,6 +24,17; -42,7 +53,12; symbols: prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv, staged
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +144/-15 (159 lines); hunks: -22,6 +22,7; -762,15 +763,42 @@ def _score(q, weights, cache, slots, process_group):; symbols: _score, _index_inputs, _index_topk_outputs, _swa_rope_insert
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +117/-10 (127 lines); hunks: -53,6 +53,7; -67,6 +68,8; symbols: index_key_norm_rope_scatter, index_query_rope_quant, swa_rope_scatter
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -43,15 +43,22 @@
+import weakref
+from tokenspeed_kernel.workspace import retain_for_capture
+from tokenspeed.runtime.execution.breakable_cuda_graph import (
+    BreakableCapture,
+    break_point,
+    scrub_padding_tail,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -51,16 +51,12 @@
-The forward is four stages on one path -- ``encoder_forward`` (embedding and
-the layers below the candidate source, one row per token), ``narrowing_forward``
-(the candidate source layer: all rows in, the decoder view's rows out),
-``decoder_forward`` (the remaining layers and the final norm on the narrowed
-rows) and ``finish_forward`` (the sampled-row gather and the DSpark row
-report). ``forward`` composes them; the prefill graph replays the first and
diff -- test/runtime/test_deepseek_v41_attention.py
@@ -24,6 +24,17 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +144/-15; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +117/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +69/-21
  - tests: `test/runtime/test_deepseek_v41_attention.py` modified +207/-1; `test/runtime/test_deepseek_v41_model.py` modified +92/-1; `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +72/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3917 - perf(dsv41,kernel): eliminate serving-time Triton JIT specializations and warmup gaps

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3917
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`；关联提交 `baa2b46ba67b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+414/-22，可读 patch 638 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +125/-0 (125 lines); hunks: -2825,3 +2825,128 @@ def select(; symbols: select, test_dspark_rows_reuses_compilation_across_strides_and_pools, test_normalize_candidate_blocks_warmup_covers_all_block_buckets, run_normalize，涉及 `select, test_dspark_rows_reuses_compilation_across_strides_and_pools, test_normalize_candidate_blocks_warmup_covers_all_block_buckets`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +32/-11 (43 lines); hunks: -38,6 +38,7; -528,23 +529,26 @@ def triton_dsv41_index_query_rope_quant(; symbols: triton_dsv41_index_query_rope_quant, _global_rope_scatter, triton_dsv41_global_rope_scatter，涉及 `triton_dsv41_index_query_rope_quant, _global_rope_scatter, triton_dsv41_global_rope_scatter`；`tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +36/-0 (36 lines); hunks: -549,3 +549,39 @@ def test_rope_inplace_rotates_every_head_tail_exactly(heads...; symbols: test_rope_inplace_rotates_every_head_tail_exactly, test_global_rope_scatter_warmup_covers_warps_and_strides，涉及 `test_rope_inplace_rotates_every_head_tail_exactly, test_global_rope_scatter_warmup_covers_warps_and_strides`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +10/-1 (11 lines); hunks: -28,6 +28,7; -442,7 +443,7 @@ def _sparse_geometry(; symbols: _sparse_geometry，涉及 `_sparse_geometry`。
- 代码 diff 细节:
  - `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +125/-0 (125 lines); hunks: -2825,3 +2825,128 @@ def select(; symbols: select, test_dspark_rows_reuses_compilation_across_strides_and_pools, test_normalize_candidate_blocks_warmup_covers_all_block_buckets, run_normalize
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +32/-11 (43 lines); hunks: -38,6 +38,7; -528,23 +529,26 @@ def triton_dsv41_index_query_rope_quant(; symbols: triton_dsv41_index_query_rope_quant, _global_rope_scatter, triton_dsv41_global_rope_scatter
  - `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +36/-0 (36 lines); hunks: -549,3 +549,39 @@ def test_rope_inplace_rotates_every_head_tail_exactly(heads...; symbols: test_rope_inplace_rotates_every_head_tail_exactly, test_global_rope_scatter_warmup_covers_warps_and_strides
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +10/-1 (11 lines); hunks: -28,6 +28,7; -442,7 +443,7 @@ def _sparse_geometry(; symbols: _sparse_geometry
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-2 (6 lines); hunks: -2043,7 +2043,9 @@ def _dspark_row_value(; -2090,7 +2092,7 @@ def _dspark_rows_kernel(; symbols: _dspark_row_value, _dspark_rows_kernel
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41.py
@@ -2825,3 +2825,128 @@ def select(
+def test_dspark_rows_reuses_compilation_across_strides_and_pools(device):
+    """Varying tensor strides and window pool sizes must not recompile."""
+    torch.manual_seed(41)
+    weight = (torch.rand(512, device=device) + 0.5).to(torch.bfloat16)
+    table = _rope_table(device)
+    values = torch.randn(4, 512, device=device, dtype=torch.bfloat16)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py
@@ -38,6 +38,7 @@
+from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup
@@ -528,23 +529,26 @@ def triton_dsv41_index_query_rope_quant(
-@triton.jit(do_not_specialize=["NP"])
+@triton.jit(
+    do_not_specialize=["NP", "X0", "POS0", "CS0", "C0", "C1", "S0"],
+)
diff -- tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py
@@ -549,3 +549,39 @@ def test_rope_inplace_rotates_every_head_tail_exactly(heads, dim, strided):
```

- 提取文件（未人工审阅）:
  - tests: `tokenspeed-kernel/test/ops/test_attention_dsv41.py` modified +125/-0; `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py` modified +36/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +32/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +10/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +4/-2
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/ops/test_attention_dsv41.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41_rope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3922 - perf(v41,cache): eliminate layerwise L2 transfer, compressor, and MegaMHC serving JITs

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3922
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `638da8bcb593`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+530/-6，可读 patch 634 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0 (201 lines); hunks: -114,6 +114,7; -772,6 +773,183 @@ def _max_forward_tokens() -> int:; symbols: _max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts, _alloc_mega_mhc_warmup_inputs，涉及 `_max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts`；`test/runtime/test_deepseek_v41_model.py` modified +131/-0 (131 lines); hunks: -51,6 +51,7; -5115,3 +5116,133 @@ def fuse(plan, layer, *tensors):; symbols: fuse, _TinyCompressorAndLayerWarmupModel, __init__, post_load_weights，涉及 `fuse, _TinyCompressorAndLayerWarmupModel, __init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0 (201 lines); hunks: -114,6 +114,7; -772,6 +773,183 @@ def _max_forward_tokens() -> int:; symbols: _max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts, _alloc_mega_mhc_warmup_inputs
  - `test/runtime/test_deepseek_v41_model.py` modified +131/-0 (131 lines); hunks: -51,6 +51,7; -5115,3 +5116,133 @@ def fuse(plan, layer, *tensors):; symbols: fuse, _TinyCompressorAndLayerWarmupModel, __init__, post_load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -114,6 +114,7 @@
+from tokenspeed_kernel.ops.tuning import kernel_warmup
@@ -772,6 +773,183 @@ def _max_forward_tokens() -> int:
+def _warmup_compressors(
+    compressors: list[DeepseekV41Compressor], max_tokens: int
+) -> None:
+    """Precompile dsv4_linear_fp32 variants for ratio-2 KV compressors."""
diff -- test/runtime/test_deepseek_v41_model.py
@@ -51,6 +51,7 @@
+    dsv4_linear_fp32,
@@ -5115,3 +5116,133 @@ def fuse(plan, layer, *tensors):
+class _TinyCompressorAndLayerWarmupModel(BaseCausalLM):
+    """Real compressor and decoder layer behind V4.1 post_quant_warmup."""
+    def __init__(self, config):
+        mapping = _mapping(0, 1, 1)
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +131/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3891 - perf(dsv41): declare layer_accesses_wait_for_load on DeepseekV41CachePool

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3891
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`；关联提交 `eeb2dbc8e180`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+706/-17，可读 patch 770 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -21,6 +21,7; -46,6 +47,14 @@ class DeepseekV41CachePool(CachePool):; symbols: DeepseekV41CachePool, __init__，涉及 `DeepseekV41CachePool, __init__`；`test/runtime/test_deepseek_v41_cache.py` modified +689/-9 (698 lines); hunks: -20,8 +20,9; -1676,25 +1677,704 @@ def test_owner_topology_and_reject_invalid_recipes():; symbols: test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker, wait_for_layer，涉及 `test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -21,6 +21,7; -46,6 +47,14 @@ class DeepseekV41CachePool(CachePool):; symbols: DeepseekV41CachePool, __init__
  - `test/runtime/test_deepseek_v41_cache.py` modified +689/-9 (698 lines); hunks: -20,8 +20,9; -1676,25 +1677,704 @@ def test_owner_topology_and_reject_invalid_recipes():; symbols: test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker, wait_for_layer
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py
@@ -21,6 +21,7 @@
+from typing import ClassVar
@@ -46,6 +47,14 @@ class DeepseekV41CachePool(CachePool):
+    #: Every cache read and write in DeepseekV41AttentionBackend and
+    #: DeepseekV41DSparkModel reaches arena views through ``swa``,
+    #: ``global_kv``, ``index_k``, ``compressor_tail``, ``dspark_kv``, or the
+    #: ``get_*_buffer`` methods, all of which route through ``_field`` and call
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -20,8 +20,9 @@
-from dataclasses import replace
+from dataclasses import dataclass, replace
+from typing import Any, Callable, NamedTuple
@@ -1676,25 +1677,704 @@ def test_owner_topology_and_reject_invalid_recipes():
-    tracker = Mock()
-    pool.layerwise_load_tracker = tracker
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +689/-9
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3877 - perf(engram): canonicalize host MXFP8 table in place to skip per-step requantization

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3877
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `9285fd73239f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 8 个文件，+1020/-83，可读 patch 1377 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +117/-0 (117 lines); hunks: -889,6 +889,8 @@ def __init__(; -1077,6 +1079,7 @@ def _copy_rows(; symbols: __init__, _copy_rows, weight_loader, load_sharded，涉及 `__init__, _copy_rows, weight_loader`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +19/-0 (19 lines); hunks: -190,6 +190,7; -3042,6 +3043,11 @@ def __init__(; symbols: __init__, post_load_weights, post_quant_warmup，涉及 `__init__, post_load_weights, post_quant_warmup`；`test/runtime/test_deepseek_v41_engram.py` modified +216/-0 (216 lines); hunks: -682,6 +682,222 @@ def test_cuda_host_table_feeds_wkv_its_mxfp8_rows(alloc):; symbols: test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_host_table_prepare_mxfp8_rows_canonicalizes_in_place, _DummySlice, get_shape，涉及 `test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_host_table_prepare_mxfp8_rows_canonicalizes_in_place, _DummySlice`；`test/runtime/test_deepseek_v41_model.py` modified +3/-0 (3 lines); hunks: -426,6 +426,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -2850,6 +2851,8 @@ def __init__(self, config):; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, __init__, post_load_weights，涉及 `test_lm_head_checkpoint_and_logits_follow_model_dtype, __init__, post_load_weights`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +117/-0 (117 lines); hunks: -889,6 +889,8 @@ def __init__(; -1077,6 +1079,7 @@ def _copy_rows(; symbols: __init__, _copy_rows, weight_loader, load_sharded
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +19/-0 (19 lines); hunks: -190,6 +190,7; -3042,6 +3043,11 @@ def __init__(; symbols: __init__, post_load_weights, post_quant_warmup
  - `test/runtime/test_deepseek_v41_engram.py` modified +216/-0 (216 lines); hunks: -682,6 +682,222 @@ def test_cuda_host_table_feeds_wkv_its_mxfp8_rows(alloc):; symbols: test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_host_table_prepare_mxfp8_rows_canonicalizes_in_place, _DummySlice, get_shape
  - `test/runtime/test_deepseek_v41_model.py` modified +3/-0 (3 lines); hunks: -426,6 +426,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -2850,6 +2851,8 @@ def __init__(self, config):; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, __init__, post_load_weights
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -889,6 +889,8 @@ def __init__(
+        self._shared_host = shared_host
+        self._mxfp8_canonical = False
@@ -1077,6 +1079,7 @@ def _copy_rows(
+        self._mxfp8_canonical = False
@@ -1119,6 +1122,11 @@ def load_sharded(self, parameter_name: str, tensor_slice, chunk_rows: int) -> No
+        # Clear on every rank, including followers that skip the host copy:
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -190,6 +190,7 @@
+    EngramHostAlloc,
@@ -3042,6 +3043,11 @@ def __init__(
+        self.engram_host_layout: str | None = (
+            engram_storage.layout
+            if isinstance(engram_storage, EngramHostAlloc)
+            else None
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -682,6 +682,222 @@ def test_cuda_host_table_feeds_wkv_its_mxfp8_rows(alloc):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +117/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +19/-0
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +216/-0; `test/runtime/test_deepseek_v41_model.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3912 - feat(moe): support online EPLB for DeepSeek V4.1 and DSpark

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3912
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_dspark.py` 等 7 个文件；关联提交 `9304cff1ca6a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 48 个文件，+1824/-429，可读 patch 4205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23 (82 lines); hunks: -25,7 +25,7; -38,14 +38,19; symbols: __init__, warmup, _routing_inputs, _forward_routed_experts，涉及 `__init__, warmup, _routing_inputs`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9 (57 lines); hunks: -197,7 +197,10; -3012,6 +3015,7 @@ def __init__(; symbols: __init__, _project_logits, DeepseekV41ForCausalLM, routed_experts_weights_of_layer，涉及 `__init__, _project_logits, DeepseekV41ForCausalLM`；`python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -550,6 +550,8 @@ class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, T...; symbols: DeepseekV41ForCausalLMDSpark, configure_target，涉及 `DeepseekV41ForCausalLMDSpark, configure_target`；`test/runtime/test_deepseek_v41_model.py` modified +157/-4 (161 lines); hunks: -425,6 +425,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -4112,12 +4113,11 @@ def test_moe_intermediate_alignment(; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model, test_checkpoint_rejects_duplicate_alias_and_shapes，涉及 `test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23 (82 lines); hunks: -25,7 +25,7; -38,14 +38,19; symbols: __init__, warmup, _routing_inputs, _forward_routed_experts
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9 (57 lines); hunks: -197,7 +197,10; -3012,6 +3015,7 @@ def __init__(; symbols: __init__, _project_logits, DeepseekV41ForCausalLM, routed_experts_weights_of_layer
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -550,6 +550,8 @@ class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, T...; symbols: DeepseekV41ForCausalLMDSpark, configure_target
  - `test/runtime/test_deepseek_v41_model.py` modified +157/-4 (161 lines); hunks: -425,6 +425,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -4112,12 +4113,11 @@ def test_moe_intermediate_alignment(; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model, test_checkpoint_rejects_duplicate_alias_and_shapes
  - `test/runtime/test_deepseek_v41_dspark.py` modified +42/-6 (48 lines); hunks: -76,6 +76,7; -1121,11 +1122,9 @@ def window_slots(group_id, start_pos, request_indices):; symbols: window_slots, test_checkpoint_model_config_and_no_draft_paged_attention, dspark_checkpoint_dir, test_online_eplb_draft_choice
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -25,7 +25,7 @@
-from tokenspeed_kernel.ops.moe import moe_topk
+from tokenspeed_kernel.ops.moe import EplbDispatch, moe_topk
@@ -38,14 +38,19 @@
+    ExpertLocationDispatchInfo,
+    record_expert_load,
+    topk_ids_logical_to_physical,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -197,7 +197,10 @@
-from tokenspeed.runtime.moe.expert_location import ModelConfigForExpertLocation
+from tokenspeed.runtime.moe.expert_location import (
+    ModelConfigForExpertLocation,
+    get_global_expert_location_metadata,
+)
@@ -3012,6 +3015,7 @@ def __init__(
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -550,6 +550,8 @@ class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, TargetCaptureConfigur
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +16/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +157/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +42/-6; `test/runtime/test_deepseek_v4_config.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4081 - perf(deepseek-v41): fuse decode mHC boundaries with packed CuTe

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4081
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`；关联提交 `55dd6c77925a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+1708/-9，可读 patch 1911 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1 (66 lines); hunks: -107,6 +107,8; -116,6 +118,7; symbols: finish, _v41_hc_post_pre, DeepseekV41DecoderLayer，涉及 `finish, _v41_hc_post_pre, DeepseekV41DecoderLayer`；`test/runtime/test_deepseek_v41_model.py` modified +143/-2 (145 lines); hunks: -1178,12 +1178,12 @@ def test_scale_expansion_then_tp_and_merged_sharding():; -1589,6 +1589,8 @@ class Layer(SimpleNamespace):; symbols: test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer, record_scope，涉及 `test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer`；`test/runtime/test_deepseek_v41_dspark.py` modified +20/-5 (25 lines); hunks: -35,6 +35,7; -63,6 +64,7; symbols: _registered_here, test_draft_forward_graph_and_context_seeding，涉及 `_registered_here, test_draft_forward_graph_and_context_seeding`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1 (66 lines); hunks: -107,6 +107,8; -116,6 +118,7; symbols: finish, _v41_hc_post_pre, DeepseekV41DecoderLayer
  - `test/runtime/test_deepseek_v41_model.py` modified +143/-2 (145 lines); hunks: -1178,12 +1178,12 @@ def test_scale_expansion_then_tp_and_merged_sharding():; -1589,6 +1589,8 @@ class Layer(SimpleNamespace):; symbols: test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer, record_scope
  - `test/runtime/test_deepseek_v41_dspark.py` modified +20/-5 (25 lines); hunks: -35,6 +35,7; -63,6 +64,7; symbols: _registered_here, test_draft_forward_graph_and_context_seeding
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -107,6 +107,8 @@
+    prepare_mhc_decode_weight,
+    try_mhc_decode_boundary,
@@ -116,6 +118,7 @@
+from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
@@ -2385,12 +2388,18 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:
+_MHC_ATTN_MAX_ROWS = 16
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1178,12 +1178,12 @@ def test_scale_expansion_then_tp_and_merged_sharding():
-def _complete_layer(layer, *args):
+def _complete_layer(layer, *args, pending_post=None):
-        pending_post=None,
+        pending_post=pending_post,
@@ -1589,6 +1589,8 @@ class Layer(SimpleNamespace):
+        hc_attn_packed_weight=None,
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -35,6 +35,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +143/-2; `test/runtime/test_deepseek_v41_dspark.py` modified +20/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4094 - perf(gfx950): faster GLM-5.3 DSA decode attention and MLA prologue

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4094
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `eb83435e622c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+2567/-170，可读 patch 3416 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +312/-0 (312 lines); hunks: -3020,10 +3020,18 @@ def pack_index_queries(values):; -3206,6 +3214,310 @@ def index_k_layernorm_scatter_and_pack_query(; symbols: pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query, _absorb_query_rows，涉及 `pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py` modified +4/-2 (6 lines); hunks: -50,8 +50,10。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +312/-0 (312 lines); hunks: -3020,10 +3020,18 @@ def pack_index_queries(values):; -3206,6 +3214,310 @@ def index_k_layernorm_scatter_and_pack_query(; symbols: pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query, _absorb_query_rows
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py` modified +4/-2 (6 lines); hunks: -50,8 +50,10
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3020,10 +3020,18 @@ def pack_index_queries(values):
+# Absorption tiles of the fused index-K write (mla_query_absorb_folds).
+# Absorption tiles of the absorbing MLA prologue (mla_absorb_rope_set_kv_buffer)
+# and the rows it takes: 32x64 tiles beat 16x16 ones, and the standalone bmm
+# then prologue up to 1024 rows, with the same bytes; at 2048 the bmm is
+# faster.
+_ABSORB_PROLOGUE_BLOCK_M = 32
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py
@@ -50,8 +50,10 @@
-# Above this the one-launch write loses to the composite (measured at 16-64 heads).
-_MLA_MAX_TOKEN_HEADS = 2048 * 16
+# On NVIDIA the one-launch write loses to the composite above this (measured
+# at 16-64 heads). On AMD it wins at every size measured (1-16K tokens x 8-64
+# heads), so a prefill chunk takes it too.
+_MLA_MAX_TOKEN_HEADS = 2048 * 16 if current_platform().is_nvidia else 2**31 - 1
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +312/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #3844 - fix(l2): fence pending L2 transfer streams before MegaMoE forwards

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3844
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`；关联提交 `34eeece3a13b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 20 个文件，+956/-119，可读 patch 1871 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_cache.py` modified +5/-1 (6 lines); hunks: -2043,7 +2043,11 @@ def _build_v41_replay_harness(*, declared: bool, bucket:...; symbols: _build_v41_replay_harness，涉及 `_build_v41_replay_harness`；`test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -1241,6 +1241,7 @@ def execute(forward_op, sampling_params_list, **kwargs):; symbols: execute，涉及 `execute`；`python/tokenspeed/runtime/cache/l2/executor.py` modified +156/-46 (202 lines); hunks: -56,7 +56,7; -686,9 +686,13 @@ def __init__(; symbols: __init__, _allocate_npu_staging, submit_write_backs，涉及 `__init__, _allocate_npu_staging, submit_write_backs`；`python/tokenspeed/runtime/execution/device.py` modified +58/-2 (60 lines); hunks: -445,7 +445,25 @@ def __init__(; -478,6 +496,9 @@ def __init__(; symbols: __init__, bind_forward_thread, execute，涉及 `__init__, bind_forward_thread, execute`。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_cache.py` modified +5/-1 (6 lines); hunks: -2043,7 +2043,11 @@ def _build_v41_replay_harness(*, declared: bool, bucket:...; symbols: _build_v41_replay_harness
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0 (1 lines); hunks: -1241,6 +1241,7 @@ def execute(forward_op, sampling_params_list, **kwargs):; symbols: execute
  - `python/tokenspeed/runtime/cache/l2/executor.py` modified +156/-46 (202 lines); hunks: -56,7 +56,7; -686,9 +686,13 @@ def __init__(; symbols: __init__, _allocate_npu_staging, submit_write_backs
  - `python/tokenspeed/runtime/execution/device.py` modified +58/-2 (60 lines); hunks: -445,7 +445,25 @@ def __init__(; -478,6 +496,9 @@ def __init__(; symbols: __init__, bind_forward_thread, execute
  - `python/tokenspeed/runtime/cache/shared_l2/executor.py` modified +8/-0 (8 lines); hunks: -349,6 +349,14 @@ def submit_load_backs(self, cache_ops: Sequence, *, prerequ...; symbols: submit_load_backs, fence_pending_transfers, shutdown
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -2043,7 +2043,11 @@ def _build_v41_replay_harness(*, declared: bool, bucket: int) -> _V41ReplayHarne
-    handle = DeviceHandle(device_executor, host_cache_executor=executor)
+    handle = DeviceHandle(
+        device_executor,
+        host_cache_executor=executor,
+        fence_l2_transfers_before_forward=False,
+    )
diff -- test/runtime/test_deepseek_v41_inputs.py
@@ -1241,6 +1241,7 @@ def execute(forward_op, sampling_params_list, **kwargs):
+        fence_l2_transfers_before_forward=False,
diff -- python/tokenspeed/runtime/cache/l2/executor.py
@@ -56,7 +56,7 @@
-from typing import NamedTuple
+from typing import Any, NamedTuple
@@ -686,9 +686,13 @@ def __init__(
-        # fences nothing and never holds up the round. An L2
-        # load's consumers are fenced per layer by the tracker events; a
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +5/-1; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/cache/l2/executor.py` modified +156/-46; `python/tokenspeed/runtime/execution/device.py` modified +58/-2; `python/tokenspeed/runtime/cache/shared_l2/executor.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_inputs.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4211 - refactor(kernel): remove the legacy dsv4 attention package

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4211
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/__init__.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/dense_prefill.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx1250/attention/dsv41/selected.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/__init__.py` 等 22 个文件；关联提交 `072033ccad79`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+809/-954，可读 patch 2832 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -50,7 +50,7；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` removed +0/-177 (177 lines); hunks: -1,177 +0,0; symbols: _cache_row_bytes, _mxfp4_cache_view, _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits，涉及 `_cache_row_bytes, _mxfp4_cache_view, _warmup_fp8_fp4_mqa_logits`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` removed +0/-171 (171 lines); hunks: -1,171 +0,0; symbols: _attention_format_signature, dsv4_prefill，涉及 `_attention_format_signature, dsv4_prefill`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_dense_prefill.py` renamed +104/-29 (133 lines); hunks: -18,16 +18,16; -43,11 +43,11 @@ def _reference(; symbols: _reference, test_gluon_dsv4_prefill_matches_reference, test_gluon_dsv41_dense_prefill_matches_reference，涉及 `_reference, test_gluon_dsv4_prefill_matches_reference, test_gluon_dsv41_dense_prefill_matches_reference`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -50,7 +50,7
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` removed +0/-177 (177 lines); hunks: -1,177 +0,0; symbols: _cache_row_bytes, _mxfp4_cache_view, _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` removed +0/-171 (171 lines); hunks: -1,171 +0,0; symbols: _attention_format_signature, dsv4_prefill
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_dense_prefill.py` renamed +104/-29 (133 lines); hunks: -18,16 +18,16; -43,11 +43,11 @@ def _reference(; symbols: _reference, test_gluon_dsv4_prefill_matches_reference, test_gluon_dsv41_dense_prefill_matches_reference
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +124/-4 (128 lines); hunks: -25,11 +25,8; -99,6 +96,129; symbols: _warmup_fp8_fp4_mqa_logits, _warmup_fp8_fp4_paged_mqa_logits, warmup_mqa_logits, is_native_indexer_available
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -50,7 +50,7 @@
-from tokenspeed_kernel.ops.attention.dsv4._triton.dcp import normalize_dcp_partials
+from tokenspeed_kernel.ops.attention.mla._triton.dcp import normalize_dcp_partials
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py
@@ -1,177 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
-# of this software and associated documentation files (the "Software"), to deal
-# in the Software without restriction, including without limitation the rights
-# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py
@@ -1,171 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
-# of this software and associated documentation files (the "Software"), to deal
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/deep_gemm.py` removed +0/-177; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` removed +0/-171; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +124/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +126/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/gluon.py` removed +0/-101
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_dense_prefill.py` renamed +104/-29
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_dense_prefill.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4224 - perf(dsv41): keep gfx950 decode collectives on Iris

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4224
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py`, `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py`；关联提交 `f1caf1f420aa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+1109/-30，可读 patch 1315 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7 (220 lines); hunks: -69,7 +69,7; -762,6 +762,24 @@ def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm:...; symbols: _v41_hc_input, _decode_all_reduce_rows, _decode_requests, _max_forward_tokens，涉及 `_v41_hc_input, _decode_all_reduce_rows, _decode_requests`；`python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11 (42 lines); hunks: -18,9 +18,13; -60,9 +64,13 @@ def dspark_greedy_workspace(; symbols: dspark_greedy_workspace, sample_dspark_block_greedy，涉及 `dspark_greedy_workspace, sample_dspark_block_greedy`；`test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` added +554/-0 (554 lines); hunks: -0,0 +1,554; symbols: _shard_heads, _walk_inputs, _argmax_inputs, _kernel_names，涉及 `_shard_heads, _walk_inputs, _argmax_inputs`；`test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: _mapping, v41, backend, test_dspark_c32_prepares_one_shared_group，涉及 `_mapping, v41, backend`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7 (220 lines); hunks: -69,7 +69,7; -762,6 +762,24 @@ def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm:...; symbols: _v41_hc_input, _decode_all_reduce_rows, _decode_requests, _max_forward_tokens
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11 (42 lines); hunks: -18,9 +18,13; -60,9 +64,13 @@ def dspark_greedy_workspace(; symbols: dspark_greedy_workspace, sample_dspark_block_greedy
  - `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` added +554/-0 (554 lines); hunks: -0,0 +1,554; symbols: _shard_heads, _walk_inputs, _argmax_inputs, _kernel_names
  - `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` added +239/-0 (239 lines); hunks: -0,0 +1,239; symbols: _mapping, v41, backend, test_dspark_c32_prepares_one_shared_group
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -69,7 +69,7 @@
-from weakref import WeakValueDictionary
+from weakref import WeakKeyDictionary, WeakValueDictionary
@@ -762,6 +762,24 @@ def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm: RMSNorm) -> torch.Te
+def _decode_all_reduce_rows() -> int:
+    """Rows of the largest decode or verify forward: the batch bound times
+    the verify width, which also bounds the DSpark draft's query rows."""
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
@@ -18,9 +18,13 @@
+from tokenspeed_kernel.platform import current_platform
-from tokenspeed.runtime.distributed.comm_ops import all_gather_single
+from tokenspeed.runtime.distributed.comm_ops import (
+    acquire_exchange_input,
+    all_gather_single,
+)
diff -- test/runtime/distributed/test_dsv41_iris_greedy_exchange.py
@@ -0,0 +1,554 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7; `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11
  - tests: `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` added +554/-0; `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` added +239/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py`, `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4226 - perf(dsv41): size gfx950 Gluon index logits tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4226
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/generators/dsv41.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` 等 10 个文件；关联提交 `7369f915017d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+282/-31，可读 patch 552 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1 (22 lines); hunks: -302,6 +302,8 @@ def workspace_bytes(self) -> int:; -398,6 +400,18 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes，涉及 `workspace_bytes`；`tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +106/-4 (110 lines); hunks: -31,6 +31,7; -87,11 +88,22 @@ def test_gluon_index_topk_is_selected_on_supported_amd():; symbols: test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits, test_gluon_index_topk_query_tile_keeps_int32_row_offsets, device，涉及 `test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits, test_gluon_index_topk_query_tile_keeps_int32_row_offsets`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +51/-18 (69 lines); hunks: -24,26 +24,30; -180,16 +184,22 @@ def run_dsv41_csa2_index_topk(; symbols: _score_query_tile, run_dsv41_csa2_index_topk，涉及 `_score_query_tile, run_dsv41_csa2_index_topk`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +28/-5 (33 lines); hunks: -56,7 +56,10; -98,6 +101,8; symbols: prefill_indexer_batching_supported, tiled_index_logits_supported, index_topk，涉及 `prefill_indexer_batching_supported, tiled_index_logits_supported, index_topk`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1 (22 lines); hunks: -302,6 +302,8 @@ def workspace_bytes(self) -> int:; -398,6 +400,18 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +106/-4 (110 lines); hunks: -31,6 +31,7; -87,11 +88,22 @@ def test_gluon_index_topk_is_selected_on_supported_amd():; symbols: test_gluon_index_topk_is_selected_on_supported_amd, test_gluon_index_topk_query_tile_bounds_logits, test_gluon_index_topk_query_tile_keeps_int32_row_offsets, device
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +51/-18 (69 lines); hunks: -24,26 +24,30; -180,16 +184,22 @@ def run_dsv41_csa2_index_topk(; symbols: _score_query_tile, run_dsv41_csa2_index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +28/-5 (33 lines); hunks: -56,7 +56,10; -98,6 +101,8; symbols: prefill_indexer_batching_supported, tiled_index_logits_supported, index_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_metadata.py` modified +30/-0 (30 lines); hunks: -38,6 +38,36 @@ def index_logit_rows(columns: int) -> int:; symbols: index_logit_rows, tiled_index_logit_rows, tiled_index_logit_bytes, IndexGeometry
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -302,6 +302,8 @@ def workspace_bytes(self) -> int:
+            tiled_index_logit_bytes,
+            tiled_index_logits_supported,
@@ -398,6 +400,18 @@ def workspace_bytes(self) -> int:
+        # CDNA4 scores MXFP4 rows on AMD Gluon: one FP32 logits tile
+        # (TOKENSPEED_PREFILL_INDEX_LOGITS_MB) plus its block maxima, over a
+        # prefill call's rows or the whole decode batch.
diff -- tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py
@@ -31,6 +31,7 @@
+from tokenspeed_kernel.ops.attention.dsv41 import _metadata as dsv41_metadata
@@ -87,11 +88,22 @@ def test_gluon_index_topk_is_selected_on_supported_amd():
-    [(32768, 256), (131072, 64), (1048576, 8)],
+    [(32768, 4096), (131072, 1024), (1048576, 128)],
-def test_gluon_index_topk_query_tile_bounds_logits(width, expected):
-    assert gluon_indexer._score_query_tile(256, width) == expected
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py
@@ -24,26 +24,30 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_gluon/indexer.py` modified +51/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +28/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_metadata.py` modified +30/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/gluon.py` modified +8/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +8/-1
  - tests: `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py` modified +106/-4; `test/runtime/test_deepseek_v41_cache.py` modified +21/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `test/runtime/test_deepseek_v41_cache.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4164 - feat(dsv41): gfx950 decode monokernel for DeepSeek V4.1's FFN half

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4164
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` 等 30 个文件；关联提交 `41cb971d8730`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 34 个文件，+5646/-117，可读 patch 6166 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92 (367 lines); hunks: -199,6 +199,7; -2168,16 +2169,6 @@ def _attention(; symbols: _attention, finish, V41HCJoined，涉及 `_attention, finish, V41HCJoined`；`python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0 (292 lines); hunks: -0,0 +1,292; symbols: DeepseekV41Monokernel, __init__, pack, joins，涉及 `DeepseekV41Monokernel, __init__, pack`；`python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0 (57 lines); hunks: -2409,6 +2409,63 @@ def write_decode_swa(; symbols: write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa，涉及 `write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa`；`python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -42,6 +42,8 @@ def __init__(self, **kwargs):; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92 (367 lines); hunks: -199,6 +199,7; -2168,16 +2169,6 @@ def _attention(; symbols: _attention, finish, V41HCJoined
  - `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0 (292 lines); hunks: -0,0 +1,292; symbols: DeepseekV41Monokernel, __init__, pack, joins
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0 (57 lines); hunks: -2409,6 +2409,63 @@ def write_decode_swa(; symbols: write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa
  - `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -42,6 +42,8 @@ def __init__(self, **kwargs):; symbols: __init__
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` added +794/-0 (794 lines); hunks: -0,0 +1,794; symbols: up_columns, up_n, up_blocks, chain_words
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -199,6 +199,7 @@
+from tokenspeed.runtime.models.deepseek_v41_monokernel import DeepseekV41Monokernel
@@ -2168,16 +2169,6 @@ def _attention(
-            if (
-                not fused_decode
-                and q.is_cuda
-                and mode.is_decode()
diff -- python/tokenspeed/runtime/models/deepseek_v41_monokernel.py
@@ -0,0 +1,292 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2409,6 +2409,63 @@ def write_decode_swa(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92; `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` added +794/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/seam.py` added +481/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_ffn_gfx950.py` added +420/-0
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_ffn_gfx950.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3898 - perf(dspark): fuse sampled DSpark Markov softmax, renorm, scatter, and sampling

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3898
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark_sampling.py`；关联提交 `f844bbe31452`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+2038/-57，可读 patch 2302 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +133/-0 (133 lines); hunks: -12,7 +12,20; -29,6 +42,7; symbols: DSparkVanillaMarkov, sample_dspark_block_greedy, DsparkSampledWorkspace, dspark_sampled_workspace，涉及 `DSparkVanillaMarkov, sample_dspark_block_greedy, DsparkSampledWorkspace`；`test/runtime/test_deepseek_v41_dspark_sampling.py` modified +255/-0 (255 lines); hunks: -104,3 +104,258 @@ def test_direct_proposals_graph_replay_then_eager():; symbols: test_direct_proposals_graph_replay_then_eager, test_fused_sampled_markov_matches_reference_with_filters_and_graph_replay, test_small_vocab_topk1_matches_fused_topk_topp_renorm，涉及 `test_direct_proposals_graph_replay_then_eager, test_fused_sampled_markov_matches_reference_with_filters_and_graph_replay, test_small_vocab_topk1_matches_fused_topk_topp_renorm`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +35/-31 (66 lines); hunks: -36,7 +36,7; -73,8 +73,11; symbols: __init__, bind_sampling_backend, export_slot_state, _draft_decode_rows，涉及 `__init__, bind_sampling_backend, export_slot_state`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +133/-0 (133 lines); hunks: -12,7 +12,20; -29,6 +42,7; symbols: DSparkVanillaMarkov, sample_dspark_block_greedy, DsparkSampledWorkspace, dspark_sampled_workspace
  - `test/runtime/test_deepseek_v41_dspark_sampling.py` modified +255/-0 (255 lines); hunks: -104,3 +104,258 @@ def test_direct_proposals_graph_replay_then_eager():; symbols: test_direct_proposals_graph_replay_then_eager, test_fused_sampled_markov_matches_reference_with_filters_and_graph_replay, test_small_vocab_topk1_matches_fused_topk_topp_renorm
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +35/-31 (66 lines); hunks: -36,7 +36,7; -73,8 +73,11; symbols: __init__, bind_sampling_backend, export_slot_state, _draft_decode_rows
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
@@ -12,7 +12,20 @@
+from collections.abc import Callable
+from dataclasses import dataclass
+from tokenspeed_kernel.ops.sampling import (
+    DsparkMarkovSampleWorkspace,
+    dspark_markov_sample_workspace,
+    dspark_markov_softmax,
diff -- test/runtime/test_deepseek_v41_dspark_sampling.py
@@ -104,3 +104,258 @@ def test_direct_proposals_graph_replay_then_eager():
+@pytest.mark.parametrize("vocab", [64, 129280])
+@pytest.mark.parametrize("block", [1, 5])
+def test_fused_sampled_markov_matches_reference_with_filters_and_graph_replay(
+    monkeypatch, vocab: int, block: int
+):
+    from tokenspeed_kernel.ops.sampling.packed_verify import DRAFT_POS_HASH_MUL
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -36,7 +36,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +133/-0; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +35/-31
  - tests: `test/runtime/test_deepseek_v41_dspark_sampling.py` modified +255/-0
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark_sampling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3924 - perf(v41,dspark): enable fixed-width sampled Markov drafting on Sonic backend

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3924
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`；关联提交 `d217c14d416a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+1109/-43，可读 patch 1314 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0 (377 lines); hunks: -2211,3 +2211,380 @@ def test_budget_allocation_graphs_are_prepared_and_reuse...; symbols: test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic, _drafter，涉及 `test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic`；`python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7 (29 lines); hunks: -265,15 +265,30 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend，涉及 `bind_sampling_backend`；`docs/guides/dsv41-adaptive-dspark.md` modified +6/-5 (11 lines); hunks: -91,11 +91,12 @@ Attention, dense, MoE and LM-head TP must all be 1, without...。
- 代码 diff 细节:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0 (377 lines); hunks: -2211,3 +2211,380 @@ def test_budget_allocation_graphs_are_prepared_and_reuse...; symbols: test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic, _drafter
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7 (29 lines); hunks: -265,15 +265,30 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend
  - `docs/guides/dsv41-adaptive-dspark.md` modified +6/-5 (11 lines); hunks: -91,11 +91,12 @@ Attention, dense, MoE and LM-head TP must all be 1, without...
- 关键代码摘录:

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -2211,3 +2211,380 @@ def test_budget_allocation_graphs_are_prepared_and_reused(tmp_path, monkeypatch)
+def test_sonic_dspark_server_args_allow_fixed_width_sampled_verification():
+    for extra in (
+        ["--enable-speculative-sampling"],
+        [
+            "--speculative-config",
+            '{"method": "dspark", "draft_sample_method": "probabilistic", "num_speculative_tokens": 4}',
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -265,15 +265,30 @@ def bind_sampling_backend(self, sampling_backend) -> None:
+        from tokenspeed.runtime.sampling.backends.sonic import (
+            SonicSamplingBackend,
+        )
-        if (
-            self.verify_budget_policy is None
-            or self.draft_model.mapping.attn.tp_size != 1
diff -- docs/guides/dsv41-adaptive-dspark.md
@@ -91,11 +91,12 @@ Attention, dense, MoE and LM-head TP must all be 1, without head TP, PP, KVP,
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +6/-5
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #3900 - feat: support Sonic DP-local graphs and device adaptive budget selection

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3900
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/guides/dsv41-adaptive-dspark.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark_sampling.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` 等 8 个文件；关联提交 `9148d6732349`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 73 个文件，+4145/-804，可读 patch 6550 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +475/-47 (522 lines); hunks: -36,9 +36,10; -95,15 +96,96; symbols: _VerifyDeviceCalibration, _PendingDeviceBudget, _CompletedDeviceBudget, _VerifyBudgetBuffers，涉及 `_VerifyDeviceCalibration, _PendingDeviceBudget, _CompletedDeviceBudget`；`tokenspeed-kernel/test/test_dsv41_verify_layout.py` modified +314/-1 (315 lines); hunks: -18,9 +18,15; -415,3 +421,310 @@ def run():; symbols: reference_layout, run, _reference_select_verify_budget, test_select_verify_budget_matches_policy_and_edge_cases，涉及 `reference_layout, run, _reference_select_verify_budget`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +218/-0 (218 lines); hunks: -6471,3 +6471,221 @@ def triton_dsv41_snapshot_swa_prefix(cache, descriptor,...; symbols: triton_dsv41_snapshot_swa_prefix, _select_verify_budget_kernel, triton_dsv41_select_verify_budget，涉及 `triton_dsv41_snapshot_swa_prefix, _select_verify_budget_kernel, triton_dsv41_select_verify_budget`；`test/runtime/test_deepseek_v41_dspark.py` modified +174/-16 (190 lines); hunks: -52,10 +52,16; -82,6 +88,9; symbols: _assert_drafts_follow_their_rows, test_adaptive_v41_launch_contract, _adaptive_dp_local_cli, test_adaptive_dp_local_accepts_xgrammar_and_output_logprobs，涉及 `_assert_drafts_follow_their_rows, test_adaptive_v41_launch_contract, _adaptive_dp_local_cli`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +475/-47 (522 lines); hunks: -36,9 +36,10; -95,15 +96,96; symbols: _VerifyDeviceCalibration, _PendingDeviceBudget, _CompletedDeviceBudget, _VerifyBudgetBuffers
  - `tokenspeed-kernel/test/test_dsv41_verify_layout.py` modified +314/-1 (315 lines); hunks: -18,9 +18,15; -415,3 +421,310 @@ def run():; symbols: reference_layout, run, _reference_select_verify_budget, test_select_verify_budget_matches_policy_and_edge_cases
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +218/-0 (218 lines); hunks: -6471,3 +6471,221 @@ def triton_dsv41_snapshot_swa_prefix(cache, descriptor,...; symbols: triton_dsv41_snapshot_swa_prefix, _select_verify_budget_kernel, triton_dsv41_select_verify_budget
  - `test/runtime/test_deepseek_v41_dspark.py` modified +174/-16 (190 lines); hunks: -52,10 +52,16; -82,6 +88,9; symbols: _assert_drafts_follow_their_rows, test_adaptive_v41_launch_contract, _adaptive_dp_local_cli, test_adaptive_dp_local_accepts_xgrammar_and_output_logprobs
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +142/-0 (142 lines); hunks: -120,6 +120,7; -2417,3 +2418,144 @@ def prepare_index_query(; symbols: prepare_index_query, select_verify_budget
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -36,9 +36,10 @@
+from collections import deque
-from dataclasses import dataclass
+from dataclasses import dataclass, field
@@ -95,15 +96,96 @@
+_BUDGET_HOST_RING_SLOTS = 4
+@dataclass(frozen=True)
diff -- tokenspeed-kernel/test/test_dsv41_verify_layout.py
@@ -18,9 +18,15 @@
+import math
-from tokenspeed_kernel.ops.attention.dsv41 import verify_layout
+from tokenspeed_kernel.ops.attention.dsv41 import select_verify_budget, verify_layout
+from tokenspeed_kernel.ops.attention.dsv41.triton import (
+    _select_verify_budget_kernel,
+)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -6471,3 +6471,221 @@ def triton_dsv41_snapshot_swa_prefix(cache, descriptor, cache_format):
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +475/-47; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +218/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +142/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/README.md` modified +22/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +14/-0
  - tests: `tokenspeed-kernel/test/test_dsv41_verify_layout.py` modified +314/-1; `test/runtime/test_deepseek_v41_dspark.py` modified +174/-16
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `tokenspeed-kernel/test/test_dsv41_verify_layout.py`, `test/runtime/test_deepseek_v41_dspark.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4278 - docs: refactor user guides and navigation

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4278
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/design/deepseek-v41-context-parallelism.md`, `docs/guides/dsv41-adaptive-dspark.md`, `docs/recipes/deepseek-v4-1-flash.md`；关联提交 `ceb785fa68af`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 115 个文件，+13110/-7197，可读 patch 21077 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/guides/dsv41-adaptive-dspark.md` modified +219/-138 (357 lines); hunks: -1,98 +1,155; -106,76 +163,79 @@ pinned ring transfer and replay the captured `verify_layou...；`docs/recipes/deepseek-v4-1-flash.md` added +270/-0 (270 lines); hunks: -0,0 +1,270；`docs/design/deepseek-v41-context-parallelism.md` modified +27/-19 (46 lines); hunks: -1,9 +1,13; -15,17 +19,20 @@ CED-tail Reindex remain on their existing paths.。
- 代码 diff 细节:
  - `docs/guides/dsv41-adaptive-dspark.md` modified +219/-138 (357 lines); hunks: -1,98 +1,155; -106,76 +163,79 @@ pinned ring transfer and replay the captured `verify_layou...
  - `docs/recipes/deepseek-v4-1-flash.md` added +270/-0 (270 lines); hunks: -0,0 +1,270
  - `docs/design/deepseek-v41-context-parallelism.md` modified +27/-19 (46 lines); hunks: -1,9 +1,13; -15,17 +19,20 @@ CED-tail Reindex remain on their existing paths.
- 关键代码摘录:

```diff
diff -- docs/guides/dsv41-adaptive-dspark.md
@@ -1,98 +1,155 @@
-Adaptive verification selects a query budget using draft confidence and
-measured graph costs. It keeps the normal token acceptance checks and can use
-full verification when shortening is not beneficial.
-## Enable
-Add these options to a supported DeepSeek V4.1 DSpark deployment:
-'''bash
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -0,0 +1,270 @@
+# DeepSeek V4.1-Flash
+Serve DeepSeek V4.1-Flash with TokenSpeed, then tune the MoE, speculative
+decoding, and Engram table configuration for your deployment.
+## Prerequisites
+- Install a TokenSpeed build with DeepSeek V4.1 (`deepseek_v41`) support and
+  get access to the `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint.
diff -- docs/design/deepseek-v41-context-parallelism.md
@@ -1,9 +1,13 @@
```

- 提取文件（未人工审阅）:
  - docs: `docs/guides/dsv41-adaptive-dspark.md` modified +219/-138; `docs/recipes/deepseek-v4-1-flash.md` added +270/-0; `docs/design/deepseek-v41-context-parallelism.md` modified +27/-19
- 验证与风险: 该 PR 主要落在文档/示例 `docs/guides/dsv41-adaptive-dspark.md`, `docs/recipes/deepseek-v4-1-flash.md`, `docs/design/deepseek-v41-context-parallelism.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #3923 - perf(dsv41): enable decode PDL, fuse final mHC norm, and scatter blacklist

- 链接: https://github.com/lightseekorg/tokenspeed/pull/3923
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` 等 8 个文件；关联提交 `2d464969ca0c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+699/-24，可读 patch 1999 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10 (22 lines); hunks: -58,6 +58,7; -500,18 +501,19 @@ def forward_backbone(; symbols: forward_backbone, confidence_logits，涉及 `forward_backbone, confidence_logits`；`python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2 (7 lines); hunks: -3830,7 +3830,7 @@ def decoder_forward(; -4031,7 +4031,10 @@ def _project_logits(; symbols: decoder_forward, finish_forward, _project_logits，涉及 `decoder_forward, finish_forward, _project_logits`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +307/-7 (314 lines); hunks: -139,7 +139,10 @@ def _pack_kernel(; -230,6 +233,8 @@ def _pack_kernel(; symbols: _pack_kernel, _pack, _compressor_tail_scatter_kernel，涉及 `_pack_kernel, _pack, _compressor_tail_scatter_kernel`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +43/-1 (44 lines); hunks: -35,7 +35,7; -102,13 +102,18 @@ def _index_key_norm_rope(; symbols: _index_key_norm_rope, _validate_index_key_inputs, triton_dsv41_index_key_norm_rope, _index_query_rope_weights，涉及 `_index_key_norm_rope, _validate_index_key_inputs, triton_dsv41_index_key_norm_rope`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10 (22 lines); hunks: -58,6 +58,7; -500,18 +501,19 @@ def forward_backbone(; symbols: forward_backbone, confidence_logits
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2 (7 lines); hunks: -3830,7 +3830,7 @@ def decoder_forward(; -4031,7 +4031,10 @@ def _project_logits(; symbols: decoder_forward, finish_forward, _project_logits
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +307/-7 (314 lines); hunks: -139,7 +139,10 @@ def _pack_kernel(; -230,6 +233,8 @@ def _pack_kernel(; symbols: _pack_kernel, _pack, _compressor_tail_scatter_kernel
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +43/-1 (44 lines); hunks: -35,7 +35,7; -102,13 +102,18 @@ def _index_key_norm_rope(; symbols: _index_key_norm_rope, _validate_index_key_inputs, triton_dsv41_index_key_norm_rope, _index_query_rope_weights
  - `test/runtime/test_deepseek_v41_model.py` modified +34/-0 (34 lines); hunks: -573,6 +573,40 @@ def test_generation_token_blacklist_uses_global_ids_on_voca...; symbols: test_generation_token_blacklist_uses_global_ids_on_vocab_shards, test_generation_token_blacklist_scatter_matches_index_fill_across_batches, test_hc_post_rejects_unfinished_reduction
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -58,6 +58,7 @@
+    _v41_hc_input,
@@ -500,18 +501,19 @@ def forward_backbone(
+        if confidence_hidden_out is None:
+            return _v41_hc_input(h, pre_mix, self.norm).reshape(
+                batch, self.block_size, -1
+            )
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -3830,7 +3830,7 @@ def decoder_forward(
-        return _norm(v41_hc_pre(h, pre_mix), self.norm), captured
+        return _v41_hc_input(h, pre_mix, self.norm), captured
@@ -4031,7 +4031,10 @@ def _project_logits(
-            logits.index_fill_(-1, indices, float("-inf"))
+            blocked = indices.view(*([1] * (logits.ndim - 1)), -1).expand(
+                *logits.shape[:-1], -1
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -139,7 +139,10 @@ def _pack_kernel(
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +307/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_triton/rope.py` modified +43/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/_deep_gemm/indexer.py` modified +9/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +34/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +5/-1; `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py` modified +4/-1
- 验证与风险: 选中的变更文件包含测试 `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_indexer.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4280 - perf(gfx950): extend absorbing MLA prologue and FP8 value projection to prefill

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4280
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`；关联提交 `9a7d578ce41d`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 24 个文件，+2354/-405，可读 patch 3384 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +0/-311 (311 lines); hunks: -3286,13 +3286,6 @@ def pack_index_queries(values):; -3475,310 +3468,6 @@ def index_k_layernorm_scatter_and_pack_query(; symbols: pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query, _absorb_query_rows，涉及 `pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py` modified +53/-1 (54 lines); hunks: -20,6 +20,11; -30,9 +35,14; symbols: triton_mla_window_decode_with_kvcache, triton_mla_absorb_prologue，涉及 `triton_mla_window_decode_with_kvcache, triton_mla_absorb_prologue`；`tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +24/-1 (25 lines); hunks: -452,6 +452,19 @@ def select_mla_kv_block_n(num_tokens: int, num_q_heads: int...; -624,6 +637,16 @@ def apply_rope_mla_set_kv_buffer_triton(; symbols: select_mla_kv_block_n, mla_kv_num_warps, MLARopeSetKVBufferLaunch, apply_rope_mla_set_kv_buffer_triton，涉及 `select_mla_kv_block_n, mla_kv_num_warps, MLARopeSetKVBufferLaunch`。
- 代码 diff 细节:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +0/-311 (311 lines); hunks: -3286,13 +3286,6 @@ def pack_index_queries(values):; -3475,310 +3468,6 @@ def index_k_layernorm_scatter_and_pack_query(; symbols: pack_index_queries, mla_query_absorb_folds, index_k_layernorm_scatter_and_pack_query, _absorb_query_rows
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py` modified +53/-1 (54 lines); hunks: -20,6 +20,11; -30,9 +35,14; symbols: triton_mla_window_decode_with_kvcache, triton_mla_absorb_prologue
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +24/-1 (25 lines); hunks: -452,6 +452,19 @@ def select_mla_kv_block_n(num_tokens: int, num_q_heads: int...; -624,6 +637,16 @@ def apply_rope_mla_set_kv_buffer_triton(; symbols: select_mla_kv_block_n, mla_kv_num_warps, MLARopeSetKVBufferLaunch, apply_rope_mla_set_kv_buffer_triton
- 关键代码摘录:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py
@@ -3286,13 +3286,6 @@ def pack_index_queries(values):
-# Absorption tiles of the absorbing MLA prologue (mla_absorb_rope_set_kv_buffer)
-# and the rows it takes: 32x64 tiles beat 16x16 ones, and the standalone bmm
-# then prologue up to 1024 rows, with the same bytes; at 2048 the bmm is
-# faster.
-_ABSORB_PROLOGUE_BLOCK_M = 32
-_ABSORB_PROLOGUE_BLOCK_N = 64
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py
@@ -20,6 +20,11 @@
+from tokenspeed_kernel.ops.attention.mla._triton.absorb_prologue import (
+    ABSORB_PROLOGUE_BLOCK_N,
+    ABSORB_PROLOGUE_MAX_TOKENS,
+    launch_triton_mla_absorb_prologue,
+)
@@ -30,9 +35,14 @@
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py
@@ -452,6 +452,19 @@ def select_mla_kv_block_n(num_tokens: int, num_q_heads: int) -> int:
```

- 提取文件（未人工审阅）:
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py` modified +0/-311; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py` modified +53/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py` modified +24/-1
- 验证与风险: runtime 路径改动集中在 `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mla/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/embedding/triton.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #4268 - perf(dsv41): keep gfx950 all-reduces on Iris

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4268
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py`；关联提交 `6d5025baa21f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+389/-61，可读 patch 646 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39 (200 lines); hunks: -982,64 +982,174 @@ def _all_reduce_output(; -4199,22 +4309,34 @@ def initialize_engram(self, tokenizer) -> None:; symbols: _all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities, reserve_v41_all_reduce_heap，涉及 `_all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities`；`python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2 (13 lines); hunks: -1402,9 +1402,18 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` modified +81/-13 (94 lines); hunks: -46,6 +46,7; -57,7 +58,12; symbols: _mapping, backend, test_dspark_c32_prepares_one_shared_group, test_distinct_moe_group_is_prepared_too，涉及 `_mapping, backend, test_dspark_c32_prepares_one_shared_group`。
- 代码 diff 细节:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39 (200 lines); hunks: -982,64 +982,174 @@ def _all_reduce_output(; -4199,22 +4309,34 @@ def initialize_engram(self, tokenizer) -> None:; symbols: _all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities, reserve_v41_all_reduce_heap
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2 (13 lines); hunks: -1402,9 +1402,18 @@ def __init__(; symbols: __init__
  - `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` modified +81/-13 (94 lines); hunks: -46,6 +46,7; -57,7 +58,12; symbols: _mapping, backend, test_dspark_c32_prepares_one_shared_group, test_distinct_moe_group_is_prepared_too
- 关键代码摘录:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -982,64 +982,174 @@ def _all_reduce_output(
+# Staged capacity bound: an 8192-token prefill chunk at the Engram width 6144.
+# A group's staged buffers take about 3.3x this in symmetric heap; larger
+# payloads, as from a forward without chunked prefill, keep RCCL.
+_IRIS_STAGED_MAX_BYTES = 96 << 20
-def prepare_v41_all_reduce_buffers(
-    mapping: Mapping, hidden_size: int, max_num_tokens: int
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -1402,9 +1402,18 @@ def __init__(
+        # gfx950 has no lane: prepare_v41_all_reduce_buffers sizes the group's
+        # Iris all-reduce for this width instead.
+        self.reduce_width = (
+            engram_reduce_lane_width(layout) if self.embed.needs_tp_reduce else 0
+        )
-        if self.embed.needs_tp_reduce and torch.distributed.is_initialized():
diff -- test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py
@@ -46,6 +46,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2
  - tests: `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py` modified +81/-13
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_dsv41_iris_all_reduce_sizing.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #4298 - docs: select hardware in each model recipe to generate its launch command

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4298
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/recipes/deepseek-v4-1-flash.md`；关联提交 `82ee387c1597`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 25 个文件，+810/-1708，可读 patch 3743 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/recipes/deepseek-v4-1-flash.md` modified +26/-42 (68 lines); hunks: -7,59 +7,42 @@ decoding, and Engram table configuration for your deployment.; -128,7 +111,8 @@ does not implement.。
- 代码 diff 细节:
  - `docs/recipes/deepseek-v4-1-flash.md` modified +26/-42 (68 lines); hunks: -7,59 +7,42 @@ decoding, and Engram table configuration for your deployment.; -128,7 +111,8 @@ does not implement.
- 关键代码摘录:

```diff
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -7,59 +7,42 @@ decoding, and Engram table configuration for your deployment.
-- Provide eight GPUs for the baseline `--tensor-parallel-size 8` command, or
-  adjust the parallel layout for your hardware.
+- Provide eight GPUs of one supported platform for the baseline
+  `--tensor-parallel-size 8` command, or adjust the parallel layout for your
+  hardware.
-## Start the server
```

- 提取文件（未人工审阅）:
  - docs: `docs/recipes/deepseek-v4-1-flash.md` modified +26/-42
- 验证与风险: 该 PR 主要落在文档/示例 `docs/recipes/deepseek-v4-1-flash.md`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #4308 - test(dsv41): release captured graphs before the Iris greedy test's teardown

- 链接: https://github.com/lightseekorg/tokenspeed/pull/4308
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py`；关联提交 `2825f7acd14e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+14/-6，可读 patch 80 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` modified +14/-6 (20 lines); hunks: -126,12 +126,13 @@ def _is_collective_library(name):; -144,6 +145,7 @@ def _time_us(fn, coordination, iters=200):; symbols: _is_collective_library, _time_us, _worker，涉及 `_is_collective_library, _time_us, _worker`。
- 代码 diff 细节:
  - `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` modified +14/-6 (20 lines); hunks: -126,12 +126,13 @@ def _is_collective_library(name):; -144,6 +145,7 @@ def _time_us(fn, coordination, iters=200):; symbols: _is_collective_library, _time_us, _worker
- 关键代码摘录:

```diff
diff -- test/runtime/distributed/test_dsv41_iris_greedy_exchange.py
@@ -126,12 +126,13 @@ def _is_collective_library(name):
-def _time_us(fn, coordination, iters=200):
+def _time_us(fn, coordination, graphs, iters=200):
-    all of them.
+    all of them. The graph is also appended to ``graphs``, which the worker
+    releases before process-group teardown.
@@ -144,6 +145,7 @@ def _time_us(fn, coordination, iters=200):
```

- 提取文件（未人工审阅）:
  - tests: `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py` modified +14/-6
- 验证与风险: 选中的变更文件包含测试 `test/runtime/distributed/test_dsv41_iris_greedy_exchange.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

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

### PR #4071 - perf(amd): size Gluon Petit's per-rank token capacity from the server

- 状态/时间: merged / 2026-12-07T20:06:24Z

AMD Gluon Petit MoE 缓冲按 rank 分配，而服务端原先独立决定 prefill 分块大小。新默认值受模型/后端容量限制，显式超额 prefill 或 decode 上限会被拒绝。验证时核查 attention-DP、EP 及目的设备上的逐 rank token 上限。

`else min(DEFAULT_CHUNKED_PREFILL_SIZE, capacity.max_tokens_per_rank)` · [改动源码: `python/tokenspeed/runtime/engine/rank_setup.py`](https://github.com/lightseekorg/tokenspeed/blob/a04b90128124e148a9db1896fa934c53bc62090b/python/tokenspeed/runtime/engine/rank_setup.py) · [完整补丁 1,858 行，34 个文件，+864/−167](https://github.com/lightseekorg/tokenspeed/pull/4071/files)

### PR #4334 - ci: run multi-process runtime tests one at a time

- 状态/时间: merged / 2026-12-07T21:12:38Z

多进程测试并发时可能共享 GPU，在进程汇合或集合通信处互相干扰。runtime 套件登记互斥组后由调度器串行运行这些用例，并用 pre-commit 核查登记。验证应同时涵盖组内测试和独立测试；这里修改的是 CI 调度。

`exclusive_group="process-groups"` · [改动源码: `test/runtime/distributed/test_block_draft_shared_head.py`](https://github.com/lightseekorg/tokenspeed/blob/c06b55c91c9871b48557f4f83e9d776066ba3c2a/test/runtime/distributed/test_block_draft_shared_head.py) · [完整补丁 908 行，56 个文件，+142/−59](https://github.com/lightseekorg/tokenspeed/pull/4334/files)

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
