# TokenSpeed DeepSeek V4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/design/deepseek-v41-context-parallelism.md` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), [#4474](https://github.com/lightseekorg/tokenspeed/pull/4474) |
| `docs/recipes/deepseek-v4-1-flash.md` | [#4353](https://github.com/lightseekorg/tokenspeed/pull/4353), [#4388](https://github.com/lightseekorg/tokenspeed/pull/4388), [#4467](https://github.com/lightseekorg/tokenspeed/pull/4467), [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528), [#4830](https://github.com/lightseekorg/tokenspeed/pull/4830), [#4939](https://github.com/lightseekorg/tokenspeed/pull/4939), [#4940](https://github.com/lightseekorg/tokenspeed/pull/4940), [#4968](https://github.com/lightseekorg/tokenspeed/pull/4968), [#4973](https://github.com/lightseekorg/tokenspeed/pull/4973), [#4978](https://github.com/lightseekorg/tokenspeed/pull/4978), [#5049](https://github.com/lightseekorg/tokenspeed/pull/5049), [#5087](https://github.com/lightseekorg/tokenspeed/pull/5087), ... (13 total) |
| `python/tokenspeed/runtime/configs/deepseek_v41_config.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512), [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216), [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902), [#3912](https://github.com/lightseekorg/tokenspeed/pull/3912), [#3924](https://github.com/lightseekorg/tokenspeed/pull/3924), [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528), [#4581](https://github.com/lightseekorg/tokenspeed/pull/4581), [#4704](https://github.com/lightseekorg/tokenspeed/pull/4704), ... (16 total) |
| `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1663](https://github.com/lightseekorg/tokenspeed/pull/1663), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), ... (50 total) |
| `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902), [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528) |
| `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290), [#3135](https://github.com/lightseekorg/tokenspeed/pull/3135) |
| `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#3891](https://github.com/lightseekorg/tokenspeed/pull/3891) |
| `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290), [#2996](https://github.com/lightseekorg/tokenspeed/pull/2996), [#3126](https://github.com/lightseekorg/tokenspeed/pull/3126), [#3135](https://github.com/lightseekorg/tokenspeed/pull/3135), [#3386](https://github.com/lightseekorg/tokenspeed/pull/3386), [#4226](https://github.com/lightseekorg/tokenspeed/pull/4226), ... (14 total) |
| `python/tokenspeed/runtime/models/deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#2004](https://github.com/lightseekorg/tokenspeed/pull/2004), [#2030](https://github.com/lightseekorg/tokenspeed/pull/2030), ... (82 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), ... (34 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` | [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224), [#4581](https://github.com/lightseekorg/tokenspeed/pull/4581), [#4939](https://github.com/lightseekorg/tokenspeed/pull/4939) |
| `python/tokenspeed/runtime/models/deepseek_v41_engram.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3067](https://github.com/lightseekorg/tokenspeed/pull/3067), [#3161](https://github.com/lightseekorg/tokenspeed/pull/3161), [#3165](https://github.com/lightseekorg/tokenspeed/pull/3165), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), [#4268](https://github.com/lightseekorg/tokenspeed/pull/4268), ... (17 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_moe.py` | [#1770](https://github.com/lightseekorg/tokenspeed/pull/1770), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480), [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986), [#3028](https://github.com/lightseekorg/tokenspeed/pull/3028), [#3894](https://github.com/lightseekorg/tokenspeed/pull/3894), [#3912](https://github.com/lightseekorg/tokenspeed/pull/3912), [#4399](https://github.com/lightseekorg/tokenspeed/pull/4399), [#4407](https://github.com/lightseekorg/tokenspeed/pull/4407), [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528), [#4573](https://github.com/lightseekorg/tokenspeed/pull/4573), ... (22 total) |
| `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530), [#4973](https://github.com/lightseekorg/tokenspeed/pull/4973) |
| `python/tokenspeed/runtime/models/deepseek_v41_vision.py` | [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844), [#4996](https://github.com/lightseekorg/tokenspeed/pull/4996) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/README.md` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/agentx_client.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/bench_agentx.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/decode.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/deployments.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/gateway.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/prefill.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/engine_control.py` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/serve_pd.sh` | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) |
| `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466), [#4449](https://github.com/lightseekorg/tokenspeed/pull/4449), [#4474](https://github.com/lightseekorg/tokenspeed/pull/4474) |
| `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) |
| `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) |
| `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) |
| `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359) |
| `test/ci_system/test_deepseek_v41_pd_launcher.py` | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603), [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359) |
| `test/cli/test_serve_smg_deepseek_v41.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) |
| `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py` | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595) |
| `test/runtime/distributed/test_deepseek_v41_petit_shared_stream.py` | [#4399](https://github.com/lightseekorg/tokenspeed/pull/4399) |
| `test/runtime/run_deepseek_v41_eval.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552) |
| `test/runtime/test_deepseek_v41_attention.py` | [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3872](https://github.com/lightseekorg/tokenspeed/pull/3872), [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902), [#4353](https://github.com/lightseekorg/tokenspeed/pull/4353), [#4407](https://github.com/lightseekorg/tokenspeed/pull/4407), [#4467](https://github.com/lightseekorg/tokenspeed/pull/4467), [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528), ... (13 total) |
| `test/runtime/test_deepseek_v41_cache.py` | [#1498](https://github.com/lightseekorg/tokenspeed/pull/1498), [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1663](https://github.com/lightseekorg/tokenspeed/pull/1663), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), ... (44 total) |
| `test/runtime/test_deepseek_v41_config.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1978](https://github.com/lightseekorg/tokenspeed/pull/1978) |
| `test/runtime/test_deepseek_v41_dp_collectives.py` | [#3492](https://github.com/lightseekorg/tokenspeed/pull/3492), [#3504](https://github.com/lightseekorg/tokenspeed/pull/3504), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), [#4940](https://github.com/lightseekorg/tokenspeed/pull/4940) |
| `test/runtime/test_deepseek_v41_dp_service.py` | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216) |
| `test/runtime/test_deepseek_v41_dspark.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#1972](https://github.com/lightseekorg/tokenspeed/pull/1972), [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), ... (34 total) |
| `test/runtime/test_deepseek_v41_dspark_sampling.py` | no retained PR matched this path |
| `test/runtime/test_deepseek_v41_engram.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686), [#3067](https://github.com/lightseekorg/tokenspeed/pull/3067), [#3161](https://github.com/lightseekorg/tokenspeed/pull/3161), [#3165](https://github.com/lightseekorg/tokenspeed/pull/3165), [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892), ... (17 total) |
| `test/runtime/test_deepseek_v41_eval.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) |
| `test/runtime/test_deepseek_v41_fused_decode.py` | [#3102](https://github.com/lightseekorg/tokenspeed/pull/3102), [#3139](https://github.com/lightseekorg/tokenspeed/pull/3139), [#3642](https://github.com/lightseekorg/tokenspeed/pull/3642), [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902), [#4941](https://github.com/lightseekorg/tokenspeed/pull/4941), [#4977](https://github.com/lightseekorg/tokenspeed/pull/4977) |
| `test/runtime/test_deepseek_v41_inputs.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#2004](https://github.com/lightseekorg/tokenspeed/pull/2004), [#2378](https://github.com/lightseekorg/tokenspeed/pull/2378), [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512), [#3599](https://github.com/lightseekorg/tokenspeed/pull/3599), [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902) |
| `test/runtime/test_deepseek_v41_kvp.py` | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274), [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686) |
| `test/runtime/test_deepseek_v41_model.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552), [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565), [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567), [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594), [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636), [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863), [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971), [#1972](https://github.com/lightseekorg/tokenspeed/pull/1972), [#2004](https://github.com/lightseekorg/tokenspeed/pull/2004), ... (66 total) |
| `test/runtime/test_deepseek_v41_moe_shared_stream.py` | [#4399](https://github.com/lightseekorg/tokenspeed/pull/4399), [#4689](https://github.com/lightseekorg/tokenspeed/pull/4689), [#4720](https://github.com/lightseekorg/tokenspeed/pull/4720) |
| `test/runtime/test_deepseek_v41_packed_attention.py` | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216) |
| `test/runtime/test_deepseek_v41_tokenizer.py` | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) |
| `test/runtime/test_deepseek_v41_vision.py` | [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484), [#4996](https://github.com/lightseekorg/tokenspeed/pull/4996) |
| `test/runtime/test_deepseek_v4_config.py` | [#30](https://github.com/lightseekorg/tokenspeed/pull/30), [#51](https://github.com/lightseekorg/tokenspeed/pull/51), [#93](https://github.com/lightseekorg/tokenspeed/pull/93), [#122](https://github.com/lightseekorg/tokenspeed/pull/122), [#192](https://github.com/lightseekorg/tokenspeed/pull/192), [#203](https://github.com/lightseekorg/tokenspeed/pull/203), [#207](https://github.com/lightseekorg/tokenspeed/pull/207), [#213](https://github.com/lightseekorg/tokenspeed/pull/213), [#224](https://github.com/lightseekorg/tokenspeed/pull/224), [#242](https://github.com/lightseekorg/tokenspeed/pull/242), [#288](https://github.com/lightseekorg/tokenspeed/pull/288), [#329](https://github.com/lightseekorg/tokenspeed/pull/329), ... (44 total) |
| `test/runtime/test_deepseek_v4_mega_moe.py` | [#30](https://github.com/lightseekorg/tokenspeed/pull/30), [#339](https://github.com/lightseekorg/tokenspeed/pull/339), [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201), [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701), [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) |
| `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` | [#361](https://github.com/lightseekorg/tokenspeed/pull/361), [#503](https://github.com/lightseekorg/tokenspeed/pull/503), [#614](https://github.com/lightseekorg/tokenspeed/pull/614), [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310), [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352), [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530), [#4973](https://github.com/lightseekorg/tokenspeed/pull/4973) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/__init__.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/compress.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4535](https://github.com/lightseekorg/tokenspeed/pull/4535), [#4554](https://github.com/lightseekorg/tokenspeed/pull/4554) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/dims.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/engram.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/entry.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/front.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/head.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py` | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4634](https://github.com/lightseekorg/tokenspeed/pull/4634) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/moe_input.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/router.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/seam.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4455](https://github.com/lightseekorg/tokenspeed/pull/4455), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/__init__.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/README.md` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/__init__.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/gluon.py` | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164), [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275), [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) |
| `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` | [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201), [#2283](https://github.com/lightseekorg/tokenspeed/pull/2283), [#2439](https://github.com/lightseekorg/tokenspeed/pull/2439), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) |
| `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` | [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201), [#1366](https://github.com/lightseekorg/tokenspeed/pull/1366), [#2283](https://github.com/lightseekorg/tokenspeed/pull/2283), [#2479](https://github.com/lightseekorg/tokenspeed/pull/2479) |
| `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` | [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201), [#1366](https://github.com/lightseekorg/tokenspeed/pull/1366), [#2283](https://github.com/lightseekorg/tokenspeed/pull/2283), [#2439](https://github.com/lightseekorg/tokenspeed/pull/2439), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) |
| `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` | [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201), [#2283](https://github.com/lightseekorg/tokenspeed/pull/2283), [#2439](https://github.com/lightseekorg/tokenspeed/pull/2439), [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835), [#3348](https://github.com/lightseekorg/tokenspeed/pull/3348) |
| ... | 11 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 182
- Extra PRs preserved from existing docs: 17
- Total PRs in this document: 199
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-09 | [#30](https://github.com/lightseekorg/tokenspeed/pull/30) | merged | feat(deepseek-v4): add mega_moe and compressed KV perf path | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`, `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-05-11 | [#51](https://github.com/lightseekorg/tokenspeed/pull/51) | merged | feat(deepseek-v4): add scheduler-managed sliding-window cache groups | `test/runtime/test_deepseek_v4_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-05-12 | [#93](https://github.com/lightseekorg/tokenspeed/pull/93) | merged | feat(deepseek-v4): harden attention fast paths | `test/runtime/test_deepseek_v4_config.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-05-14 | [#122](https://github.com/lightseekorg/tokenspeed/pull/122) | merged | feat(deepseek-v4): support mixed prefill/decode batches | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` |
| 2026-05-15 | [#157](https://github.com/lightseekorg/tokenspeed/pull/157) | merged | chore: use StreamFork in DSv4 | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-05-17 | [#172](https://github.com/lightseekorg/tokenspeed/pull/172) | merged | feat(deepseek-v4): add persistent topk path | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-05-20 | [#192](https://github.com/lightseekorg/tokenspeed/pull/192) | merged | feat(deepseek-v4): overlap routed and shared MoE experts | `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-05-21 | [#203](https://github.com/lightseekorg/tokenspeed/pull/203) | merged | refactor(deepseek-v4): clean up helper and kernel paths | `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-05-22 | [#213](https://github.com/lightseekorg/tokenspeed/pull/213) | merged | fix(deepseek-v4): refine cache sizing and shared expert comm | `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-05-23 | [#224](https://github.com/lightseekorg/tokenspeed/pull/224) | merged | fix(deepseek-v4): enable DeepSeek-V4 unit tests on CI | `test/runtime/test_deepseek_v4_config.py` |
| 2026-05-24 | [#242](https://github.com/lightseekorg/tokenspeed/pull/242) | merged | refactor(deepseek-v4): clean up attention metadata and cache helpers | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` |
| 2026-05-26 | [#254](https://github.com/lightseekorg/tokenspeed/pull/254) | merged | fix(deepseek-v4): shard attn_sink for tensor-parallel > 1 | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-05-28 | [#288](https://github.com/lightseekorg/tokenspeed/pull/288) | merged | refactor(deepseek-v4): native deep_gemm FP8 GEMM + snapshot fix | `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-06-01 | [#207](https://github.com/lightseekorg/tokenspeed/pull/207) | merged | fix(deepseek-v4): close MTP acceptance gap | `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` |
| 2026-06-02 | [#339](https://github.com/lightseekorg/tokenspeed/pull/339) | merged | perf(deepseek-v4): decode attention optimizations | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-06-03 | [#329](https://github.com/lightseekorg/tokenspeed/pull/329) | merged | feat: reduce DeepSeek V4 prefix state snapshots with replay reuse | `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-06-05 | [#356](https://github.com/lightseekorg/tokenspeed/pull/356) | merged | fix(deepseek-v4): defer mega-MoE warmup and fix MoE TP weight loading | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-06-07 | [#375](https://github.com/lightseekorg/tokenspeed/pull/375) | merged | perf(deepseek-v4): decode kernel fusion and routing optimization | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-06-08 | [#344](https://github.com/lightseekorg/tokenspeed/pull/344) | merged | ci(eval): add DeepSeek V4-Flash eval CI tasks | `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` |
| 2026-06-08 | [#361](https://github.com/lightseekorg/tokenspeed/pull/361) | merged | feat(deepseek-v4): support MTP prefix cache reuse | `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` |
| 2026-06-11 | [#398](https://github.com/lightseekorg/tokenspeed/pull/398) | merged | perf(deepseek-v4): pre-compile deep_gemm JIT kernels at startup | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-06-12 | [#427](https://github.com/lightseekorg/tokenspeed/pull/427) | merged | perf(deepseek-v4): dense deep_gemm warmup M-sweep + fp8_einsum coverage | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-06-24 | [#503](https://github.com/lightseekorg/tokenspeed/pull/503) | merged | fix(spec): remove V4 MTP special forward modes | `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-06-26 | [#529](https://github.com/lightseekorg/tokenspeed/pull/529) | merged | perf(deepseek-v4): deferred-state MHC forward for cross-layer fusion | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-07-05 | [#583](https://github.com/lightseekorg/tokenspeed/pull/583) | merged | perf(deepseek-v4): enable MTP overlap scheduling with paged cache | `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-07-09 | [#614](https://github.com/lightseekorg/tokenspeed/pull/614) | merged | perf(deepseek-v4): sanitize SWA slot mapping once per step | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` |
| 2026-07-31 | [#620](https://github.com/lightseekorg/tokenspeed/pull/620) | merged | feat: add DeepSeek V4 L2 KV cache offload and perf optimize. | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` |
| 2026-08-06 | [#940](https://github.com/lightseekorg/tokenspeed/pull/940) | merged | Add DeepSeek V4 DSpark decoding and complete Flat KV replay support | `python/tokenspeed/runtime/models/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` |
| 2026-08-11 | [#1048](https://github.com/lightseekorg/tokenspeed/pull/1048) | merged | feat(deepseek-v4): run DeepSeek-V4-Flash on Hopper (SM90 FP8 indexer + DSpark) | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` |
| 2026-08-14 | [#1095](https://github.com/lightseekorg/tokenspeed/pull/1095) | merged | fix(deepseek-v4): honor routed expert checkpoint dtype | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-08-16 | [#1115](https://github.com/lightseekorg/tokenspeed/pull/1115) | merged | perf(v4): avoid prefill host synchronizations | `test/runtime/test_deepseek_v4_config.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` |
| 2026-08-17 | [#1116](https://github.com/lightseekorg/tokenspeed/pull/1116) | merged | perf(v4): avoid DSpark prefill chunk synchronizations | `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` |
| 2026-08-24 | [#1201](https://github.com/lightseekorg/tokenspeed/pull/1201) | merged | feat(deepseek-v4): add AMD MI350 support | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` |
| 2026-08-27 | [#1251](https://github.com/lightseekorg/tokenspeed/pull/1251) | merged | feat(deepseek-v4): support fp4 indexer and ep on amd | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-09-02 | [#1364](https://github.com/lightseekorg/tokenspeed/pull/1364) | merged | Rename DeepSeek V4 NextN model module | `python/tokenspeed/runtime/models/deepseek_v4_next.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-09-02 | [#1366](https://github.com/lightseekorg/tokenspeed/pull/1366) | merged | perf(topk): optimize persistent radix top-k for long sequences | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` |
| 2026-09-10 | [#1404](https://github.com/lightseekorg/tokenspeed/pull/1404) | merged | perf(v4): reduce decode path overhead | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` |
| 2026-09-10 | [#1428](https://github.com/lightseekorg/tokenspeed/pull/1428) | merged | test: add DeepSeek V4 Flash agentic benchmark | `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` |
| 2026-09-10 | [#1481](https://github.com/lightseekorg/tokenspeed/pull/1481) | merged | test: update deepseek-v4-flash agentic bench | `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` |
| 2026-09-11 | [#1504](https://github.com/lightseekorg/tokenspeed/pull/1504) | merged | fix(deepseek v4): use BF16 LM head for DP attention | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-09-14 | [#1531](https://github.com/lightseekorg/tokenspeed/pull/1531) | merged | feat(amd): enable DeepSeek V4 on gfx1250 with portable Triton | `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/indexer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/dsv4.py` |
| 2026-09-15 | [#1498](https://github.com/lightseekorg/tokenspeed/pull/1498) | merged | feat(dcp): Add DeepSeek V4 decode context parallelism | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` |
| 2026-09-15 | [#1549](https://github.com/lightseekorg/tokenspeed/pull/1549) | merged | feat(model): support basic deepseek v4.1 flash | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-09-15 | [#1552](https://github.com/lightseekorg/tokenspeed/pull/1552) | merged | feat(model): support basic deepseek v4.1 flash for amd | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_eval.py` |
| 2026-09-15 | [#1565](https://github.com/lightseekorg/tokenspeed/pull/1565) | merged | feat: enable pcg for DeepSeek V4.1 Flash | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-09-15 | [#1567](https://github.com/lightseekorg/tokenspeed/pull/1567) | merged | feat(dsv41): support vision inputs | `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/configs/deepseek_v41_config.py` |
| 2026-09-16 | [#1594](https://github.com/lightseekorg/tokenspeed/pull/1594) | merged | feat(v41): SWA bounded replay and CED decoder narrowing | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` |
| 2026-09-16 | [#1595](https://github.com/lightseekorg/tokenspeed/pull/1595) | merged | feat(dsv41): support basic prefill/decode disaggregation with DSpark for DeepSeek V4.1 Flash | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-17 | [#1603](https://github.com/lightseekorg/tokenspeed/pull/1603) | merged | ci: cover DeepSeek V4.1 Flash PD on GB300 | `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-09-17 | [#1611](https://github.com/lightseekorg/tokenspeed/pull/1611) | merged | refactor(dsv41): retain exactly the attention window and the compressor pair | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-17 | [#1612](https://github.com/lightseekorg/tokenspeed/pull/1612) | merged | refactor(dsv4): retain the compressor state window the kernel reads | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-09-18 | [#1632](https://github.com/lightseekorg/tokenspeed/pull/1632) | merged | ci: keep non-DCP DeepSeek V4 Flash evaluations manual | `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` |
| 2026-09-18 | [#1636](https://github.com/lightseekorg/tokenspeed/pull/1636) | merged | perf(dsv41): Optimize DeepSeek V4.1-flash on H20 | `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-18 | [#1635](https://github.com/lightseekorg/tokenspeed/pull/1635) | merged | feat(kimi-k3): add NVFP4 MegaMoE and opt-in autotuning | `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`, `python/tokenspeed/runtime/models/kimi_k3.py`, `python/tokenspeed/runtime/layers/moe/latent.py` |
| 2026-09-19 | [#1623](https://github.com/lightseekorg/tokenspeed/pull/1623) | merged | feat(amd): add gluon DSV4.1 CSA2 indexer | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-20 | [#1660](https://github.com/lightseekorg/tokenspeed/pull/1660) | merged | perf(dsv41): run the DSpark draft window attention on selected_attention | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-09-20 | [#1663](https://github.com/lightseekorg/tokenspeed/pull/1663) | merged | perf(dsv41): share the native decode schedule across layers in a forward | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-09-21 | [#1664](https://github.com/lightseekorg/tokenspeed/pull/1664) | merged | perf(moe): FlashInfer CUTLASS MXFP4 experts on Hopper (W4A16 auto, W4A8 opt-in) + V4.1 log fixes | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-09-21 | [#1686](https://github.com/lightseekorg/tokenspeed/pull/1686) | merged | perf(dsv41): fuse the DSpark decode prologue, draft tail and sampler sync into a handful of launches | `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` |
| 2026-09-22 | [#1701](https://github.com/lightseekorg/tokenspeed/pull/1701) | merged | refactor(kernel): clean up dsv4 mega moe apis | `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` |
| 2026-09-23 | [#1709](https://github.com/lightseekorg/tokenspeed/pull/1709) | merged | refactor(kernel): remove dsv4 pack topk router | `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-09-23 | [#1706](https://github.com/lightseekorg/tokenspeed/pull/1706) | merged | refactor(kernel): move top-k related kernel after moe_topk api | `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py`, `python/tokenspeed/runtime/layers/moe/topk.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` |
| 2026-09-25 | [#1748](https://github.com/lightseekorg/tokenspeed/pull/1748) | merged | ci: turn on dspark for dsv4.1 ci | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` |
| 2026-09-28 | [#1844](https://github.com/lightseekorg/tokenspeed/pull/1844) | merged | feat(dsv41): support vit batching | `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py` |
| 2026-09-29 | [#1841](https://github.com/lightseekorg/tokenspeed/pull/1841) | merged | fix(dcp): support FP8 query gathers and DeepGEMM V4 indexing | `python/tokenspeed/runtime/models/deepseek_v4.py` |
| 2026-09-30 | [#1863](https://github.com/lightseekorg/tokenspeed/pull/1863) | merged | perf(dsv41): skip decoder work for incomplete prefill chunks | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-04 | [#1971](https://github.com/lightseekorg/tokenspeed/pull/1971) | merged | refactor(linear): select V4.1 FP8 methods during construction | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-04 | [#1978](https://github.com/lightseekorg/tokenspeed/pull/1978) | merged | feat(numerics): rl-bitwise reproduces the trainer's operation order; in-switch all-reduce | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_config.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` |
| 2026-10-05 | [#1972](https://github.com/lightseekorg/tokenspeed/pull/1972) | merged | fix(test): restore loading dtype on failure and update V4.1 runtime tests | `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/model_loader/utils.py` |
| 2026-10-06 | [#2030](https://github.com/lightseekorg/tokenspeed/pull/2030) | merged | feat(amd): support DeepSeek V4.1 Flash with Gluon Petit | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-08 | [#2004](https://github.com/lightseekorg/tokenspeed/pull/2004) | merged | refactor(kernel): remove top-level operator exports | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-12 | [#2196](https://github.com/lightseekorg/tokenspeed/pull/2196) | merged | perf(amd): move DSv4.1 mHC and FP8 activation quantization to Gluon | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-14 | [#2310](https://github.com/lightseekorg/tokenspeed/pull/2310) | merged | refactor: remove deepseek v4 attention state and dependent runtime paths | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-15 | [#2359](https://github.com/lightseekorg/tokenspeed/pull/2359) | merged | chore(dsv41): drop explicit reasoning parser for dsv41 | `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` |
| 2026-10-15 | [#2352](https://github.com/lightseekorg/tokenspeed/pull/2352) | merged | refactor: remove deepseek v4 runtime leftovers | `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-15 | [#2079](https://github.com/lightseekorg/tokenspeed/pull/2079) | merged | perf(amd): speed up DeepSeek-V4.1-Flash on gfx1250 | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-16 | [#2283](https://github.com/lightseekorg/tokenspeed/pull/2283) | merged | perf(qsa): bound score work and add length-aware top-k | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` |
| 2026-10-17 | [#2466](https://github.com/lightseekorg/tokenspeed/pull/2466) | merged | ci: switch DeepSeek V4.1 Flash to the 1017 checkpoint | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` |
| 2026-10-17 | [#2292](https://github.com/lightseekorg/tokenspeed/pull/2292) | merged | fix(fp8): restore cached MXFP8 scales for DSV41 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-17 | [#2439](https://github.com/lightseekorg/tokenspeed/pull/2439) | merged | refactor(qsa): separate CUDA top-k and remove unused workspace | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` |
| 2026-10-17 | [#1770](https://github.com/lightseekorg/tokenspeed/pull/1770) | merged | perf(moe): Optimize DeepSeek-V4/V4.1 routing and expert execution | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-10-17 | [#2219](https://github.com/lightseekorg/tokenspeed/pull/2219) | merged | perf(dsv41): Fuse attention preprocessing and share Q quantization | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-10-17 | [#2290](https://github.com/lightseekorg/tokenspeed/pull/2290) | merged | perf(dsv41): Optimize sparse indexer scoring and Top-K preparation | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` |
| 2026-10-17 | [#2377](https://github.com/lightseekorg/tokenspeed/pull/2377) | merged | perf(dsv41): Reuse indexer metadata across attention layers | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-10-17 | [#2378](https://github.com/lightseekorg/tokenspeed/pull/2378) | merged | fix(dsv41): derive image routing masks from multimodal spans | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py` |
| 2026-10-18 | [#2477](https://github.com/lightseekorg/tokenspeed/pull/2477) | merged | fix(dsv41): address the post-merge review of the DSV4.1 performance PRs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-10-18 | [#2484](https://github.com/lightseekorg/tokenspeed/pull/2484) | merged | test(dsv41): run the V4.1 runtime tests in the per-commit CI suite | `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-10-18 | [#2494](https://github.com/lightseekorg/tokenspeed/pull/2494) | merged | test(kernel): consolidate torch references under numerics/torch | `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` |
| 2026-10-19 | [#2480](https://github.com/lightseekorg/tokenspeed/pull/2480) | merged | perf(dsv41): apply various fusion optimizations | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` |
| 2026-10-19 | [#2511](https://github.com/lightseekorg/tokenspeed/pull/2511) | merged | fix(dsv41): post-process weights after the loader frame releases them | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-10-19 | [#2479](https://github.com/lightseekorg/tokenspeed/pull/2479) | merged | fix(topk): refine overflowing CUDA persistent buckets | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` |
| 2026-10-20 | [#2512](https://github.com/lightseekorg/tokenspeed/pull/2512) | merged | fix(dspark): support dsv41 DSpark with TP1 attention and fused EP | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-10-20 | [#2274](https://github.com/lightseekorg/tokenspeed/pull/2274) | merged | feat(dsv41): context parallelism with QCP, KVP and DCP | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` |
| 2026-10-20 | [#2529](https://github.com/lightseekorg/tokenspeed/pull/2529) | merged | feat(numerics): plan batch-invariant kernels by capability | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` |
| 2026-10-22 | [#2491](https://github.com/lightseekorg/tokenspeed/pull/2491) | merged | perf(dsv41): speed up decode MoE experts and router on gfx950 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` |
| 2026-10-24 | [#2552](https://github.com/lightseekorg/tokenspeed/pull/2552) | merged | perf(dsv41): gather Engram embeddings from strided hash IDs | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-10-25 | [#2557](https://github.com/lightseekorg/tokenspeed/pull/2557) | merged | perf(dsv41): fuse indexer RoPE and projection-weight scaling | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-10-29 | [#2719](https://github.com/lightseekorg/tokenspeed/pull/2719) | merged | perf(amd): port gfx950 optimizations through 2026-10-26 to gfx1250 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` |
| 2026-10-31 | [#2835](https://github.com/lightseekorg/tokenspeed/pull/2835) | merged | refactor: remove DeepSeek V4 support | `test/runtime/test_deepseek_v41_tokenizer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-02 | [#2918](https://github.com/lightseekorg/tokenspeed/pull/2918) | merged | perf(dsv41): rotate the decode query tail in place, 8 heads per program | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-11-02 | [#2686](https://github.com/lightseekorg/tokenspeed/pull/2686) | merged | feat(dsv41): support model-wide QCP and KVP/DCP for PD serving | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-11-04 | [#2986](https://github.com/lightseekorg/tokenspeed/pull/2986) | merged | refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-04 | [#2964](https://github.com/lightseekorg/tokenspeed/pull/2964) | merged | perf(dsv41): batch native BF16 indexer scoring | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-11-05 | [#2858](https://github.com/lightseekorg/tokenspeed/pull/2858) | merged | perf(dsv41): retile gfx1250 indexer scoring and mHC projection | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-11-05 | [#2996](https://github.com/lightseekorg/tokenspeed/pull/2996) | merged | perf(dsv41): group paged queries and prepare native scores once | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-06 | [#3010](https://github.com/lightseekorg/tokenspeed/pull/3010) | merged | perf(dsv41): speed up the decode attention projections | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-06 | [#3028](https://github.com/lightseekorg/tokenspeed/pull/3028) | merged | perf(moe): run the DSV4.1 shared expert inside the MegaMoE launch | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-06 | [#3067](https://github.com/lightseekorg/tokenspeed/pull/3067) | merged | perf(dsv41): gather Engram host rows straight into wkv's MXFP8 input | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-11-06 | [#3094](https://github.com/lightseekorg/tokenspeed/pull/3094) | merged | test(dsv41): give the mega-MoE stand-in a shared_expert_fused field | `test/runtime/test_deepseek_v4_config.py` |
| 2026-11-07 | [#3102](https://github.com/lightseekorg/tokenspeed/pull/3102) | merged | perf: fuse V4.1 decode attention with FP8 output | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-07 | [#3126](https://github.com/lightseekorg/tokenspeed/pull/3126) | merged | perf(dsv41): batch prefill indexer requests into one call | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-07 | [#3135](https://github.com/lightseekorg/tokenspeed/pull/3135) | merged | perf(dsv41): batch prefill attention requests into one call | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` |
| 2026-11-07 | [#3149](https://github.com/lightseekorg/tokenspeed/pull/3149) | merged | fix(test): pass fused_decode_groups in the V4.1 batched-prefill tests | `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-08 | [#3139](https://github.com/lightseekorg/tokenspeed/pull/3139) | merged | perf(dsv41): fuse prefill attention FP8 output, DeepGEMM front GEMMs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-08 | [#3178](https://github.com/lightseekorg/tokenspeed/pull/3178) | merged | feat(model): mask DeepSeek V4.1 control tokens | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-12 | [#3348](https://github.com/lightseekorg/tokenspeed/pull/3348) | merged | fix(qsa): report unavailable native top-k | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` |
| 2026-11-14 | [#3161](https://github.com/lightseekorg/tokenspeed/pull/3161) | merged | perf(dsv41): gather each packed Engram host row once on the BF16 path | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-11-14 | [#3165](https://github.com/lightseekorg/tokenspeed/pull/3165) | merged | perf(dsv41): keep shared Engram host tables in 2 MiB-page host-NUMA memory | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-11-16 | [#3386](https://github.com/lightseekorg/tokenspeed/pull/3386) | merged | fix(dsv41): reduce prefill indexer workspace on Hopper | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-16 | [#3216](https://github.com/lightseekorg/tokenspeed/pull/3216) | merged | perf(dsv41): add adaptive DSpark verification | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-11-16 | [#3492](https://github.com/lightseekorg/tokenspeed/pull/3492) | merged | fix(dsv41): guard ordinary DP/EP layouts and add collective CI coverage | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-16 | [#3508](https://github.com/lightseekorg/tokenspeed/pull/3508) | merged | fix(dsv41): keep the native indexer on every Blackwell part | `test/runtime/test_deepseek_v41_cache.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` |
| 2026-11-16 | [#3504](https://github.com/lightseekorg/tokenspeed/pull/3504) | merged | perf(dsv41): exact decode indexer fast paths | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-11-30 | [#3591](https://github.com/lightseekorg/tokenspeed/pull/3591) | merged | perf(graph): reduce CUDA graph memory across DeepSeek V4.1 capture buckets | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-11-30 | [#3969](https://github.com/lightseekorg/tokenspeed/pull/3969) | merged | perf(dsv41): add opt-in BF16 head reduction for the Blackwell MQA indexer | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-11-30 | [#3892](https://github.com/lightseekorg/tokenspeed/pull/3892) | merged | feat(dsv41): read Engram shards directly over NVLink within and across engines | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-01 | [#3599](https://github.com/lightseekorg/tokenspeed/pull/3599) | merged | perf(graph): enable DeepSeek V4.1 CED prefill graph replay under attention DP | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-01 | [#3642](https://github.com/lightseekorg/tokenspeed/pull/3642) | merged | perf(attention): keep DeepSeek V4.1 mixed-batch outputs in FP8 | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-02 | [#3872](https://github.com/lightseekorg/tokenspeed/pull/3872) | merged | perf(attention): capture DeepSeek V4.1 prefill projections and KV writes | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py` |
| 2026-12-03 | [#3922](https://github.com/lightseekorg/tokenspeed/pull/3922) | merged | perf(v41,cache): eliminate layerwise L2 transfer, compressor, and MegaMHC serving JITs | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-03 | [#3891](https://github.com/lightseekorg/tokenspeed/pull/3891) | merged | perf(dsv41): declare layer_accesses_wait_for_load on DeepseekV41CachePool | `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-03 | [#3912](https://github.com/lightseekorg/tokenspeed/pull/3912) | merged | feat(moe): support online EPLB for DeepSeek V4.1 and DSpark | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-03 | [#4081](https://github.com/lightseekorg/tokenspeed/pull/4081) | merged | perf(deepseek-v41): fuse decode mHC boundaries with packed CuTe | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-12-04 | [#4211](https://github.com/lightseekorg/tokenspeed/pull/4211) | merged | refactor(kernel): remove the legacy dsv4 attention package | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-04 | [#4224](https://github.com/lightseekorg/tokenspeed/pull/4224) | merged | perf(dsv41): keep gfx950 decode collectives on Iris | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` |
| 2026-12-05 | [#4226](https://github.com/lightseekorg/tokenspeed/pull/4226) | merged | perf(dsv41): size gfx950 Gluon index logits tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-05 | [#4164](https://github.com/lightseekorg/tokenspeed/pull/4164) | merged | feat(dsv41): gfx950 decode monokernel for DeepSeek V4.1's FFN half | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-06 | [#3924](https://github.com/lightseekorg/tokenspeed/pull/3924) | merged | perf(v41,dspark): enable fixed-width sampled Markov drafting on Sonic backend | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-12-06 | [#3923](https://github.com/lightseekorg/tokenspeed/pull/3923) | merged | perf(dsv41): enable decode PDL, fuse final mHC norm, and scatter blacklist | `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-07 | [#4268](https://github.com/lightseekorg/tokenspeed/pull/4268) | merged | perf(dsv41): keep gfx950 all-reduces on Iris | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-12-08 | [#4329](https://github.com/lightseekorg/tokenspeed/pull/4329) | merged | fix(npu): correct V4.1 QCP workspace sizing and backend integration | `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-08 | [#4353](https://github.com/lightseekorg/tokenspeed/pull/4353) | merged | perf(dsv41): batch prefill indexing and run native projections on Asc… | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-08 | [#4339](https://github.com/lightseekorg/tokenspeed/pull/4339) | merged | feat(dsv41): admit attention DP over MoE TP | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-09 | [#4388](https://github.com/lightseekorg/tokenspeed/pull/4388) | merged | feat(dsv41): let Engram groups meet over TCP and load with runai_streamer | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `docs/recipes/deepseek-v4-1-flash.md`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-12-09 | [#3894](https://github.com/lightseekorg/tokenspeed/pull/3894) | merged | perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-09 | [#3863](https://github.com/lightseekorg/tokenspeed/pull/3863) | merged | perf(dsv41): vectorize prefill metadata/workspace dispatch and warm MXFP8 buckets | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-09 | [#3914](https://github.com/lightseekorg/tokenspeed/pull/3914) | merged | perf(dsv41): cap indexer query chunks at 8192 | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-09 | [#3902](https://github.com/lightseekorg/tokenspeed/pull/3902) | merged | perf(v41,kernel): cut per-call dispatch, plan hot projections, and expand warmups | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` |
| 2026-12-09 | [#4442](https://github.com/lightseekorg/tokenspeed/pull/4442) | merged | fix(deepseek_v41): free eager HC residuals without waiting for the HC stream | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-09 | [#4449](https://github.com/lightseekorg/tokenspeed/pull/4449) | merged | feat(dsv41): turn on prefill cuda graph for AMD | `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` |
| 2026-12-10 | [#4453](https://github.com/lightseekorg/tokenspeed/pull/4453) | merged | perf(dsv41): capture prefill attention projections and the CED source under attention TP on AMD | `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-12-10 | [#4407](https://github.com/lightseekorg/tokenspeed/pull/4407) | merged | perf(dsv41): fuse prefill attention and MoE input preparation on Asce… | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` |
| 2026-12-10 | [#4467](https://github.com/lightseekorg/tokenspeed/pull/4467) | merged | perf(dsv41): fuse prefill metadata and planar SWA writes on Ascend 950 | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-10 | [#4455](https://github.com/lightseekorg/tokenspeed/pull/4455) | merged | perf(dsv41): run the gfx950 MXFP8 decode GEMM on the scaled FP8 MFMA | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` |
| 2026-12-10 | [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) | merged | perf(dsv41): gfx950 full decode monokernel | `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-10 | [#4474](https://github.com/lightseekorg/tokenspeed/pull/4474) | merged | perf(dsv41): split the long-context prefill indexer over TP ranks on AMD | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-11 | [#4528](https://github.com/lightseekorg/tokenspeed/pull/4528) | merged | perf(dsv41): fuse Ascend decode and reuse selected KV across queries | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-11 | [#4521](https://github.com/lightseekorg/tokenspeed/pull/4521) | merged | perf(dsv41): fuse the gfx950 prefill mHC boundary into one pass over the residual | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-11 | [#4530](https://github.com/lightseekorg/tokenspeed/pull/4530) | merged | perf(dsv41): run C5-C8 decode steps through the gfx950 monokernel | `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` |
| 2026-12-11 | [#4535](https://github.com/lightseekorg/tokenspeed/pull/4535) | merged | perf(dsv41): optimize gfx950 decode selected attention | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py` |
| 2026-12-11 | [#4538](https://github.com/lightseekorg/tokenspeed/pull/4538) | merged | perf(dsv41): rotate the query and output inside the gfx950 prefill attention | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-13 | [#4590](https://github.com/lightseekorg/tokenspeed/pull/4590) | merged | test(dsv41): deflake the Engram graph captures and the HC-fork control | `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_engram.py` |
| 2026-12-13 | [#4534](https://github.com/lightseekorg/tokenspeed/pull/4534) | merged | perf(dsv41): optimize gfx950 decode indexer scoring and selection | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py` |
| 2026-12-13 | [#4554](https://github.com/lightseekorg/tokenspeed/pull/4554) | merged | perf(dsv41): optimize gfx950 decode selected attention with RoPE | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` |
| 2026-12-13 | [#4573](https://github.com/lightseekorg/tokenspeed/pull/4573) | merged | perf(dsv41): fuse the gfx950 decode all-reduces with the mHC post through an Iris Lamport two-shot | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-13 | [#4581](https://github.com/lightseekorg/tokenspeed/pull/4581) | merged | perf(dsv41): accelerate Ascend 950DT decode indexing, RoPE scatter an… | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` |
| 2026-12-13 | [#4227](https://github.com/lightseekorg/tokenspeed/pull/4227) | merged | perf(dsv41): fused RoPE cache writes on gfx950 and unpadded DSpark draft attention on AMD | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-13 | [#4566](https://github.com/lightseekorg/tokenspeed/pull/4566) | merged | perf(dsv41): fold the gfx950 decode query RoPE and SWA write into existing launches | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-13 | [#4578](https://github.com/lightseekorg/tokenspeed/pull/4578) | merged | perf(dsv41): fuse the gfx950 decode MoE preparation, shared expert and wo_a launches | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-13 | [#4594](https://github.com/lightseekorg/tokenspeed/pull/4594) | merged | perf(dsv41): add gluon mega_mhc for gfx950 decode | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-14 | [#4634](https://github.com/lightseekorg/tokenspeed/pull/4634) | merged | perf(dsv41): size the gfx950 decode indexer by the rows' visible keys | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py` |
| 2026-12-15 | [#4676](https://github.com/lightseekorg/tokenspeed/pull/4676) | merged | perf(dsv41): overlap the MoE shared expert with routing under HIP graphs | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-15 | [#4706](https://github.com/lightseekorg/tokenspeed/pull/4706) | merged | Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs" | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-15 | [#4704](https://github.com/lightseekorg/tokenspeed/pull/4704) | merged | feat(dspark): block verification for V4.1 DSpark with DP-local graphs | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-12-15 | [#4399](https://github.com/lightseekorg/tokenspeed/pull/4399) | merged | perf(dsv4): run the Gluon Petit shared expert on the aux stream | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/distributed/test_deepseek_v41_petit_shared_stream.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py` |
| 2026-12-15 | [#4731](https://github.com/lightseekorg/tokenspeed/pull/4731) | merged | feat(dspark): allow FlashInfer synthetic verification for V4.1 DSpark with DP-local graphs | `test/runtime/test_deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` |
| 2026-12-16 | [#4720](https://github.com/lightseekorg/tokenspeed/pull/4720) | merged | perf(dsv41): overlap the MoE shared expert with routing | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py` |
| 2026-12-16 | [#4691](https://github.com/lightseekorg/tokenspeed/pull/4691) | merged | test(agentx): add DeepSeek-V4.1-Flash FP4 GB300 PD benchmark recipe | `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/decode.sh`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/deployments.sh`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/prefill.sh` |
| 2026-12-16 | [#4689](https://github.com/lightseekorg/tokenspeed/pull/4689) | merged | perf(dsv41): optimize MoE routing, tiles and shared-expert on gfx950 | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py` |
| 2026-12-18 | [#4830](https://github.com/lightseekorg/tokenspeed/pull/4830) | merged | docs(recipes): use DeepSeek V4.1-Flash-1214, drop GLM5/5.2, share one Kimi K2 config | `docs/recipes/deepseek-v4-1-flash.md` |
| 2026-12-19 | [#4815](https://github.com/lightseekorg/tokenspeed/pull/4815) | merged | perf(dsv41): optimize gfx950 TP4 decode GEMMs and routed-MoE path selection | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` |
| 2026-12-20 | [#4940](https://github.com/lightseekorg/tokenspeed/pull/4940) | merged | feat(dspark): generate the first DeepSeek V4.1 draft block during prefill | `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dp_collectives.py` |
| 2026-12-20 | [#4968](https://github.com/lightseekorg/tokenspeed/pull/4968) | merged | docs(dsv41): add the MI355X TP4 agentic command | `docs/recipes/deepseek-v4-1-flash.md` |
| 2026-12-20 | [#4973](https://github.com/lightseekorg/tokenspeed/pull/4973) | merged | perf(dsv41): cap the TP4 decode monokernel at two requests | `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `docs/recipes/deepseek-v4-1-flash.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` |
| 2026-12-21 | [#4939](https://github.com/lightseekorg/tokenspeed/pull/4939) | merged | feat(dspark): support sampled V4.1 drafts with attention TP > 1 | `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-12-21 | [#4996](https://github.com/lightseekorg/tokenspeed/pull/4996) | merged | fix(dsv41): stop image encoding from waiting for the device | `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py` |
| 2026-12-21 | [#4941](https://github.com/lightseekorg/tokenspeed/pull/4941) | merged | perf(dsv41): reduce small-batch decode latency on NVIDIA Blackwell | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` |
| 2026-12-21 | [#4977](https://github.com/lightseekorg/tokenspeed/pull/4977) | merged | perf(dsv41): enable fused q-norm and SWA scatter with PDL on Blackwell | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-21 | [#4785](https://github.com/lightseekorg/tokenspeed/pull/4785) | merged | perf(dsv41): use MegaMHC FP8 on decode attention and direct FFN staging | `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-22 | [#4850](https://github.com/lightseekorg/tokenspeed/pull/4850) | merged | feat(moe): add NemoChonk latent MoE, ClampedRelu2 experts and MXFP8/MXFP4 quantization | `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` |
| 2026-12-22 | [#4946](https://github.com/lightseekorg/tokenspeed/pull/4946) | merged | perf(dspark): store greedy proposals as token IDs for DeepSeek V4.1 | `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py` |
| 2026-12-22 | [#4966](https://github.com/lightseekorg/tokenspeed/pull/4966) | merged | perf(v41): update replayable decode block tables directly from compact windows | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-22 | [#5049](https://github.com/lightseekorg/tokenspeed/pull/5049) | merged | perf(dsv41): lift the 10.3 arch cap on DeepSeek-V4.1 kernels and add a one-tray recipe | `docs/recipes/deepseek-v4-1-flash.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deepgemm.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md` |
| 2026-12-23 | [#5043](https://github.com/lightseekorg/tokenspeed/pull/5043) | merged | perf(dsv41): optimize Full indexer scheduling and metadata reuse during prefill | `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` |
| 2026-12-24 | [#5111](https://github.com/lightseekorg/tokenspeed/pull/5111) | merged | fix(dsv41): size the RoPE table for speculation past the context limit | `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-24 | [#5087](https://github.com/lightseekorg/tokenspeed/pull/5087) | merged | build(dsv41): pin tokenspeed-deepselect 1.1.0.post20261223 and lift the remaining 10.3 arch caps | `docs/recipes/deepseek-v4-1-flash.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` |
| 2026-12-24 | [#5164](https://github.com/lightseekorg/tokenspeed/pull/5164) | merged | perf(dsv41): canonicalize Engram group shards at load time | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py` |
| 2026-12-25 | [#5199](https://github.com/lightseekorg/tokenspeed/pull/5199) | merged | perf(dsv41): optimize MXFP8 lookups for CUDA Engram groups | `python/tokenspeed/runtime/models/deepseek_v41_engram.py` |
| 2026-12-25 | [#4978](https://github.com/lightseekorg/tokenspeed/pull/4978) | merged | feat(dsv41): support sub-engine Engram shard groups via namespaced stores | `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_engram.py` |

## Per-PR Diff Audit Cards

### PR #30 - feat(deepseek-v4): add mega_moe and compressed KV perf path

- Link: https://github.com/lightseekorg/tokenspeed/pull/30
- Status/date: merged / 2026-05-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`; associated commits `274b29c308e5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +6551/-674, 8307 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +594/-8 (602 lines); hunks: -1,3 +1,4; -11,8 +12,13; symbols: test_deepseek_v4_tokenizer_wrapper_uses_model_encoder, DummyTokenizer, __call__, encode, touching `test_deepseek_v4_tokenizer_wrapper_uses_model_encoder, DummyTokenizer, __call__`; `test/runtime/test_deepseek_v4_mega_moe.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: TestDeepseekV4MegaMoE, test_weight_loader_places_expert_shards, touching `TestDeepseekV4MegaMoE, test_weight_loader_places_expert_shards`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1979/-277 (2256 lines); hunks: -27,36 +27,68; -80,8 +112,26; symbols: is_blackwell, is_sm90_supported, _dequant_fp8_weight, _fp8_act_quant_dequant, touching `is_blackwell, is_sm90_supported, _dequant_fp8_weight`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +2093/-98 (2191 lines); hunks: -26,6 +26,8; -41,12 +43,31; symbols: DeepseekV4AttentionOpUnavailable, deepseek_v4_profile_scope, _deepseek_v4_fused_compressor_cache_enabled, _deepseek_v4_fused_indexer_mxfp4_enabled, touching `DeepseekV4AttentionOpUnavailable, deepseek_v4_profile_scope, _deepseek_v4_fused_compressor_cache_enabled`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +594/-8 (602 lines); hunks: -1,3 +1,4; -11,8 +12,13; symbols: test_deepseek_v4_tokenizer_wrapper_uses_model_encoder, DummyTokenizer, __call__, encode
  - `test/runtime/test_deepseek_v4_mega_moe.py` added +56/-0 (56 lines); hunks: -0,0 +1,56; symbols: TestDeepseekV4MegaMoE, test_weight_loader_places_expert_shards
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1979/-277 (2256 lines); hunks: -27,36 +27,68; -80,8 +112,26; symbols: is_blackwell, is_sm90_supported, _dequant_fp8_weight, _fp8_act_quant_dequant
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +2093/-98 (2191 lines); hunks: -26,6 +26,8; -41,12 +43,31; symbols: DeepseekV4AttentionOpUnavailable, deepseek_v4_profile_scope, _deepseek_v4_fused_compressor_cache_enabled, _deepseek_v4_fused_indexer_mxfp4_enabled
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +366/-242 (608 lines); hunks: -22,7 +22,12; -43,8 +48,49 @@ class DeepseekV4AttentionBackend(AttentionBackend):; symbols: DeepseekV4AttentionBackend, __init__, _get_prefill_workspace, _query_lens
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -1,3 +1,4 @@
+import argparse
@@ -11,8 +12,13 @@
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
+from tokenspeed.runtime.layers.attention.backends.deepseek_v4 import (
+    DeepseekV4AttentionBackend,
+)
diff -- test/runtime/test_deepseek_v4_mega_moe.py
@@ -0,0 +1,56 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -27,36 +27,68 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +594/-8; `test/runtime/test_deepseek_v4_mega_moe.py` added +56/-0
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1979/-277; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +2093/-98; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +366/-242; `python/tokenspeed/runtime/layers/deepseek_v4_mhc.py` added +415/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +169/-18; `python/tokenspeed/runtime/configs/model_config.py` modified +9/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51 - feat(deepseek-v4): add scheduler-managed sliding-window cache groups

- Link: https://github.com/lightseekorg/tokenspeed/pull/51
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`; associated commits `8bfaf73eb768`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +2962/-109, 4449 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +185/-17 (202 lines); hunks: -25,6 +25,7; -141,12 +142,15 @@ def get_added_vocab(self):; symbols: get_added_vocab, encode_messages, test_deepseek_v4_kv_pool_allocates_v4_cache_families, test_deepseek_v4_kv_pool_uses_compressed_storage_blocks_for_page256, touching `get_added_vocab, encode_messages, test_deepseek_v4_kv_pool_allocates_v4_cache_families`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +311/-19 (330 lines); hunks: -14,10 +14,23; -30,6 +43,8; symbols: DeepseekV4CacheLayout, swa_cell_bytes, storage_block_size, compressor_state_block_size, touching `DeepseekV4CacheLayout, swa_cell_bytes, storage_block_size`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +256/-10 (266 lines); hunks: -31,10 +31,19; -45,6 +54,8 @@ def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:; symbols: _swa_block_table, _cu_seqlens, DeepseekV4AttentionBackend, __init__, touching `_swa_block_table, _cu_seqlens, DeepseekV4AttentionBackend`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +120/-21 (141 lines); hunks: -88,6 +88,9; -1473,8 +1476,7 @@ def _deepseek_v4_padded_heads(num_local_heads: int) -> int:; symbols: _deepseek_v4_padded_heads, forward, touching `_deepseek_v4_padded_heads, forward`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +185/-17 (202 lines); hunks: -25,6 +25,7; -141,12 +142,15 @@ def get_added_vocab(self):; symbols: get_added_vocab, encode_messages, test_deepseek_v4_kv_pool_allocates_v4_cache_families, test_deepseek_v4_kv_pool_uses_compressed_storage_blocks_for_page256
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +311/-19 (330 lines); hunks: -14,10 +14,23; -30,6 +43,8; symbols: DeepseekV4CacheLayout, swa_cell_bytes, storage_block_size, compressor_state_block_size
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +256/-10 (266 lines); hunks: -31,10 +31,19; -45,6 +54,8 @@ def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:; symbols: _swa_block_table, _cu_seqlens, DeepseekV4AttentionBackend, __init__
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +120/-21 (141 lines); hunks: -88,6 +88,9; -1473,8 +1476,7 @@ def _deepseek_v4_padded_heads(num_local_heads: int) -> int:; symbols: _deepseek_v4_padded_heads, forward
  - `python/tokenspeed/runtime/configs/deepseek_v4_cache_spec.py` added +131/-0 (131 lines); hunks: -0,0 +1,131; symbols: v4_compressor_state_group_id, v4_compressed_kv_group_id, parse_v4_compressor_state_group_id, _compressed_kernel_block_size
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -25,6 +25,7 @@
+    _group_slot_mapping_from_raw,
@@ -141,12 +142,15 @@ def get_added_vocab(self):
-        with patch(
-            "tokenspeed.runtime.utils.hf_transformers_utils.AutoTokenizer.from_pretrained",
-            return_value=DummyTokenizer(),
-        ), patch(
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -14,10 +14,23 @@
+from typing import Any
+from tokenspeed.runtime.configs.deepseek_v4_cache_spec import (
+    V4_INDEXER_COMPRESSOR_STATE_GROUP_ID,
+    V4_KERNEL_BLOCK_ROWS,
+    V4_SWA_KV_GROUP_ID,
+    build_v4_cache_specs,
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -31,10 +31,19 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +185/-17
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +311/-19; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +256/-10; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +120/-21; `python/tokenspeed/runtime/configs/deepseek_v4_cache_spec.py` added +131/-0; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +110/-15; `python/tokenspeed/runtime/configs/paged_cache_spec.py` added +104/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #93 - feat(deepseek-v4): harden attention fast paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/93
- Status/date: merged / 2026-05-12
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`; associated commits `683df078b9c8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1809/-100, 2346 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +320/-0 (320 lines); hunks: -39,15 +39,19; -176,6 +180,7 @@ def test_deepseek_v4_server_args_cli_flags_round_trip(self):; symbols: test_deepseek_v4_server_args_cli_flags_round_trip, test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block, touching `test_deepseek_v4_server_args_cli_flags_round_trip, test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +298/-17 (315 lines); hunks: -34,7 +34,7; -49,6 +49,7; symbols: _deepseek_v4_gather_indexer_mxfp4_cache, _deepseek_v4_indexer_topk_from_logits, touching `_deepseek_v4_gather_indexer_mxfp4_cache, _deepseek_v4_indexer_topk_from_logits`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +231/-13 (244 lines); hunks: -19,9 +19,11; -34,6 +36,9; symbols: _swa_block_table, __init__, _get_prefill_workspace, touching `_swa_block_table, __init__, _get_prefill_workspace`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +163/-1 (164 lines); hunks: -1922,6 +1922,108 @@ def read_deepseek_v4_indexer_mxfp4_cache(; -2268,7 +2370,7 @@ def deepseek_v4_combine_topk_swa_indices(; symbols: read_deepseek_v4_indexer_mxfp4_cache, _deepseek_v4_gather_indexer_mxfp4_cache_kernel, deepseek_v4_gather_indexer_mxfp4_cache, read_deepseek_v4_indexer_fp8_cache, touching `read_deepseek_v4_indexer_mxfp4_cache, _deepseek_v4_gather_indexer_mxfp4_cache_kernel, deepseek_v4_gather_indexer_mxfp4_cache`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +320/-0 (320 lines); hunks: -39,15 +39,19; -176,6 +180,7 @@ def test_deepseek_v4_server_args_cli_flags_round_trip(self):; symbols: test_deepseek_v4_server_args_cli_flags_round_trip, test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +298/-17 (315 lines); hunks: -34,7 +34,7; -49,6 +49,7; symbols: _deepseek_v4_gather_indexer_mxfp4_cache, _deepseek_v4_indexer_topk_from_logits
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +231/-13 (244 lines); hunks: -19,9 +19,11; -34,6 +36,9; symbols: _swa_block_table, __init__, _get_prefill_workspace
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +163/-1 (164 lines); hunks: -1922,6 +1922,108 @@ def read_deepseek_v4_indexer_mxfp4_cache(; -2268,7 +2370,7 @@ def deepseek_v4_combine_topk_swa_indices(; symbols: read_deepseek_v4_indexer_mxfp4_cache, _deepseek_v4_gather_indexer_mxfp4_cache_kernel, deepseek_v4_gather_indexer_mxfp4_cache, read_deepseek_v4_indexer_fp8_cache
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/deepseek_v4_topk.cu` added +438/-0 (438 lines); hunks: -0,0 +1,438
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -39,15 +39,19 @@
+    DeepseekV4Attention,
+    _deepseek_v4_gather_indexer_mxfp4_cache,
+    _deepseek_v4_get_fp8_linear_deep_gemm,
+    _fp8_linear,
@@ -176,6 +180,7 @@ def test_deepseek_v4_server_args_cli_flags_round_trip(self):
+        self.assertEqual(ServerArgs.deepseek_v4_prefill_chunk_size, 4)
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -34,7 +34,7 @@
-from typing import Any, Callable, Iterable, Tuple
+from typing import Any, Callable, Iterable, Optional, Tuple
@@ -49,6 +49,7 @@
+from tokenspeed_kernel.ops.gemm.fp8_utils import per_token_group_quant_fp8
@@ -77,6 +78,7 @@
+    deepseek_v4_gather_indexer_mxfp4_cache,
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -19,9 +19,11 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +320/-0
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +298/-17; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +231/-13; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +163/-1; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/deepseek_v4_topk.cu` added +438/-0; `tokenspeed-kernel/python/setup.py` modified +160/-29; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/fp8_utils.py` modified +80/-24
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #122 - feat(deepseek-v4): support mixed prefill/decode batches

- Link: https://github.com/lightseekorg/tokenspeed/pull/122
- Status/date: merged / 2026-05-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `4d3b7dc8eb5e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +5315/-432, 3800 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2438/-335 (2773 lines); `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +444/-13 (457 lines); hunks: -14,6 +14,9; -56,10 +59,167 @@ def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:; symbols: _cu_seqlens, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata, touching `_cu_seqlens, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +48/-1 (49 lines); hunks: -2203,11 +2203,18 @@ def _deepseek_v4_compute_global_topk_indices_and_lens_ke...; -2245,6 +2252,7 @@ def deepseek_v4_compute_global_topk_indices_and_lens(; symbols: _deepseek_v4_compute_global_topk_indices_and_lens_kernel, deepseek_v4_compute_global_topk_indices_and_lens, touching `_deepseek_v4_compute_global_topk_indices_and_lens_kernel, deepseek_v4_compute_global_topk_indices_and_lens`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +35/-0 (35 lines); hunks: -234,6 +234,15 @@ class DeepseekV4ForwardMetadata:; -257,9 +266,35 @@ class DeepseekV4ForwardMetadata:; symbols: DeepseekV4ForwardMetadata, decode_req_count, decode_token_count, _use_decode_compressed_slot_cache, touching `DeepseekV4ForwardMetadata, decode_req_count, decode_token_count`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2438/-335 (2773 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +444/-13 (457 lines); hunks: -14,6 +14,9; -56,10 +59,167 @@ def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:; symbols: _cu_seqlens, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +48/-1 (49 lines); hunks: -2203,11 +2203,18 @@ def _deepseek_v4_compute_global_topk_indices_and_lens_ke...; -2245,6 +2252,7 @@ def deepseek_v4_compute_global_topk_indices_and_lens(; symbols: _deepseek_v4_compute_global_topk_indices_and_lens_kernel, deepseek_v4_compute_global_topk_indices_and_lens
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +35/-0 (35 lines); hunks: -234,6 +234,15 @@ class DeepseekV4ForwardMetadata:; -257,9 +266,35 @@ class DeepseekV4ForwardMetadata:; symbols: DeepseekV4ForwardMetadata, decode_req_count, decode_token_count, _use_decode_compressed_slot_cache
  - `test/runtime/test_deepseek_v4_config.py` modified +1253/-42 (1295 lines); hunks: -12,12 +12,17; -33,21 +38,26; symbols: test_config_registry, test_forward_mode_mixed_predicate, test_cuda_graph_group_table_padding_uses_dummy_page_rows, test_cuda_graph_replay_keeps_idle_actual_bs_with_padded_group_tables
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -14,6 +14,9 @@
+from tokenspeed_kernel.ops.attention.triton.deepseek_v4 import (
+    deepseek_v4_indexer_decode_metadata_compute,
+)
@@ -56,10 +59,167 @@ def _cu_seqlens(lengths: torch.Tensor) -> torch.Tensor:
+def _decode_positions_from_metadata(
+    metadata: DeepseekV4ForwardMetadata,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -2203,11 +2203,18 @@ def _deepseek_v4_compute_global_topk_indices_and_lens_kernel(
+    is_valid_token_ptr,
+    has_valid_token: tl.constexpr,
+    if has_valid_token:
+        is_valid_token = tl.load(is_valid_token_ptr + token_idx)
+        if not is_valid_token:
+            tl.store(topk_lens_ptr + token_idx, 0)
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -234,6 +234,15 @@ class DeepseekV4ForwardMetadata:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2438/-335; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +444/-13; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +48/-1; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +35/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` added +115/-0
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1253/-42
- Risk and verification: The diff ships test coverage in `test/runtime/kernels/test_trtllm_wrapper.py`, `test/runtime/test_cli_config_compat.py`, `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #157 - chore: use StreamFork in DSv4

- Link: https://github.com/lightseekorg/tokenspeed/pull/157
- Status/date: merged / 2026-05-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `be3efc5efaec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +18/-47, 108 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +18/-47 (65 lines); hunks: -34,7 +34,7; -126,6 +126,7; symbols: _deepseek_v4_indexer_decode_metadata, _deepseek_v4_sparse_attn_indexer, _deepseek_v4_maybe_execute_in_parallel, __init__, touching `_deepseek_v4_indexer_decode_metadata, _deepseek_v4_sparse_attn_indexer, _deepseek_v4_maybe_execute_in_parallel`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +18/-47 (65 lines); hunks: -34,7 +34,7; -126,6 +126,7; symbols: _deepseek_v4_indexer_decode_metadata, _deepseek_v4_sparse_attn_indexer, _deepseek_v4_maybe_execute_in_parallel, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -34,7 +34,7 @@
-from typing import Any, Callable, Iterable, Optional, Tuple
+from typing import Any, Iterable, Optional, Tuple
@@ -126,6 +126,7 @@
+from tokenspeed.runtime.utils.cuda_stream import StreamFork
@@ -1943,10 +1944,9 @@ def _deepseek_v4_indexer_decode_metadata(
-    # here, the per-layer
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +18/-47
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #172 - feat(deepseek-v4): add persistent topk path

- Link: https://github.com/lightseekorg/tokenspeed/pull/172
- Status/date: merged / 2026-05-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `a71bddc3a66a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1775/-1, 1994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +89/-0 (89 lines); hunks: -635,6 +635,7 @@ def _deepseek_v4_indexer_topk_from_cache_batched(; -702,6 +703,15 @@ def _deepseek_v4_indexer_topk_from_cache_batched(; symbols: _deepseek_v4_indexer_topk_from_cache_batched, _deepseek_v4_indexer_topk_from_logits, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode, touching `_deepseek_v4_indexer_topk_from_cache_batched, _deepseek_v4_indexer_topk_from_logits, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +89/-0 (89 lines); hunks: -635,6 +635,7 @@ def _deepseek_v4_indexer_topk_from_cache_batched(; -702,6 +703,15 @@ def _deepseek_v4_indexer_topk_from_cache_batched(; symbols: _deepseek_v4_indexer_topk_from_cache_batched, _deepseek_v4_indexer_topk_from_logits, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -635,6 +635,7 @@ def _deepseek_v4_indexer_topk_from_cache_batched(
+    persistent_topk_workspace: torch.Tensor | None = None,
@@ -702,6 +703,15 @@ def _deepseek_v4_indexer_topk_from_cache_batched(
+        if _deepseek_v4_try_persistent_topk(
+            logits,
+            compressed_lens,
+            topk,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +89/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_attention_ops.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #192 - feat(deepseek-v4): overlap routed and shared MoE experts

- Link: https://github.com/lightseekorg/tokenspeed/pull/192
- Status/date: merged / 2026-05-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `4e51bed84091`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +393/-88, 649 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +136/-87 (223 lines); hunks: -77,6 +77,7; -3205,21 +3206,20 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `test/runtime/test_deepseek_v4_config.py` modified +257/-1 (258 lines); hunks: -1,6 +1,6; -12,6 +12,7; symbols: test_forward_mode_mixed_predicate, _bind_deepseek_v4_moe_methods, _make_fake_deepseek_v4_moe, select_experts, touching `test_forward_mode_mixed_predicate, _bind_deepseek_v4_moe_methods, _make_fake_deepseek_v4_moe`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +136/-87 (223 lines); hunks: -77,6 +77,7; -3205,21 +3206,20 @@ def __init__(; symbols: __init__, forward
  - `test/runtime/test_deepseek_v4_config.py` modified +257/-1 (258 lines); hunks: -1,6 +1,6; -12,6 +12,7; symbols: test_forward_mode_mixed_predicate, _bind_deepseek_v4_moe_methods, _make_fake_deepseek_v4_moe, select_experts
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -77,6 +77,7 @@
+from tokenspeed.runtime.execution.cuda_graph_wrapper import get_is_capture_mode
@@ -3205,21 +3206,20 @@ def __init__(
-        is_shared_expert: bool = False,
-        tp = mapping.moe if is_shared_expert else mapping.dense
+        tp = mapping.dense
-            tp_rank=tp.tp_ep_rank if is_shared_expert else tp.tp_rank,
diff -- test/runtime/test_deepseek_v4_config.py
@@ -1,6 +1,6 @@
-from types import SimpleNamespace
+from types import MethodType, SimpleNamespace
@@ -12,6 +12,7 @@
+from tokenspeed.runtime.distributed import Mapping
@@ -44,6 +45,7 @@
+    DeepseekV4MoE,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +136/-87
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +257/-1
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #203 - refactor(deepseek-v4): clean up helper and kernel paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/203
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `63f64936377e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2857/-3486, 5414 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +323/-2524 (2847 lines); `python/tokenspeed/runtime/models/deepseek_v4.py` modified +206/-538 (744 lines); hunks: -27,12 +27,7; -47,25 +42,44; symbols: is_blackwell, is_sm90_supported, _deepseek_v4_router_gemm, _deepseek_v4_bf16_linear_fp32, touching `is_blackwell, is_sm90_supported, _deepseek_v4_router_gemm`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-121 (235 lines); hunks: -14,51 +14,47; -158,9 +154,7 @@ def _refresh_decode_indexer_schedule_metadata(; symbols: _swa_block_table, _cu_seqlens, _decode_positions_from_metadata, _refresh_decode_indexer_schedule_metadata, touching `_swa_block_table, _cu_seqlens, _decode_positions_from_metadata`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +57/-53 (110 lines); hunks: -20,10 +20,15; -32,37 +37,40; symbols: DeepseekV4CacheLayout, swa_token_stride, swa_scale_dim, swa_row_bytes, touching `DeepseekV4CacheLayout, swa_token_stride, swa_scale_dim`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +323/-2524 (2847 lines)
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +206/-538 (744 lines); hunks: -27,12 +27,7; -47,25 +42,44; symbols: is_blackwell, is_sm90_supported, _deepseek_v4_router_gemm, _deepseek_v4_bf16_linear_fp32
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-121 (235 lines); hunks: -14,51 +14,47; -158,9 +154,7 @@ def _refresh_decode_indexer_schedule_metadata(; symbols: _swa_block_table, _cu_seqlens, _decode_positions_from_metadata, _refresh_decode_indexer_schedule_metadata
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +57/-53 (110 lines); hunks: -20,10 +20,15; -32,37 +37,40; symbols: DeepseekV4CacheLayout, swa_token_stride, swa_scale_dim, swa_row_bytes
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +1662/-1 (1663 lines); hunks: -23,7 +23,1668; symbols: _deepseek_v4_mxfp4_e2m1_nibble, _deepseek_v4_fused_indexer_q_rope_hadamard_mxfp4_kernel, deepseek_v4_fused_indexer_q_rope_hadamard_mxfp4, _deepseek_v4_fused_sparse_compress_cache_kernel
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -27,12 +27,7 @@
-import glob
-import importlib
-import os
-import site
-import sys
@@ -47,25 +42,44 @@
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -14,51 +14,47 @@
+from tokenspeed_kernel.ops.attention.flash_mla import (
+    flash_mla_sparse_fwd,
+    flash_mla_with_kvcache,
+    get_mla_metadata,
+)
+from tokenspeed_kernel.registry import error_fn
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -20,10 +20,15 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +323/-2524; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +206/-538; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-121; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +57/-53; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +1662/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/cuda/deepseek_v4.py` added +57/-0
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +109/-85
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #213 - fix(deepseek-v4): refine cache sizing and shared expert comm

- Link: https://github.com/lightseekorg/tokenspeed/pull/213
- Status/date: merged / 2026-05-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `e0754f0b571d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +281/-181, 676 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +136/-65 (201 lines); hunks: -14,7 +14,8; -34,13 +35,15; symbols: cache_cell_size, _estimate_deepseek_v4_cache_bytes, _deepseek_v4_cache_group_page_bytes, profile_deepseek_v4_max_num_pages, touching `cache_cell_size, _estimate_deepseek_v4_cache_bytes, _deepseek_v4_cache_group_page_bytes`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +28/-62 (90 lines); hunks: -82,11 +82,7; -3388,22 +3384,29 @@ def _make_topk_output(; symbols: _make_topk_output, _forward_shared_experts, forward_mega_moe, touching `_make_topk_output, _forward_shared_experts, forward_mega_moe`; `test/runtime/test_deepseek_v4_config.py` modified +45/-51 (96 lines); hunks: -324,34 +324,36 @@ def __call__(self, states):; -360,48 +362,40 @@ class SharedExperts:; symbols: __call__, FakeCommManager, pre_dense_comm, post_dense_comm, touching `__call__, FakeCommManager, pre_dense_comm`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +136/-65 (201 lines); hunks: -14,7 +14,8; -34,13 +35,15; symbols: cache_cell_size, _estimate_deepseek_v4_cache_bytes, _deepseek_v4_cache_group_page_bytes, profile_deepseek_v4_max_num_pages
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +28/-62 (90 lines); hunks: -82,11 +82,7; -3388,22 +3384,29 @@ def _make_topk_output(; symbols: _make_topk_output, _forward_shared_experts, forward_mega_moe
  - `test/runtime/test_deepseek_v4_config.py` modified +45/-51 (96 lines); hunks: -324,34 +324,36 @@ def __call__(self, states):; -360,48 +362,40 @@ class SharedExperts:; symbols: __call__, FakeCommManager, pre_dense_comm, post_dense_comm
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -14,7 +14,8 @@
-from typing import Any
+from fractions import Fraction
+from typing import Any, Sequence
@@ -34,13 +35,15 @@
+    PagedCacheGroupSpec,
+from tokenspeed.runtime.utils.common import ceil_div
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -82,11 +82,7 @@
-from tokenspeed.runtime.distributed.comm_ops import (
-    all_reduce,
-    token_all_gather,
-    token_reduce_scatter,
-)
+from tokenspeed.runtime.distributed.comm_ops import all_reduce
diff -- test/runtime/test_deepseek_v4_config.py
@@ -324,34 +324,36 @@ def __call__(self, states):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +136/-65; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +28/-62
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +45/-51
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_v4_sliding_window_groups_smoke.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #224 - fix(deepseek-v4): enable DeepSeek-V4 unit tests on CI

- Link: https://github.com/lightseekorg/tokenspeed/pull/224
- Status/date: merged / 2026-05-23
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`; associated commits `2cce4a3b7963`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +24/-0, 61 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +24/-0 (24 lines); hunks: -1,8 +1,16; -14,6 +22,7; symbols: test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block, test_deepseek_v4_fused_hash_topk_matches_reference, test_deepseek_v4_fp8_activation_quant_matches_reference, touching `test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block, test_deepseek_v4_fused_hash_topk_matches_reference`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +24/-0 (24 lines); hunks: -1,8 +1,16; -14,6 +22,7; symbols: test_fp8_quantization_config, test_deepseek_v4_fp8_linear_deep_gemm_pads_partial_n_block, test_deepseek_v4_fused_hash_topk_matches_reference, test_deepseek_v4_fp8_activation_quant_matches_reference
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -1,8 +1,16 @@
+import os
+import sys
+# CI Registration (parsed via AST, runtime no-op)
+sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
+from ci_system.ci_register import register_cuda_ci
+register_cuda_ci(est_time=30, suite="runtime-1gpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +24/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #242 - refactor(deepseek-v4): clean up attention metadata and cache helpers

- Link: https://github.com/lightseekorg/tokenspeed/pull/242
- Status/date: merged / 2026-05-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `c5cc8c4ec74c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1598/-3483, 2547 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +847/-2622 (3469 lines); `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +148/-127 (275 lines); hunks: -38,6 +38,9; -47,7 +50,7; symbols: _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata, touching `_refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata`; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: DeepseekV4IndexerPrefillChunkPlan, DeepseekV4IndexerPrefillMetadata, max_gather_rows, empty, touching `DeepseekV4IndexerPrefillChunkPlan, DeepseekV4IndexerPrefillMetadata, max_gather_rows`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-128 (131 lines); hunks: -11,8 +11,8; -49,9 +49,6; symbols: _fp8_e4m3_pow2_bytes, _fp8_e4m3_pow2_dequant_rows, _e2m1_nibbles, _e2m1_values, touching `_fp8_e4m3_pow2_bytes, _fp8_e4m3_pow2_dequant_rows, _e2m1_nibbles`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +847/-2622 (3469 lines)
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +148/-127 (275 lines); hunks: -38,6 +38,9; -47,7 +50,7; symbols: _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: DeepseekV4IndexerPrefillChunkPlan, DeepseekV4IndexerPrefillMetadata, max_gather_rows, empty
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-128 (131 lines); hunks: -11,8 +11,8; -49,9 +49,6; symbols: _fp8_e4m3_pow2_bytes, _fp8_e4m3_pow2_dequant_rows, _e2m1_nibbles, _e2m1_values
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +37/-73 (110 lines); hunks: -437,28 +437,9 @@ def _group_slot_mapping_from_raw(; -477,35 +458,6 @@ class DeepseekV4ForwardMetadata:; symbols: _group_slot_mapping_from_raw, DeepseekV4ForwardMetadata, DeepseekV4CacheMetadata, decode_req_count
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -38,6 +38,9 @@
+from tokenspeed.runtime.layers.attention.deepseek_v4.metadata import (
+    DeepseekV4ForwardMetadata,
+)
@@ -47,7 +50,7 @@
-    DeepseekV4ForwardMetadata,
+    DeepseekV4CacheMetadata,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py
@@ -0,0 +1,157 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -11,8 +11,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +847/-2622; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +148/-127; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` added +157/-0; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-128; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +37/-73
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +336/-528
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #254 - fix(deepseek-v4): shard attn_sink for tensor-parallel > 1

- Link: https://github.com/lightseekorg/tokenspeed/pull/254
- Status/date: merged / 2026-05-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `4ddb95723feb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +26/-13, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +26/-13 (39 lines); hunks: -3159,12 +3159,15 @@ def __init__(; -3177,11 +3180,21 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +26/-13 (39 lines); hunks: -3159,12 +3159,15 @@ def __init__(; -3177,11 +3180,21 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -3159,12 +3159,15 @@ def __init__(
-        if self.num_heads % mapping.attn.tp_size != 0:
+        tp_rank = mapping.attn.tp_rank
+        tp_size = mapping.attn.tp_size
+        tp_group = mapping.attn.tp_group
+        if self.num_heads % tp_size != 0:
-                f"by attn_tp_size={mapping.attn.tp_size}"
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +26/-13
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #288 - refactor(deepseek-v4): native deep_gemm FP8 GEMM + snapshot fix

- Link: https://github.com/lightseekorg/tokenspeed/pull/288
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `1e634e34fc32`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +333/-227, 879 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +6/-95 (101 lines); hunks: -63,14 +63,10; -154,12 +150,6 @@ def _dequant_fp8_weight(layer: nn.Module, shape: tuple[int,...; symbols: _dequant_fp8_weight, _fp8_act_quant_dequant, _fp8_linear, touching `_dequant_fp8_weight, _fp8_act_quant_dequant, _fp8_linear`; `test/runtime/test_deepseek_v4_config.py` modified +0/-24 (24 lines); hunks: -85,7 +85,6; -2969,29 +2968,6 @@ def test_deepseek_v4_fused_hash_topk_matches_reference(se...; symbols: test_deepseek_v4_fused_hash_topk_matches_reference, test_deepseek_v4_fp8_activation_quant_matches_reference, test_packed_topk_router_logits_recover_weights_after_softmax, touching `test_deepseek_v4_fused_hash_topk_matches_reference, test_deepseek_v4_fp8_activation_quant_matches_reference, test_packed_topk_router_logits_recover_weights_after_softmax`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +6/-95 (101 lines); hunks: -63,14 +63,10; -154,12 +150,6 @@ def _dequant_fp8_weight(layer: nn.Module, shape: tuple[int,...; symbols: _dequant_fp8_weight, _fp8_act_quant_dequant, _fp8_linear
  - `test/runtime/test_deepseek_v4_config.py` modified +0/-24 (24 lines); hunks: -85,7 +85,6; -2969,29 +2968,6 @@ def test_deepseek_v4_fused_hash_topk_matches_reference(se...; symbols: test_deepseek_v4_fused_hash_topk_matches_reference, test_deepseek_v4_fp8_activation_quant_matches_reference, test_packed_topk_router_logits_recover_weights_after_softmax
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -63,14 +63,10 @@
-from tokenspeed_kernel.thirdparty.trtllm import (
-    per_token_group_quant_8bit as trtllm_fp8_quantize_1x128,
-)
-    DEEPSEEK_V4_FP8_BLOCK_SIZE,
@@ -154,12 +150,6 @@ def _dequant_fp8_weight(layer: nn.Module, shape: tuple[int, ...]) -> torch.Tenso
-    cache = getattr(layer, "_deepseek_v4_dequant_cache", None)
diff -- test/runtime/test_deepseek_v4_config.py
@@ -85,7 +85,6 @@
-    _fp8_act_quant_dequant,
@@ -2969,29 +2968,6 @@ def test_deepseek_v4_fused_hash_topk_matches_reference(self):
-    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
-    @unittest.skipUnless(
-        current_platform().is_blackwell_plus,
-        "trtllm fp8_quantize_1x128 kernel layout requires sm100+",
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +6/-95
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +0/-24
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_mxfp4_weights.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #207 - fix(deepseek-v4): close MTP acceptance gap

- Link: https://github.com/lightseekorg/tokenspeed/pull/207
- Status/date: merged / 2026-06-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `a8a2d0ead438`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +3120/-193, 4718 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +494/-46 (540 lines); hunks: -34,6 +34,7; -60,6 +61,15; symbols: _compressed_block_table_base_offsets, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache, __init__, touching `_compressed_block_table_base_offsets, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +148/-22 (170 lines); hunks: -72,6 +72,7; -81,6 +82,7; symbols: _deepseek_v4_metadata_matches_tokens, _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, _dequant_fp8_weight, touching `_deepseek_v4_metadata_matches_tokens, _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +129/-12 (141 lines); hunks: -15,7 +15,7; -401,6 +401,21 @@ def _safe_page_ids(; symbols: _safe_page_ids, _expand_group_values_for_tokens, _group_slot_mapping_from_raw, touching `_safe_page_ids, _expand_group_values_for_tokens, _group_slot_mapping_from_raw`; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` modified +2/-0 (2 lines); hunks: -17,6 +17,7; -137,6 +138,7 @@ class DeepseekV4ForwardMetadata:; symbols: DeepseekV4ForwardMetadata, touching `DeepseekV4ForwardMetadata`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +494/-46 (540 lines); hunks: -34,6 +34,7; -60,6 +61,15; symbols: _compressed_block_table_base_offsets, _decode_positions_from_metadata, _refresh_decode_indexer_plan_cache, __init__
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +148/-22 (170 lines); hunks: -72,6 +72,7; -81,6 +82,7; symbols: _deepseek_v4_metadata_matches_tokens, _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, _dequant_fp8_weight
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +129/-12 (141 lines); hunks: -15,7 +15,7; -401,6 +401,21 @@ def _safe_page_ids(; symbols: _safe_page_ids, _expand_group_values_for_tokens, _group_slot_mapping_from_raw
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` modified +2/-0 (2 lines); hunks: -17,6 +17,7; -137,6 +138,7 @@ class DeepseekV4ForwardMetadata:; symbols: DeepseekV4ForwardMetadata
  - `test/runtime/test_deepseek_v4_config.py` modified +1186/-6 (1192 lines); hunks: -35,12 +35,22; -62,6 +72,9; symbols: test_forward_mode_mixed_predicate, test_model_runner_forwards_supported_spec_step_idx, ModelWithSpecStep, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -34,6 +34,7 @@
+    v4_compressed_kv_group_id,
@@ -60,6 +61,15 @@
+def _compressed_block_table_base_offsets(
+    metadata: DeepseekV4ForwardMetadata,
+    compress_ratio: int,
+) -> torch.Tensor | None:
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -72,6 +72,7 @@
+    v4_compressed_kv_group_id,
@@ -81,6 +82,7 @@
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
@@ -100,6 +102,7 @@
+    _mask_invalid_graph_tokens,
@@ -144,6 +147,53 @@
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -15,7 +15,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +494/-46; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +148/-22; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +129/-12; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` modified +2/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +16/-1
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1186/-6
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_logits_processor.py`, `test/runtime/test_resolve_architecture.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #339 - perf(deepseek-v4): decode attention optimizations

- Link: https://github.com/lightseekorg/tokenspeed/pull/339
- Status/date: merged / 2026-06-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`; associated commits `b80268f3edf9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +584/-145, 1038 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +337/-86 (423 lines); hunks: -27,6 +27,7; -94,8 +95,8; symbols: __init__, forward, warmup_jit_variants, DeepseekV4MoE, touching `__init__, forward, warmup_jit_variants`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-51 (54 lines); hunks: -46,6 +46,9; -165,27 +168,6 @@ def _apply_gptj_rope_tail_rows(; symbols: _apply_gptj_rope_tail_rows, _apply_inverse_gptj_rope_tail, _fp8_e4m3_pow2_bytes, _deepseek_v4_hadamard_rotate, touching `_apply_gptj_rope_tail_rows, _apply_inverse_gptj_rope_tail, _fp8_e4m3_pow2_bytes`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -1864,6 +1864,12 @@ def init_forward_metadata_capture_cuda_graph(; -1875,8 +1881,9 @@ def init_forward_metadata_capture_cuda_graph(; symbols: init_forward_metadata_capture_cuda_graph, touching `init_forward_metadata_capture_cuda_graph`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +179/-0 (179 lines); hunks: -1789,3 +1789,182 @@ def deepseek_v4_indexer_decode_metadata_compute(; symbols: deepseek_v4_indexer_decode_metadata_compute, _deepseek_v4_fused_inv_rope_fp8_quant_per_head, deepseek_v4_fused_inv_rope_fp8_quant, touching `deepseek_v4_indexer_decode_metadata_compute, _deepseek_v4_fused_inv_rope_fp8_quant_per_head, deepseek_v4_fused_inv_rope_fp8_quant`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +337/-86 (423 lines); hunks: -27,6 +27,7; -94,8 +95,8; symbols: __init__, forward, warmup_jit_variants, DeepseekV4MoE
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-51 (54 lines); hunks: -46,6 +46,9; -165,27 +168,6 @@ def _apply_gptj_rope_tail_rows(; symbols: _apply_gptj_rope_tail_rows, _apply_inverse_gptj_rope_tail, _fp8_e4m3_pow2_bytes, _deepseek_v4_hadamard_rotate
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -1864,6 +1864,12 @@ def init_forward_metadata_capture_cuda_graph(; -1875,8 +1881,9 @@ def init_forward_metadata_capture_cuda_graph(; symbols: init_forward_metadata_capture_cuda_graph
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +179/-0 (179 lines); hunks: -1789,3 +1789,182 @@ def deepseek_v4_indexer_decode_metadata_compute(; symbols: deepseek_v4_indexer_decode_metadata_compute, _deepseek_v4_fused_inv_rope_fp8_quant_per_head, deepseek_v4_fused_inv_rope_fp8_quant
  - `test/runtime/test_deepseek_v4_mega_moe.py` modified +17/-0 (17 lines); hunks: -28,6 +28,7 @@ def test_weight_loader_places_expert_shards(self):; -51,6 +52,22 @@ def test_weight_loader_places_expert_shards(self):; symbols: test_weight_loader_places_expert_shards, test_init_stores_swiglu_limit
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -27,6 +27,7 @@
+import os
@@ -94,8 +95,8 @@
+    deepseek_v4_fused_inv_rope_fp8_quant,
-    deepseek_v4_inv_rope_grouped,
@@ -2098,6 +2099,7 @@ def __init__(
+        swiglu_limit: float | None,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -46,6 +46,9 @@
+from tokenspeed_kernel.ops.attention.triton.deepseek_v4 import (
+    deepseek_v4_fused_inv_rope_fp8_quant,
+)
@@ -165,27 +168,6 @@ def _apply_gptj_rope_tail_rows(
-def _apply_inverse_gptj_rope_tail(
-    x: torch.Tensor,
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -1864,6 +1864,12 @@ def init_forward_metadata_capture_cuda_graph(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +337/-86; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +3/-51; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +8/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +179/-0
  - tests: `test/runtime/test_deepseek_v4_mega_moe.py` modified +17/-0; `test/runtime/test_deepseek_v4_config.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #329 - feat: reduce DeepSeek V4 prefix state snapshots with replay reuse

- Link: https://github.com/lightseekorg/tokenspeed/pull/329
- Status/date: merged / 2026-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `11767316d0b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +1126/-204, 1995 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +46/-7 (53 lines); hunks: -13,6 +13,7; -511,10 +512,17 @@ def compressed_block_table(; symbols: compressed_block_table, safe_page_ids, DeepseekV4TokenToKVPool, __init__, touching `compressed_block_table, safe_page_ids, DeepseekV4TokenToKVPool`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +23/-25 (48 lines); hunks: -2784,17 +2784,18 @@ def forward(; -3210,22 +3211,19 @@ def forward(; symbols: forward, touching `forward`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +7/-10 (17 lines); hunks: -757,15 +757,14 @@ def _update_decode_swa_metadata(; -1192,11 +1191,9 @@ def _prefill_workspace(; symbols: _update_decode_swa_metadata, _prefill_workspace, touching `_update_decode_swa_metadata, _prefill_workspace`; `test/runtime/test_deepseek_v4_config.py` modified +102/-23 (125 lines); hunks: -2,6 +2,8; -70,6 +72,8; symbols: _make_deepseek_v4_forward_metadata, _v4_compressed_kv_tables, _mhc_sinkhorn_reference, touching `_make_deepseek_v4_forward_metadata, _v4_compressed_kv_tables, _mhc_sinkhorn_reference`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +46/-7 (53 lines); hunks: -13,6 +13,7; -511,10 +512,17 @@ def compressed_block_table(; symbols: compressed_block_table, safe_page_ids, DeepseekV4TokenToKVPool, __init__
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +23/-25 (48 lines); hunks: -2784,17 +2784,18 @@ def forward(; -3210,22 +3211,19 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +7/-10 (17 lines); hunks: -757,15 +757,14 @@ def _update_decode_swa_metadata(; -1192,11 +1191,9 @@ def _prefill_workspace(; symbols: _update_decode_swa_metadata, _prefill_workspace
  - `test/runtime/test_deepseek_v4_config.py` modified +102/-23 (125 lines); hunks: -2,6 +2,8; -70,6 +72,8; symbols: _make_deepseek_v4_forward_metadata, _v4_compressed_kv_tables, _mhc_sinkhorn_reference
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -13,6 +13,7 @@
+import logging
@@ -511,10 +512,17 @@ def compressed_block_table(
+        if compress_ratio <= 1:
+            return self.block_table
-        return table if table is not None else self.block_table
+        if table is None:
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -2784,17 +2784,18 @@ def forward(
-                if state_block_table is not None:
-                    state_slot_mapping = _group_slot_mapping_from_raw(
-                        positions,
-                        metadata.token_to_req_indices[: positions.numel()],
-                        state_block_table,
-                        state_block_size,
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -757,15 +757,14 @@ def _update_decode_swa_metadata(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +46/-7; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +23/-25; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +7/-10
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +102/-23
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_v4_sliding_window_groups_smoke.py`, `tokenspeed-scheduler/tests/cpp/test_paged_cache_replay.cpp`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #356 - fix(deepseek-v4): defer mega-MoE warmup and fix MoE TP weight loading

- Link: https://github.com/lightseekorg/tokenspeed/pull/356
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `c186ce616b9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +59/-31, 171 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +32/-21 (53 lines); hunks: -2243,17 +2243,19 @@ def finalize_weights(self) -> None:; -4117,7 +4119,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: finalize_weights, get_symm_buffer, load_weights, post_load_weights, touching `finalize_weights, get_symm_buffer, load_weights`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +32/-21 (53 lines); hunks: -2243,17 +2243,19 @@ def finalize_weights(self) -> None:; -4117,7 +4119,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: finalize_weights, get_symm_buffer, load_weights, post_load_weights
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -2243,17 +2243,19 @@ def finalize_weights(self) -> None:
-        self._transformed_l1_weights, self._transformed_l2_weights = (
-            deep_gemm.transform_weights_for_mega_moe(
-                (self.w13_weight.data.view(torch.int8).contiguous(), w13_scale),
-                (self.w2_weight.data.view(torch.int8).contiguous(), w2_scale),
-            )
+        l1, l2 = deep_gemm.transform_weights_for_mega_moe(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +32/-21
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/moe/backends/base.py`, `python/tokenspeed/runtime/layers/moe/backends/weight_loaders.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #375 - perf(deepseek-v4): decode kernel fusion and routing optimization

- Link: https://github.com/lightseekorg/tokenspeed/pull/375
- Status/date: merged / 2026-06-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `d57cf9f1619d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +392/-159, 703 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +42/-10 (52 lines); hunks: -292,13 +292,14 @@ def _deepseek_v4_fused_select_experts(; -312,12 +313,17 @@ def _deepseek_v4_fused_select_experts(; symbols: _deepseek_v4_fused_select_experts, deepseek_v4_select_experts, touching `_deepseek_v4_fused_select_experts, deepseek_v4_select_experts`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +42/-10 (52 lines); hunks: -292,13 +292,14 @@ def _deepseek_v4_fused_select_experts(; -312,12 +313,17 @@ def _deepseek_v4_fused_select_experts(; symbols: _deepseek_v4_fused_select_experts, deepseek_v4_select_experts
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -292,13 +292,14 @@ def _deepseek_v4_fused_select_experts(
-        or router_logits.shape[1] != 256
+    num_experts = router_logits.shape[1]
@@ -312,12 +313,17 @@ def _deepseek_v4_fused_select_experts(
+    if num_experts not in (256, 384) or top_k != 6 or not renormalize:
+        return None
+    logits_f32 = router_logits.float().contiguous()
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +42/-10
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v4.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/triton.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/routing_flash.cu`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #344 - ci(eval): add DeepSeek V4-Flash eval CI tasks

- Link: https://github.com/lightseekorg/tokenspeed/pull/344
- Status/date: merged / 2026-06-08
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml`; associated commits `462ab6fe721c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +102/-0, 104 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` added +53/-0 (53 lines); hunks: -0,0 +1,53; `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` added +49/-0 (49 lines); hunks: -0,0 +1,49.
- Code diff details:
  - `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` added +53/-0 (53 lines); hunks: -0,0 +1,53
  - `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` added +49/-0 (49 lines); hunks: -0,0 +1,49
- Key code excerpts:

```diff
diff -- test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml
@@ -0,0 +1,53 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-deepseek-v4-flash-mtp-gsm8k
+type: eval
+triggers:
+  - per-commit
+  - manual
diff -- test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml
@@ -0,0 +1,49 @@
+api_version: ci.tokenspeed.io/v1
+name: eval-deepseek-v4-flash-gsm8k
+type: eval
+triggers:
+  - per-commit
+  - manual
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` added +53/-0; `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` added +49/-0
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #361 - feat(deepseek-v4): support MTP prefix cache reuse

- Link: https://github.com/lightseekorg/tokenspeed/pull/361
- Status/date: merged / 2026-06-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`; associated commits `fd6b592449d0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +486/-60, 761 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-27 (65 lines); hunks: -1954,6 +1954,34 @@ def _deepseek_v4_sanitize_swa_slot_mapping(; -3597,14 +3625,12 @@ def forward(; symbols: _deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping, _attention_use_fp4_indexer_cache, forward, touching `_deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping, _attention_use_fp4_indexer_cache`; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` added +136/-0 (136 lines); hunks: -0,0 +1,136; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata, test_draft_idle_global_num_tokens_match_multi_step_decode_shape, touching `test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-27 (65 lines); hunks: -1954,6 +1954,34 @@ def _deepseek_v4_sanitize_swa_slot_mapping(; -3597,14 +3625,12 @@ def forward(; symbols: _deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping, _attention_use_fp4_indexer_cache, forward
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` added +136/-0 (136 lines); hunks: -0,0 +1,136; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata, test_draft_idle_global_num_tokens_match_multi_step_decode_shape
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -1954,6 +1954,34 @@ def _deepseek_v4_sanitize_swa_slot_mapping(
+def _deepseek_v4_swa_slot_mapping(
+    ctx: ForwardContext,
+    positions: torch.Tensor,
+    out_cache_loc: torch.Tensor,
+) -> torch.Tensor:
+    if positions.numel() == 0:
diff -- test/runtime/test_deepseek_v4_mtp_prefix_cache.py
@@ -0,0 +1,136 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-27
  - tests: `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` added +136/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `tokenspeed-scheduler/tests/cpp/test_paged_cache_replay.cpp`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #398 - perf(deepseek-v4): pre-compile deep_gemm JIT kernels at startup

- Link: https://github.com/lightseekorg/tokenspeed/pull/398
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `f13b16b25987`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +669/-73, 822 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +78/-73 (151 lines); hunks: -69,6 +69,7; -2387,71 +2388,6 @@ def forward(; symbols: forward, warmup_jit_variants, DeepseekV4MoE, __init__, touching `forward, warmup_jit_variants, DeepseekV4MoE`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +78/-73 (151 lines); hunks: -69,6 +69,7; -2387,71 +2388,6 @@ def forward(; symbols: forward, warmup_jit_variants, DeepseekV4MoE, __init__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -69,6 +69,7 @@
+    V4_KERNEL_BLOCK_ROWS,
@@ -2387,71 +2388,6 @@ def forward(
-    def warmup_jit_variants(self) -> None:
-        """Pre-compile every DeepGEMM mega-MoE tile this layer can hit at runtime.
-        DeepGEMM JITs ``fp8_fp4_mega_moe`` on first use and selects the tile
-        (``block_m``) from the per-rank token count -- roughly
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +78/-73
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/model_loader/loader.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/utils/env.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #427 - perf(deepseek-v4): dense deep_gemm warmup M-sweep + fp8_einsum coverage

- Link: https://github.com/lightseekorg/tokenspeed/pull/427
- Status/date: merged / 2026-06-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `4d0d32cf810c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +189/-164, 447 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +7/-2 (9 lines); hunks: -4189,14 +4189,19 @@ def _warmup_prefill_jit(self) -> None:; symbols: _warmup_prefill_jit, post_quant_warmup, get_model_config_for_expert_location, touching `_warmup_prefill_jit, post_quant_warmup, get_model_config_for_expert_location`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +7/-2 (9 lines); hunks: -4189,14 +4189,19 @@ def _warmup_prefill_jit(self) -> None:; symbols: _warmup_prefill_jit, post_quant_warmup, get_model_config_for_expert_location
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -4189,14 +4189,19 @@ def _warmup_prefill_jit(self) -> None:
-            max_tokens=min(getattr(config, "max_position_embeddings", 8192), 8192),
+            # Prefill GEMM/prenorm M is capped per forward by chunked_prefill_size
+            # (continuous batching), the same ceiling mega_moe warms to. Hardcoding
+            # 8192 would leave M in (8192, chunked_prefill_size] to JIT inline.
+            max_tokens=_deepseek_v4_mega_moe_max_num_tokens(),
-            deep_gemm.warmup_fp8_gemm_nt_from_model(self)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +7/-2
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v4.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/deep_gemm/warmup.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #503 - fix(spec): remove V4 MTP special forward modes

- Link: https://github.com/lightseekorg/tokenspeed/pull/503
- Status/date: merged / 2026-06-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`; associated commits `ed3f06314b3d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +189/-312, 1174 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +45/-63 (108 lines); hunks: -331,6 +331,22 @@ def _query_lens(; -356,21 +372,6 @@ def _query_lens(; symbols: _query_lens, init_forward_metadata, touching `_query_lens, init_forward_metadata`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +16/-24 (40 lines); hunks: -164,35 +164,31 @@ def _deepseek_v4_indexer_token_split(; -2966,11 +2962,7 @@ def prepare_decode_metadata(; symbols: _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, prepare_decode_metadata, run_compressor, touching `_deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, prepare_decode_metadata`; `test/runtime/test_deepseek_v4_config.py` modified +83/-89 (172 lines); hunks: -44,7 +44,6; -277,42 +276,13 @@ def test_forward_mode_mixed_predicate(self):; symbols: test_forward_mode_mixed_predicate, test_model_runner_forwards_supported_spec_step_idx, ModelWithSpecStep, test_deepseek_v4_indexer_token_split_treats_spec_modes_as_decode, touching `test_forward_mode_mixed_predicate, test_model_runner_forwards_supported_spec_step_idx, ModelWithSpecStep`; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +2/-2 (4 lines); hunks: -70,7 +70,7 @@ def test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_me...; -101,7 +101,7 @@ def test_deepseek_v4_swa_slot_mapping_falls_back_for_incompa...; symbols: test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata, touching `test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +45/-63 (108 lines); hunks: -331,6 +331,22 @@ def _query_lens(; -356,21 +372,6 @@ def _query_lens(; symbols: _query_lens, init_forward_metadata
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +16/-24 (40 lines); hunks: -164,35 +164,31 @@ def _deepseek_v4_indexer_token_split(; -2966,11 +2962,7 @@ def prepare_decode_metadata(; symbols: _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, prepare_decode_metadata, run_compressor
  - `test/runtime/test_deepseek_v4_config.py` modified +83/-89 (172 lines); hunks: -44,7 +44,6; -277,42 +276,13 @@ def test_forward_mode_mixed_predicate(self):; symbols: test_forward_mode_mixed_predicate, test_model_runner_forwards_supported_spec_step_idx, ModelWithSpecStep, test_deepseek_v4_indexer_token_split_treats_spec_modes_as_decode
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +2/-2 (4 lines); hunks: -70,7 +70,7 @@ def test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_me...; -101,7 +101,7 @@ def test_deepseek_v4_swa_slot_mapping_falls_back_for_incompa...; symbols: test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_falls_back_for_incompatible_draft_metadata
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -331,6 +331,22 @@ def _query_lens(
+            if forward_mode.is_decode() and num_tokens != bs:
+                if bs == 0:
+                    return torch.zeros(0, dtype=torch.int32, device=seq_lens.device)
+                if num_tokens % bs != 0:
+                    raise RuntimeError(
+                        "DeepSeek V4 packed decode metadata expects uniformly "
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -164,35 +164,31 @@ def _deepseek_v4_indexer_token_split(
-    if forward_mode is not None and (
-        forward_mode.is_decode()
-        or forward_mode.is_target_verify()
-        or forward_mode.is_draft_extend()
-    ):
+    if forward_mode is not None and forward_mode.is_decode():
diff -- test/runtime/test_deepseek_v4_config.py
@@ -44,7 +44,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +45/-63; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +16/-24
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +83/-89; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_dp_sampling_routing_metadata.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #529 - perf(deepseek-v4): deferred-state MHC forward for cross-layer fusion

- Link: https://github.com/lightseekorg/tokenspeed/pull/529
- Status/date: merged / 2026-06-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `520abd049ed2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +109/-22, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +77/-21 (98 lines); hunks: -106,6 +106,7; -391,6 +392,32 @@ def mhc_post(; symbols: mhc_post, mhc_fused_hc, hc_head, forward, touching `mhc_post, mhc_fused_hc, hc_head`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +77/-21 (98 lines); hunks: -106,6 +106,7; -391,6 +392,32 @@ def mhc_post(; symbols: mhc_post, mhc_fused_hc, hc_head, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -106,6 +106,7 @@
+from tokenspeed.runtime.layers.deepseek_v4_mhc import mhc_fused_hc as fast_mhc_fused_hc
@@ -391,6 +392,32 @@ def mhc_post(
+def mhc_fused_hc(
+    x_prev: torch.Tensor,
+    residual_prev: torch.Tensor,
+    post_prev: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +77/-21
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/deepseek_v4_mhc.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #583 - perf(deepseek-v4): enable MTP overlap scheduling with paged cache

- Link: https://github.com/lightseekorg/tokenspeed/pull/583
- Status/date: merged / 2026-07-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `754c34056c0f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +1492/-166, 2470 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +46/-19 (65 lines); hunks: -35,6 +35,9; -347,7 +350,13 @@ def _query_lens(; symbols: _query_lens, _query_lens_cpu, init_forward_metadata, forward_deepseek_v4_mixed, touching `_query_lens, _query_lens_cpu, init_forward_metadata`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +10/-0 (10 lines); hunks: -238,6 +238,8 @@ def profile_deepseek_v4_max_num_pages(; -265,6 +267,8 @@ def _bytes_for_pages(num_pages: int) -> int:; symbols: profile_deepseek_v4_max_num_pages, _bytes_for_pages, __init__, touching `profile_deepseek_v4_max_num_pages, _bytes_for_pages, __init__`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -172,7 +172,7 @@ def _deepseek_v4_indexer_token_split(; symbols: _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata, touching `_deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata`; `test/runtime/test_deepseek_v4_config.py` modified +152/-2 (154 lines); hunks: -1640,6 +1640,155 @@ def test_deepseek_v4_mixed_metadata_keeps_decode_rows_si...; -2256,7 +2405,7 @@ def fake_decode(**kwargs):; symbols: test_deepseek_v4_mixed_metadata_keeps_decode_rows_single_token, test_deepseek_v4_mixed_metadata_uses_runtime_verify_width, test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch, test_deepseek_v4_draft_keeps_mixed_step0_and_decode_step_metadata, touching `test_deepseek_v4_mixed_metadata_keeps_decode_rows_single_token, test_deepseek_v4_mixed_metadata_uses_runtime_verify_width, test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +46/-19 (65 lines); hunks: -35,6 +35,9; -347,7 +350,13 @@ def _query_lens(; symbols: _query_lens, _query_lens_cpu, init_forward_metadata, forward_deepseek_v4_mixed
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +10/-0 (10 lines); hunks: -238,6 +238,8 @@ def profile_deepseek_v4_max_num_pages(; -265,6 +267,8 @@ def _bytes_for_pages(num_pages: int) -> int:; symbols: profile_deepseek_v4_max_num_pages, _bytes_for_pages, __init__
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1/-1 (2 lines); hunks: -172,7 +172,7 @@ def _deepseek_v4_indexer_token_split(; symbols: _deepseek_v4_indexer_token_split, _deepseek_v4_forward_metadata
  - `test/runtime/test_deepseek_v4_config.py` modified +152/-2 (154 lines); hunks: -1640,6 +1640,155 @@ def test_deepseek_v4_mixed_metadata_keeps_decode_rows_si...; -2256,7 +2405,7 @@ def fake_decode(**kwargs):; symbols: test_deepseek_v4_mixed_metadata_keeps_decode_rows_single_token, test_deepseek_v4_mixed_metadata_uses_runtime_verify_width, test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch, test_deepseek_v4_draft_keeps_mixed_step0_and_decode_step_metadata
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -35,6 +35,9 @@
+from tokenspeed.runtime.configs.paged_cache_spec import (
+    compute_max_logical_pages_for_capture,
+)
@@ -347,7 +350,13 @@ def _query_lens(
-            lens = torch.ones(bs, dtype=torch.int32, device=seq_lens.device)
+            verify_width = max(1, int(self.speculative_num_draft_tokens))
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -238,6 +238,8 @@ def profile_deepseek_v4_max_num_pages(
+    decode_input_tokens: int = 1,
+    overlap_schedule_depth: int = 0,
@@ -265,6 +267,8 @@ def _bytes_for_pages(num_pages: int) -> int:
+            decode_input_tokens=decode_input_tokens,
+            overlap_schedule_depth=overlap_schedule_depth,
@@ -291,6 +295,8 @@ def _bytes_for_pages(num_pages: int) -> int:
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -172,7 +172,7 @@ def _deepseek_v4_indexer_token_split(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +46/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +10/-0; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +1/-1
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +152/-2
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_model_executor_retraction.py`, `test/runtime/test_v4_prefix_cache_metadata.py`, `test/runtime/test_v4_sliding_window_groups_smoke.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #614 - perf(deepseek-v4): sanitize SWA slot mapping once per step

- Link: https://github.com/lightseekorg/tokenspeed/pull/614
- Status/date: merged / 2026-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`; associated commits `b9df166b0fe9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +261/-34, 434 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-26 (64 lines); hunks: -1981,12 +1981,14 @@ def _deepseek_v4_padded_heads(num_local_heads: int) -> int:; -2000,26 +2002,46 @@ def _deepseek_v4_swa_slot_mapping(; symbols: _deepseek_v4_padded_heads, _deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping, _insert_swa_cache, touching `_deepseek_v4_padded_heads, _deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +13/-0 (13 lines); hunks: -1018,6 +1018,19 @@ def _require(; symbols: _require, get_swa_kv_buffer, swa_capacity_slots, get_compressed_kv_buffer_2d, touching `_require, get_swa_kv_buffer, swa_capacity_slots`; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +84/-3 (87 lines); hunks: -13,10 +13,19; -40,7 +49,7 @@ def test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_reque...; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_masks_invalid_and_overflow_slots, test_deepseek_v4_swa_slot_mapping_fails_closed_without_capacity, touching `test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_masks_invalid_and_overflow_slots`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-26 (64 lines); hunks: -1981,12 +1981,14 @@ def _deepseek_v4_padded_heads(num_local_heads: int) -> int:; -2000,26 +2002,46 @@ def _deepseek_v4_swa_slot_mapping(; symbols: _deepseek_v4_padded_heads, _deepseek_v4_sanitize_swa_slot_mapping, _deepseek_v4_swa_slot_mapping, _insert_swa_cache
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +13/-0 (13 lines); hunks: -1018,6 +1018,19 @@ def _require(; symbols: _require, get_swa_kv_buffer, swa_capacity_slots, get_compressed_kv_buffer_2d
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +84/-3 (87 lines); hunks: -13,10 +13,19; -40,7 +49,7 @@ def test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_reque...; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_masks_invalid_and_overflow_slots, test_deepseek_v4_swa_slot_mapping_fails_closed_without_capacity
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -1981,12 +1981,14 @@ def _deepseek_v4_padded_heads(num_local_heads: int) -> int:
-    swa_kv_cache: torch.Tensor,
-    block_size: int,
+    capacity: int,
+    # Fail closed: with no writable SWA capacity every slot is masked, so an
+    # unchecked mapping can never reach the fused cache-insert kernels.
+    if capacity <= 0:
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -1018,6 +1018,19 @@ def _require(
+    @property
+    def swa_capacity_slots(self) -> int:
+        """Writable SWA cache capacity shared by every layer, in token slots.
+        Every layer's SWA buffer is allocated with the same page count, so a
+        single capacity (pages * tokens per block) bounds the write-slot
+        mapping shared across layers. Returns 0 when no SWA buffers exist;
diff -- test/runtime/test_deepseek_v4_mtp_prefix_cache.py
@@ -13,10 +13,19 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +38/-26; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +13/-0
  - tests: `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +84/-3
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #620 - feat: add DeepSeek V4 L2 KV cache offload and perf optimize.

- Link: https://github.com/lightseekorg/tokenspeed/pull/620
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `c8385dcd7801`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +6146/-1190, 10178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +167/-24 (191 lines); hunks: -102,6 +102,7; -197,6 +198,77 @@ def _deepseek_v4_forward_metadata(ctx: ForwardContext):; symbols: _deepseek_v4_forward_metadata, _deepseek_v4_hca_active_token_offsets, _deepseek_v4_hca_active_token_indices, _dequant_fp8_weight, touching `_deepseek_v4_forward_metadata, _deepseek_v4_hca_active_token_offsets, _deepseek_v4_hca_active_token_indices`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +116/-0 (116 lines); hunks: -43,6 +43,9; -87,6 +90,7; symbols: deepseek_v4_hca_compress_kv_cache_insert, deepseek_v4_hca_direct_compress_kv_cache_insert, deepseek_v4_csa_compress_kv_cache_insert, touching `deepseek_v4_hca_compress_kv_cache_insert, deepseek_v4_hca_direct_compress_kv_cache_insert, deepseek_v4_csa_compress_kv_cache_insert`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +12/-33 (45 lines); hunks: -13,7 +13,6; -763,7 +762,7 @@ class DeepseekV4TokenToKVPool(BaseTokenToKVPool):; symbols: DeepseekV4TokenToKVPool, __init__, prefix_cache_required_group_ids, bind_paged_cache_scheduler, touching `DeepseekV4TokenToKVPool, __init__, prefix_cache_required_group_ids`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +349/-5 (354 lines); hunks: -41,7 +41,6; -51,6 +50,7; symbols: deepseek_v4_fused_indexer_q_rope_hadamard_mxfp4, _deepseek_v4_fused_sparse_compress_cache_kernel, deepseek_v4_fused_sparse_compress_cache_insert, touching `deepseek_v4_fused_indexer_q_rope_hadamard_mxfp4, _deepseek_v4_fused_sparse_compress_cache_kernel, deepseek_v4_fused_sparse_compress_cache_insert`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +167/-24 (191 lines); hunks: -102,6 +102,7; -197,6 +198,77 @@ def _deepseek_v4_forward_metadata(ctx: ForwardContext):; symbols: _deepseek_v4_forward_metadata, _deepseek_v4_hca_active_token_offsets, _deepseek_v4_hca_active_token_indices, _dequant_fp8_weight
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +116/-0 (116 lines); hunks: -43,6 +43,9; -87,6 +90,7; symbols: deepseek_v4_hca_compress_kv_cache_insert, deepseek_v4_hca_direct_compress_kv_cache_insert, deepseek_v4_csa_compress_kv_cache_insert
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +12/-33 (45 lines); hunks: -13,7 +13,6; -763,7 +762,7 @@ class DeepseekV4TokenToKVPool(BaseTokenToKVPool):; symbols: DeepseekV4TokenToKVPool, __init__, prefix_cache_required_group_ids, bind_paged_cache_scheduler
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +349/-5 (354 lines); hunks: -41,7 +41,6; -51,6 +50,7; symbols: deepseek_v4_fused_indexer_q_rope_hadamard_mxfp4, _deepseek_v4_fused_sparse_compress_cache_kernel, deepseek_v4_fused_sparse_compress_cache_insert
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -102,6 +102,7 @@
+    deepseek_v4_hca_direct_compress_kv_cache_insert,
@@ -197,6 +198,77 @@ def _deepseek_v4_forward_metadata(ctx: ForwardContext):
+def _deepseek_v4_hca_active_token_offsets(
+    ctx: ForwardContext,
+    metadata: DeepseekV4ForwardMetadata,
+    positions: torch.Tensor,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -43,6 +43,9 @@
+from tokenspeed_kernel.ops.attention.triton.deepseek_v4 import (
+    deepseek_v4_fused_hca_direct_compress_cache_insert as _triton_fused_hca_direct_compress_cache_insert,
+)
@@ -87,6 +90,7 @@
+    "deepseek_v4_hca_direct_compress_kv_cache_insert",
@@ -910,6 +914,118 @@ def deepseek_v4_hca_compress_kv_cache_insert(
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py
@@ -13,7 +13,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +167/-24; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +116/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v4.py` modified +12/-33; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/triton/deepseek_v4.py` modified +349/-5
- Risk and verification: The diff ships test coverage in `test/runtime/cache/test_deepseek_v4_l2_offload.py`, `test/runtime/cache/test_transfer_host_executor.py`, `test/runtime/test_deepseek_v4_attention_ops.py`, `test/runtime/test_flatkv_pd_shutdown.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #940 - Add DeepSeek V4 DSpark decoding and complete Flat KV replay support

- Link: https://github.com/lightseekorg/tokenspeed/pull/940
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/__init__.py` and 8 files; associated commits `a424bd389108`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +3793/-105, 4577 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` added +821/-0 (821 lines); hunks: -0,0 +1,821; symbols: _is_zero_initialized_expert_bias, count_dspark_stages, _block_dequant, _apply_dspark_hc_head, touching `_is_zero_initialized_expert_bias, count_dspark_stages, _block_dequant`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +305/-22 (327 lines); hunks: -13,6 +13,8; -242,6 +244,8 @@ class DeepseekV4AttentionBackend(AttentionBackend):; symbols: DeepseekV4AttentionBackend, __init__, _configure_cache_group_contract, configure_runtime, touching `DeepseekV4AttentionBackend, __init__, _configure_cache_group_contract`; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: dspark_fp8_quant_dequant, _dspark_fp8_linear, _quantize_dspark_non_rope, _dspark_output_projection, touching `dspark_fp8_quant_dequant, _dspark_fp8_linear, _quantize_dspark_non_rope`; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias, touching `_local_vocab_argmax, DSparkVanillaMarkov, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` added +821/-0 (821 lines); hunks: -0,0 +1,821; symbols: _is_zero_initialized_expert_bias, count_dspark_stages, _block_dequant, _apply_dspark_hc_head
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +305/-22 (327 lines); hunks: -13,6 +13,8; -242,6 +244,8 @@ class DeepseekV4AttentionBackend(AttentionBackend):; symbols: DeepseekV4AttentionBackend, __init__, _configure_cache_group_contract, configure_runtime
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` added +296/-0 (296 lines); hunks: -0,0 +1,296; symbols: dspark_fp8_quant_dequant, _dspark_fp8_linear, _quantize_dspark_non_rope, _dspark_output_projection
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` added +170/-0 (170 lines); hunks: -0,0 +1,170; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +48/-2 (50 lines); hunks: -4053,6 +4053,29 @@ def __init__(; -4075,6 +4098,8 @@ def forward(; symbols: __init__, set_dspark_layers_to_capture, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -0,0 +1,821 @@
+# SPDX-FileCopyrightText: Copyright (c) 2023 DeepSeek
+# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
+# SPDX-License-Identifier: MIT AND Apache-2.0
+"""Inference-only DeepSeek V4 DSpark draft model."""
+from __future__ import annotations
+import json
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -13,6 +13,8 @@
+from collections.abc import Mapping
@@ -242,6 +244,8 @@ class DeepseekV4AttentionBackend(AttentionBackend):
+    cache_group_tables_replace_draft_page_table = True
+    cache_active_pages_must_be_real = True
@@ -276,6 +280,9 @@ def __init__(self, config) -> None:
+        self._expected_cache_group_ids: tuple[str, ...] | None = None
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py
@@ -0,0 +1,296 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` added +821/-0; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +305/-22; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` added +296/-0; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` added +170/-0; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +48/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +1/-6
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1064/-11
- Risk and verification: The diff ships test coverage in `test/runtime/test_block_tables_bridge.py`, `test/runtime/test_cli_config_compat.py`, `test/runtime/test_cudagraph_per_group.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1048 - feat(deepseek-v4): run DeepSeek-V4-Flash on Hopper (SM90 FP8 indexer + DSpark)

- Link: https://github.com/lightseekorg/tokenspeed/pull/1048
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` and 7 files; associated commits `6a08766a33f3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 50 files, +1826/-855, 4555 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +197/-67 (264 lines); hunks: -93,8 +93,10; -131,7 +133,7; symbols: _deepseek_v4_indexer_topk_prefill_deepgemm, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode, _deepseek_v4_sparse_attn_indexer_native, touching `_deepseek_v4_indexer_topk_prefill_deepgemm, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode, _deepseek_v4_sparse_attn_indexer_native`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +192/-41 (233 lines); hunks: -87,8 +87,10; -239,23 +241,25 @@ def dequantize_deepseek_v4_fp8_ds_mla_cache(; symbols: dequantize_deepseek_v4_fp8_ds_mla_cache, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q_fp8, gather_paged_indexer_fp8_cache, touching `dequantize_deepseek_v4_fp8_ds_mla_cache, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q_fp8`; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +31/-2 (33 lines); hunks: -25,6 +25,7; -34,6 +35,7; symbols: _map_checkpoint_name, load_weights, dequant, touching `_map_checkpoint_name, load_weights, dequant`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +11/-3 (14 lines); hunks: -74,7 +74,7 @@ def build_deepseek_v4_cache_fields(; -220,8 +220,16 @@ def use_fp4_indexer(hf_config) -> bool:; symbols: build_deepseek_v4_cache_fields, solve_deepseek_v4_memory_layout, use_fp4_indexer, layout_and_fields, touching `build_deepseek_v4_cache_fields, solve_deepseek_v4_memory_layout, use_fp4_indexer`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +197/-67 (264 lines); hunks: -93,8 +93,10; -131,7 +133,7; symbols: _deepseek_v4_indexer_topk_prefill_deepgemm, _deepseek_v4_indexer_topk_from_cache_deepgemm_decode, _deepseek_v4_sparse_attn_indexer_native
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +192/-41 (233 lines); hunks: -87,8 +87,10; -239,23 +241,25 @@ def dequantize_deepseek_v4_fp8_ds_mla_cache(; symbols: dequantize_deepseek_v4_fp8_ds_mla_cache, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q_fp8, gather_paged_indexer_fp8_cache
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +31/-2 (33 lines); hunks: -25,6 +25,7; -34,6 +35,7; symbols: _map_checkpoint_name, load_weights, dequant
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +11/-3 (14 lines); hunks: -74,7 +74,7 @@ def build_deepseek_v4_cache_fields(; -220,8 +220,16 @@ def use_fp4_indexer(hf_config) -> bool:; symbols: build_deepseek_v4_cache_fields, solve_deepseek_v4_memory_layout, use_fp4_indexer, layout_and_fields
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +1/-5 (6 lines); hunks: -1939,13 +1939,9 @@ def init_cuda_graph_state(; -2004,7 +2000,7 @@ def init_cuda_graph_state(; symbols: init_cuda_graph_state
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -93,8 +93,10 @@
+    deepseek_v4_prepare_indexer_q_fp8,
+    gather_paged_indexer_fp8_cache,
@@ -131,7 +133,7 @@
-from tokenspeed.runtime.layers.quantization import Mxfp4Config
+from tokenspeed.runtime.layers.quantization import Fp8Config, Mxfp4Config
@@ -1377,12 +1379,15 @@ def _deepseek_v4_indexer_topk_prefill_deepgemm(
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -87,8 +87,10 @@
+    "deepseek_v4_prepare_indexer_q_fp8",
+    "gather_paged_indexer_fp8_cache",
@@ -239,23 +241,25 @@ def dequantize_deepseek_v4_fp8_ds_mla_cache(
-    flat_cache = cache_2d.reshape(-1)
-    page_base = pages * cache_2d.stride(0)
-    value_base = page_base + pos * token_stride
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -25,6 +25,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +197/-67; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +192/-41; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +31/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +11/-3; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +1/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +2/-0
  - tests: `test/runtime/test_deepseek_v4_hopper_fp8.py` added +282/-0; `test/runtime/test_deepseek_v4_config.py` modified +33/-4
- Risk and verification: The diff ships test coverage in `test/runtime/distributed/test_cache_pd_executors.py`, `test/runtime/distributed/test_mla_dsa_pd_contract.py`, `test/runtime/test_cache_metadata_kernel_table.py`, `test/runtime/test_cache_pool.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1095 - fix(deepseek-v4): honor routed expert checkpoint dtype

- Link: https://github.com/lightseekorg/tokenspeed/pull/1095
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `e4fc38b9043f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +141/-37, 260 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +40/-23 (63 lines); hunks: -2504,6 +2504,37 @@ def forward(; -2581,20 +2612,9 @@ def __init__(; symbols: forward, _deepseek_v4_routed_expert_quant_config, _deepseek_v4_expert_scale_parameter_name, DeepseekV4MoE, touching `forward, _deepseek_v4_routed_expert_quant_config, _deepseek_v4_expert_scale_parameter_name`; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +7/-9 (16 lines); hunks: -37,6 +37,7; -668,15 +669,12 @@ def _map_checkpoint_name(self, raw_name: str) -> str | None:; symbols: _map_checkpoint_name, touching `_map_checkpoint_name`; `test/runtime/test_deepseek_v4_config.py` modified +94/-5 (99 lines); hunks: -95,14 +95,20; -115,6 +121,7; symbols: test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, test_fp8_expert_contract_keeps_model_wide_fp8_config, test_expert_scale_name_follows_expert_format_and_backend, touching `test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, test_fp8_expert_contract_keeps_model_wide_fp8_config`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +40/-23 (63 lines); hunks: -2504,6 +2504,37 @@ def forward(; -2581,20 +2612,9 @@ def __init__(; symbols: forward, _deepseek_v4_routed_expert_quant_config, _deepseek_v4_expert_scale_parameter_name, DeepseekV4MoE
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +7/-9 (16 lines); hunks: -37,6 +37,7; -668,15 +669,12 @@ def _map_checkpoint_name(self, raw_name: str) -> str | None:; symbols: _map_checkpoint_name
  - `test/runtime/test_deepseek_v4_config.py` modified +94/-5 (99 lines); hunks: -95,14 +95,20; -115,6 +121,7; symbols: test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, test_fp8_expert_contract_keeps_model_wide_fp8_config, test_expert_scale_name_follows_expert_format_and_backend
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -2504,6 +2504,37 @@ def forward(
+def _deepseek_v4_routed_expert_quant_config(
+    config: PretrainedConfig,
+    quant_config: QuantizationConfig,
+) -> tuple[QuantizationConfig, bool]:
+    # ``quant_method=fp8`` describes the model-wide quantization, but DeepSeek
+    # V4 can still serialize routed experts as packed MXFP4. Prefer the explicit
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -37,6 +37,7 @@
+    _deepseek_v4_expert_scale_parameter_name,
@@ -668,15 +669,12 @@ def _map_checkpoint_name(self, raw_name: str) -> str | None:
-            # MegaMoE experts register block scales as ``w{13,2}_weight_scale``;
-            # the generic block-FP8 MoELayer (non-mega, e.g. flashinfer_cutlass
-            # on Hopper) registers ``..._weight_scale_inv``. Mirror
-            # DeepseekV4ForCausalLM._map_weight_name.
diff -- test/runtime/test_deepseek_v4_config.py
@@ -95,14 +95,20 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +40/-23; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +7/-9
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +94/-5
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1115 - perf(v4): avoid prefill host synchronizations

- Link: https://github.com/lightseekorg/tokenspeed/pull/1115
- Status/date: merged / 2026-08-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`; associated commits `18e5fd4bd49c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +417/-35, 521 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +268/-0 (268 lines); hunks: -3098,6 +3098,272 @@ def test_deepseek_v4_mixed_metadata_rejects_packed_token...; -4923,6 +5189,8 @@ def test_deepseek_v4_eager_draft_decode_refreshes_stale_gr...; symbols: test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch, test_deepseek_v4_prefill_metadata_uses_complete_cpu_mirrors, test_deepseek_v4_prefill_metadata_requires_complete_cpu_mirrors, test_deepseek_v4_prefill_workspace_bounds_use_cpu_mirrors, touching `test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch, test_deepseek_v4_prefill_metadata_uses_complete_cpu_mirrors, test_deepseek_v4_prefill_metadata_requires_complete_cpu_mirrors`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +149/-35 (184 lines); hunks: -960,7 +960,6 @@ def init_forward_metadata(; -969,6 +968,16 @@ def init_forward_metadata(; symbols: init_forward_metadata, _prefill_workspace, touching `init_forward_metadata, _prefill_workspace`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +268/-0 (268 lines); hunks: -3098,6 +3098,272 @@ def test_deepseek_v4_mixed_metadata_rejects_packed_token...; -4923,6 +5189,8 @@ def test_deepseek_v4_eager_draft_decode_refreshes_stale_gr...; symbols: test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch, test_deepseek_v4_prefill_metadata_uses_complete_cpu_mirrors, test_deepseek_v4_prefill_metadata_requires_complete_cpu_mirrors, test_deepseek_v4_prefill_workspace_bounds_use_cpu_mirrors
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +149/-35 (184 lines); hunks: -960,7 +960,6 @@ def init_forward_metadata(; -969,6 +968,16 @@ def init_forward_metadata(; symbols: init_forward_metadata, _prefill_workspace
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -3098,6 +3098,272 @@ def test_deepseek_v4_mixed_metadata_rejects_packed_token_mismatch(self):
+    def test_deepseek_v4_prefill_metadata_uses_complete_cpu_mirrors(self):
+        backend = DeepseekV4AttentionBackend(
+            SimpleNamespace(
+                prefix_granularity=64,
+                kernel_page_size=64,
+                device="cpu",
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -960,7 +960,6 @@ def init_forward_metadata(
-            seq_lens_cpu = seq_lens[:bs].to(dtype=torch.int32, device="cpu")
@@ -969,6 +968,16 @@ def init_forward_metadata(
+            if prefix_count == bs:
+                seq_lens_cpu = (
+                    extend_prefix_lens_cpu[:bs].to(dtype=torch.int32, device="cpu")
+                    + query_lens_cpu[:bs]
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +268/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +149/-35
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1116 - perf(v4): avoid DSpark prefill chunk synchronizations

- Link: https://github.com/lightseekorg/tokenspeed/pull/1116
- Status/date: merged / 2026-08-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`; associated commits `ceaf86ae17f5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +154/-2, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +31/-2 (33 lines); hunks: -294,9 +294,38 @@ def _seed_prefill_windows(; symbols: _seed_prefill_windows, touching `_seed_prefill_windows`.
- Code diff details:
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +31/-2 (33 lines); hunks: -294,9 +294,38 @@ def _seed_prefill_windows(; symbols: _seed_prefill_windows
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py
@@ -294,9 +294,38 @@ def _seed_prefill_windows(
+        if num_extends < 0:
+            raise ValueError(f"DSPARK num_extends must be non-negative: {num_extends}.")
+        if num_extends == 0:
+            return 0
+        # fill_input_buffers derives this host mirror from the same scheduler
+        # lengths as input_lengths_buf. Reading the CUDA buffer row-by-row here
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +31/-2
- Risk and verification: The diff ships test coverage in `test/runtime/test_dspark_proposal.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1201 - feat(deepseek-v4): add AMD MI350 support

- Link: https://github.com/lightseekorg/tokenspeed/pull/1201
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v4.py` and 9 files; associated commits `7cd7ca0b3028`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 89 files, +9794/-2363, 15992 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +440/-1080 (1520 lines); hunks: -27,42 +27,43; -81,6 +82,7; symbols: _dequant_fp8_weight, _deepseek_v4_router_gemm, _deepseek_v4_bf16_linear_fp32, _deepseek_v4_fused_select_experts, touching `_dequant_fp8_weight, _deepseek_v4_router_gemm, _deepseek_v4_bf16_linear_fp32`; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-166 (280 lines); hunks: -16,20 +16,19; -40,18 +39,9; symbols: _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata, __init__, touching `_refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata, __init__`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +64/-93 (157 lines); hunks: -25,38 +25,15; -76,17 +53,11; symbols: fused_qnorm_rope_kv_insert, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q, touching `fused_qnorm_rope_kv_insert, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +4/-11 (15 lines); hunks: -33,6 +33,7; -404,8 +405,7 @@ def num_lcm_blocks(self, layout: CacheLayout) -> int:; symbols: num_lcm_blocks, pool_options, _use_fp4_indexer, touching `num_lcm_blocks, pool_options, _use_fp4_indexer`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +440/-1080 (1520 lines); hunks: -27,42 +27,43; -81,6 +82,7; symbols: _dequant_fp8_weight, _deepseek_v4_router_gemm, _deepseek_v4_bf16_linear_fp32, _deepseek_v4_fused_select_experts
  - `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-166 (280 lines); hunks: -16,20 +16,19; -40,18 +39,9; symbols: _refresh_decode_indexer_plan_cache, _refresh_decode_indexer_schedule_metadata, __init__
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +64/-93 (157 lines); hunks: -25,38 +25,15; -76,17 +53,11; symbols: fused_qnorm_rope_kv_insert, deepseek_v4_prepare_indexer_q_mxfp4, deepseek_v4_prepare_indexer_q
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +4/-11 (15 lines); hunks: -33,6 +33,7; -404,8 +405,7 @@ def num_lcm_blocks(self, layout: CacheLayout) -> int:; symbols: num_lcm_blocks, pool_options, _use_fp4_indexer
  - `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +2/-4 (6 lines); hunks: -18,6 +18,7; -28,9 +29,6; symbols: _update_decode_compressed_slot_mapping
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -27,42 +27,43 @@
-import os
-try:
-    # Optional dependency; the module-level wrapper imports the external
-    # `deep_gemm` package unguarded, which is not installed in baseline V4
-    # builds. Callsites guard usage with `deep_gemm is not None`.
-    from tokenspeed_kernel.thirdparty import deep_gemm
diff -- python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py
@@ -16,20 +16,19 @@
-from tokenspeed_kernel.ops.attention.flash_mla import (
-    flash_mla_sparse_fwd,
-    flash_mla_with_kvcache,
-    get_mla_metadata,
+from tokenspeed_kernel import (
+    dsv4_build_dense_prefill_local_compressed_indices,
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py
@@ -25,38 +25,15 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +440/-1080; `python/tokenspeed/runtime/layers/attention/backends/deepseek_v4.py` modified +114/-166; `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` modified +64/-93; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +4/-11; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +2/-4; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` modified +2/-2
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +28/-142
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4-pro-evalscope-gsm8k-amd.yaml`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mega_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1251 - feat(deepseek-v4): support fp4 indexer and ep on amd

- Link: https://github.com/lightseekorg/tokenspeed/pull/1251
- Status/date: merged / 2026-08-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `0a47a2a6cf95`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1333/-135, 1977 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +119/-43 (162 lines); hunks: -505,8 +505,6 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(; -522,21 +520,25 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(; symbols: _deepseek_v4_indexer_prefill_request_gather_plan, touching `_deepseek_v4_indexer_prefill_request_gather_plan`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +119/-43 (162 lines); hunks: -505,8 +505,6 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(; -522,21 +520,25 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(; symbols: _deepseek_v4_indexer_prefill_request_gather_plan
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -505,8 +505,6 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(
-    total_k = sum(compressed_lens_list)
@@ -522,21 +520,25 @@ def _deepseek_v4_indexer_prefill_request_gather_plan(
+    total_k = sum(compressed_lens_list)
-        compressed_lens_list,
-        dtype=torch.int64,
-        device=device,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +119/-43
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4-pro-evalscope-gsm8k-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1364 - Rename DeepSeek V4 NextN model module

- Link: https://github.com/lightseekorg/tokenspeed/pull/1364
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4_next.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `0b1061eb9fe1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4_next.py` renamed +0/-0 (0 lines); `test/runtime/test_deepseek_v4_config.py` modified +1/-1 (2 lines); hunks: -144,7 +144,7.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4_next.py` renamed +0/-0 (0 lines)
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-1 (2 lines); hunks: -144,7 +144,7
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -144,7 +144,7 @@
-from tokenspeed.runtime.models.deepseek_v4_mtp import DeepseekV4ForCausalLMNextN
+from tokenspeed.runtime.models.deepseek_v4_next import DeepseekV4ForCausalLMNextN
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4_next.py` renamed +0/-0
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1366 - perf(topk): optimize persistent radix top-k for long sequences

- Link: https://github.com/lightseekorg/tokenspeed/pull/1366
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`; associated commits `b174a3186d9a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 8 files, +1560/-1323, 3252 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +1090/-1156 (2246 lines); hunks: -1,1327 +1,1261; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +121/-138 (259 lines); hunks: -445,6 +445,72 @@ namespace {; -457,149 +523,66 @@ void launch_persistent_topk(const TensorView& logits,.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +1090/-1156 (2246 lines); hunks: -1,1327 +1,1261
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +121/-138 (259 lines); hunks: -445,6 +445,72 @@ namespace {; -457,149 +523,66 @@ void launch_persistent_topk(const TensorView& logits,
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh
@@ -1,1327 +1,1261 @@
+ * SPDX-FileCopyrightText: Copyright contributors to the SGLang project
- * SPDX-FileCopyrightText: Copyright contributors to the sgl-kernel project
- * Persistent TopK Scheduler for CSA Indexer.
+ * DeepSeek-V4 persistent radix TopK.
+/// \file dsv4_persistent_topk.cuh
+/// \brief DeepSeek-V4 (DSA indexer) top-k implementation classes.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu
@@ -445,6 +445,72 @@ namespace {
+cudaError_t launch_persistent_cluster_topk(
+    const vllm::persistent::PersistentTopKParams& params,
+    uint32_t num_rows, uint32_t cluster_size, cudaStream_t stream,
+    void (*kernel)(vllm::persistent::PersistentTopKParams),
+    bool allow_nonportable_cluster_size = false) {
+  namespace P = vllm::persistent;
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +1090/-1156; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +121/-138
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #1404 - perf(v4): reduce decode path overhead

- Link: https://github.com/lightseekorg/tokenspeed/pull/1404
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4/slot_mappings.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` and 12 files; associated commits `ab7deb681e46`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 50 files, +4162/-164, 5586 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +132/-39 (171 lines); hunks: -18,6 +18,7; -27,9 +28,11; symbols: _refresh_decode_indexer_schedule_metadata, DeepseekV4AttentionBackend, __init__, _assert_active_cache_pages, touching `_refresh_decode_indexer_schedule_metadata, DeepseekV4AttentionBackend, __init__`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +103/-23 (126 lines); hunks: -61,7 +61,11; -249,6 +253,8 @@ def mhc_pre(; symbols: mhc_pre, mhc_fused_hc, pack_topk_as_router_logits, touching `mhc_pre, mhc_fused_hc, pack_topk_as_router_logits`; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +81/-12 (93 lines); hunks: -310,6 +310,11 @@ def __init__(; -328,29 +333,23 @@ def __init__(; symbols: __init__, _forward_stage, touching `__init__, _forward_stage`; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +15/-33 (48 lines); hunks: -17,7 +17,10; -135,39 +138,18 @@ def _update_decode_compressed_slot_mapping(; symbols: _update_decode_compressed_slot_mapping, touching `_update_decode_compressed_slot_mapping`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +132/-39 (171 lines); hunks: -18,6 +18,7; -27,9 +28,11; symbols: _refresh_decode_indexer_schedule_metadata, DeepseekV4AttentionBackend, __init__, _assert_active_cache_pages
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +103/-23 (126 lines); hunks: -61,7 +61,11; -249,6 +253,8 @@ def mhc_pre(; symbols: mhc_pre, mhc_fused_hc, pack_topk_as_router_logits
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +81/-12 (93 lines); hunks: -310,6 +310,11 @@ def __init__(; -328,29 +333,23 @@ def __init__(; symbols: __init__, _forward_stage
  - `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +15/-33 (48 lines); hunks: -17,7 +17,10; -135,39 +138,18 @@ def _update_decode_compressed_slot_mapping(; symbols: _update_decode_compressed_slot_mapping
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` modified +34/-2 (36 lines); hunks: -17,6 +17,9; -30,6 +33,14 @@ def dspark_fp8_quant_dequant(; symbols: dspark_fp8_quant_dequant, dspark_sparse_attn, _rmsnorm
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py
@@ -18,6 +18,7 @@
+    dsv4_padded_heads,
@@ -27,9 +28,11 @@
+    dsv4_decode_dense_compressed_indices_and_lens,
+    dsv4_validate_active_cache_pages,
@@ -62,7 +65,6 @@
-from tokenspeed.runtime.layers.attention.page_table import safe_page_ids
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -61,7 +61,11 @@
+from tokenspeed_kernel import (
+    pack_topk_router_logits,
+)
+    dsv4_group_slot_mapping,
@@ -249,6 +253,8 @@ def mhc_pre(
+    norm_weight: torch.Tensor | None,
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -310,6 +310,11 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +132/-39; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +103/-23; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +81/-12; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +15/-33; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/attention.py` modified +34/-2; `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +15/-15
- Risk and verification: The diff ships test coverage in `test/runtime/execution/test_draft_target_wiring.py`, `test/runtime/test_cache_pool.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_slot_mappings.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1428 - test: add DeepSeek V4 Flash agentic benchmark

- Link: https://github.com/lightseekorg/tokenspeed/pull/1428
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/build_swe_smith_dataset.patch`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py`; associated commits `ba1565df077b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +442/-0, 447 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: load_tokenizer, apply_chat_template, touching `load_tokenizer, apply_chat_template`; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +34/-0 (34 lines); hunks: -0,0 +1,34; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` added +150/-0 (150 lines); hunks: -0,0 +1,150; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/collect_outputs.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: num_gpus_from_config, decoded_tok_per_iter, collect, main, touching `num_gpus_from_config, decoded_tok_per_iter, collect`.
- Code diff details:
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py` added +93/-0 (93 lines); hunks: -0,0 +1,93; symbols: load_tokenizer, apply_chat_template
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +34/-0 (34 lines); hunks: -0,0 +1,34
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` added +150/-0 (150 lines); hunks: -0,0 +1,150
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/collect_outputs.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: num_gpus_from_config, decoded_tok_per_iter, collect, main
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/build_swe_smith_dataset.patch` added +55/-0 (55 lines); hunks: -0,0 +1,55
- Key code excerpts:

```diff
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py
@@ -0,0 +1,93 @@
+# MIT License
+#
+# Copyright (c) 2026 TokenSpeed contributors
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh
@@ -0,0 +1,34 @@
+#!/usr/bin/bash
+set -euo pipefail
+# Target verification and the DSpark draft use their validated MoE backends.
+exec ts serve \
+    --model deepseek-ai/DeepSeek-V4-Flash-0731 \
+    --trust-remote-code \
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh
@@ -0,0 +1,150 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/deepseek_v4_tokenizer.py` added +93/-0; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` added +34/-0; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` added +150/-0; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/collect_outputs.py` added +110/-0; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/build_swe_smith_dataset.patch` added +55/-0
- Risk and verification: The diff ships test coverage in `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/build_swe_smith_dataset.patch`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/collect_outputs.py`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1481 - test: update deepseek-v4-flash agentic bench

- Link: https://github.com/lightseekorg/tokenspeed/pull/1481
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh`; associated commits `2895cac9acea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +40/-17, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` modified +11/-17 (28 lines); hunks: -2,33 +2,27; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +28/-0 (28 lines); hunks: -0,0 +1,28; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` modified +1/-0 (1 lines); hunks: -35,6 +35,7 @@ fi.
- Code diff details:
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` modified +11/-17 (28 lines); hunks: -2,33 +2,27
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +28/-0 (28 lines); hunks: -0,0 +1,28
  - `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` modified +1/-0 (1 lines); hunks: -35,6 +35,7 @@ fi
- Key code excerpts:

```diff
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh
@@ -2,33 +2,27 @@
-# Target verification and the DSpark draft use their validated MoE backends.
-    --trust-remote-code \
-    --world-size 4 \
-    --moe-tp-size 1 \
-    --moe-backend flashinfer_trtllm \
-    --draft-moe-backend mega_moe \
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh
@@ -0,0 +1,28 @@
+#!/usr/bin/bash
+set -euo pipefail
+exec ts serve \
+    --model deepseek-ai/DeepSeek-V4-Flash-0731 \
+    --attn-tp-size 4 \
+    --dense-tp-size 4 \
diff -- test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh
@@ -35,6 +35,7 @@ fi
```

- Extracted files (not manually reviewed):
  - tests: `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh` modified +11/-17; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh` added +28/-0; `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/agentic_bench.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_ep4.sh`, `test/agentic_benchmark/deepseek_v4_flash/tokenspeed/configs/attn_tp4_moe_tp4.sh`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1504 - fix(deepseek v4): use BF16 LM head for DP attention

- Link: https://github.com/lightseekorg/tokenspeed/pull/1504
- Status/date: merged / 2026-09-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `efc2c294b127`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +12/-0, 19 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +12/-0 (12 lines); hunks: -3733,6 +3733,18 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, resolve_lm_head, set_dspark_layers_to_capture, touching `forward, DeepseekV4ForCausalLM, resolve_lm_head`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +12/-0 (12 lines); hunks: -3733,6 +3733,18 @@ def forward(; symbols: forward, DeepseekV4ForCausalLM, resolve_lm_head, set_dspark_layers_to_capture
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -3733,6 +3733,18 @@ def forward(
+    def resolve_lm_head(
+        self,
+        config: PretrainedConfig,
+        quant_config: QuantizationConfig | None,
+        prefix: str,
+    ) -> nn.Module:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +12/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #1531 - feat(amd): enable DeepSeek V4 on gfx1250 with portable Triton

- Link: https://github.com/lightseekorg/tokenspeed/pull/1531
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `de03e84fbd28`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 15 files, +1754/-80, 2082 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` added +305/-0 (305 lines); hunks: -0,0 +1,305; symbols: test_router_matches_reference, test_router_ties_and_graph_replay, run, test_router_nan_logits_keep_expert_ids_in_range, touching `test_router_matches_reference, test_router_ties_and_graph_replay, run`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/indexer.py` added +490/-0 (490 lines); hunks: -0,0 +1,490; symbols: _unpack_mxfp4, _mxfp4_logits_kernel, _indexer_logits, _select_topk, touching `_unpack_mxfp4, _mxfp4_logits_kernel, _indexer_logits`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/dsv4.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _select_experts_kernel, triton_dsv4_select_experts, touching `_select_experts_kernel, triton_dsv4_select_experts`; `tokenspeed-kernel/README.md` modified +0/-35 (35 lines); hunks: -182,41 +182,6 @@ value out of TokenSpeed-kernel; but one can also directly c....
- Code diff details:
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` added +305/-0 (305 lines); hunks: -0,0 +1,305; symbols: test_router_matches_reference, test_router_ties_and_graph_replay, run, test_router_nan_logits_keep_expert_ids_in_range
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/indexer.py` added +490/-0 (490 lines); hunks: -0,0 +1,490; symbols: _unpack_mxfp4, _mxfp4_logits_kernel, _indexer_logits, _select_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/dsv4.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: _select_experts_kernel, triton_dsv4_select_experts
  - `tokenspeed-kernel/README.md` modified +0/-35 (35 lines); hunks: -182,41 +182,6 @@ value out of TokenSpeed-kernel; but one can also directly c...
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/__init__.py` added +19/-0 (19 lines); hunks: -0,0 +1,19
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -0,0 +1,305 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/indexer.py
@@ -0,0 +1,490 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/dsv4.py
@@ -0,0 +1,189 @@
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` added +305/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/indexer.py` added +490/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/triton/dsv4.py` added +189/-0; `tokenspeed-kernel/README.md` modified +0/-35; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/_triton/__init__.py` added +19/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/triton.py` modified +10/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv4/__init__.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1498 - feat(dcp): Add DeepSeek V4 decode context parallelism

- Link: https://github.com/lightseekorg/tokenspeed/pull/1498
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4/graph_buffers.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v4_ops.py` and 11 files; associated commits `9fb644168384`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +4232/-575, 7317 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104 (480 lines); hunks: -7,9 +7,16; -24,6 +31,7; symbols: _refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract, _init_cache_group_latches, touching `_refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract`; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19 (199 lines); hunks: -7,9 +7,16; -21,19 +28,26; symbols: _compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables, touching `_compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +32/-8 (40 lines); hunks: -40,6 +40,7; -112,7 +113,7 @@ def v4_compressor_state_spec(ratio: int, *, c4_state_window:...; symbols: v4_compressor_state_spec, v4_compressed_kv_spec, v4_indexer_kv_spec, v4_indexer_state_spec, touching `v4_compressor_state_spec, v4_compressed_kv_spec, v4_indexer_kv_spec`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +21/-14 (35 lines); hunks: -1265,7 +1265,7 @@ def _deepseek_v4_sparse_attn_indexer(; -1304,14 +1304,14 @@ def _deepseek_v4_sparse_attn_indexer(; symbols: _deepseek_v4_sparse_attn_indexer, resolve_state_slots, resolve_compressed_slots, touching `_deepseek_v4_sparse_attn_indexer, resolve_state_slots, resolve_compressed_slots`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104 (480 lines); hunks: -7,9 +7,16; -24,6 +31,7; symbols: _refresh_decode_indexer_plan_cache, __init__, _configure_cache_group_contract, _init_cache_group_latches
  - `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19 (199 lines); hunks: -7,9 +7,16; -21,19 +28,26; symbols: _compressed_boundary_mask, DeepseekV4CacheMetadata, from_group_tables
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +32/-8 (40 lines); hunks: -40,6 +40,7; -112,7 +113,7 @@ def v4_compressor_state_spec(ratio: int, *, c4_state_window:...; symbols: v4_compressor_state_spec, v4_compressed_kv_spec, v4_indexer_kv_spec, v4_indexer_state_spec
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +21/-14 (35 lines); hunks: -1265,7 +1265,7 @@ def _deepseek_v4_sparse_attn_indexer(; -1304,14 +1304,14 @@ def _deepseek_v4_sparse_attn_indexer(; symbols: _deepseek_v4_sparse_attn_indexer, resolve_state_slots, resolve_compressed_slots
  - `python/tokenspeed/runtime/layers/attention/backends/cache_metadata.py` modified +26/-6 (32 lines); hunks: -28,7 +28,7; -46,6 +46,7 @@ class CacheBatchMetadata:; symbols: CacheBatchMetadata, __init__, from_forward_op
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py
@@ -7,9 +7,16 @@
+# The above copyright notice and this permission notice shall be included in
+# all copies or substantial portions of the Software.
+#
-# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
+# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
+# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py
@@ -7,9 +7,16 @@
+# The above copyright notice and this permission notice shall be included in
+# all copies or substantial portions of the Software.
+#
-# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
+# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
+# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py
@@ -40,6 +40,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +376/-104; `python/tokenspeed/runtime/layers/attention/kv_cache/hybrid_deepseek_v4.py` modified +180/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +32/-8; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +21/-14; `python/tokenspeed/runtime/layers/attention/backends/cache_metadata.py` modified +26/-6; `python/tokenspeed/runtime/layers/attention/deepseek_v4/metadata.py` modified +27/-2
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4-flash-dcp4-mtp-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`, `test/runtime/test_dcp_cache_contract.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1549 - feat(model): support basic deepseek v4.1 flash

- Link: https://github.com/lightseekorg/tokenspeed/pull/1549
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` and 20 files; associated commits `eaa58e30be06`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 87 files, +18837/-99, 19915 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0 (1645 lines); hunks: -0,0 +1,1645; symbols: v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod, apply, touching `v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0 (1413 lines); hunks: -0,0 +1,1413; symbols: V41CompressorPlan, allocate, window, V41Metadata, touching `V41CompressorPlan, allocate, window`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0 (892 lines); hunks: -0,0 +1,892; symbols: is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers, EngramLayout, touching `is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers`; `test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding, touching `base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0 (1645 lines); hunks: -0,0 +1,1645; symbols: v41_quantize_fp8, v41_mxfp8_config, _ReferenceFp8LinearMethod, apply
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0 (1413 lines); hunks: -0,0 +1,1413; symbols: V41CompressorPlan, allocate, window, V41Metadata
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0 (892 lines); hunks: -0,0 +1,892; symbols: is_engram_embed_checkpoint_name, build_compressed_token_map, compute_hash_multipliers, EngramLayout
  - `test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0 (468 lines); hunks: -0,0 +1,468; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` added +353/-0 (353 lines); hunks: -0,0 +1,353; symbols: _quantized_kv, _WindowAttention, __init__, query_metadata
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` added +1645/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` added +1413/-0; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` added +892/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` added +353/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` added +280/-0; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` added +126/-0
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` added +468/-0
- Risk and verification: The diff ships test coverage in `test/cli/test_logprefix.py`, `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_cache_pd_shutdown.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1552 - feat(model): support basic deepseek v4.1 flash for amd

- Link: https://github.com/lightseekorg/tokenspeed/pull/1552
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py` and 7 files; associated commits `df3fe8aefef7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +61/-21, 228 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1 (7 lines); hunks: -34,6 +34,7; -95,11 +96,14 @@ def forward_v41(; symbols: forward_v41, _main_input, _main_kv, touching `forward_v41, _main_input, _main_kv`; `test/runtime/run_deepseek_v41_eval.py` modified +8/-3 (11 lines); hunks: -21,8 +21,9; -131,6 +132,8 @@ def main():; symbols: main, touching `main`; `test/runtime/test_deepseek_v41_eval.py` modified +8/-0 (8 lines); hunks: -258,6 +258,10 @@ def main_env(tmp_path, report, monkeypatch):; -347,6 +351,10 @@ def test_full_eval_writes_result_only_after_completion(; symbols: main_env, test_full_eval_writes_result_only_after_completion, touching `main_env, test_full_eval_writes_result_only_after_completion`; `test/runtime/test_deepseek_v41_config.py` modified +3/-2 (5 lines); hunks: -213,6 +213,7 @@ def test_registry_and_wrapper_roundtrip(config_dir, tmp_path):; -343,7 +344,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend, touching `test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1 (7 lines); hunks: -34,6 +34,7; -95,11 +96,14 @@ def forward_v41(; symbols: forward_v41, _main_input, _main_kv
  - `test/runtime/run_deepseek_v41_eval.py` modified +8/-3 (11 lines); hunks: -21,8 +21,9; -131,6 +132,8 @@ def main():; symbols: main
  - `test/runtime/test_deepseek_v41_eval.py` modified +8/-0 (8 lines); hunks: -258,6 +258,10 @@ def main_env(tmp_path, report, monkeypatch):; -347,6 +351,10 @@ def test_full_eval_writes_result_only_after_completion(; symbols: main_env, test_full_eval_writes_result_only_after_completion
  - `test/runtime/test_deepseek_v41_config.py` modified +3/-2 (5 lines); hunks: -213,6 +213,7 @@ def test_registry_and_wrapper_roundtrip(config_dir, tmp_path):; -343,7 +344,7 @@ def test_config_selects_flash_recipe_and_checks_geometry(run...; symbols: test_registry_and_wrapper_roundtrip, test_config_selects_flash_recipe_and_checks_geometry, test_real_server_args_prepare_cache_pool_and_backend
  - `test/runtime/test_deepseek_v41_cache.py` modified +3/-1 (4 lines); hunks: -892,6 +892,7 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; -901,7 +902,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_recipe_exact_geometry_capacity_and_dispatch, test_owner_topology_and_reject_invalid_recipes
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +6/-1
  - tests: `test/runtime/run_deepseek_v41_eval.py` modified +8/-3; `test/runtime/test_deepseek_v41_eval.py` modified +8/-0; `test/runtime/test_deepseek_v41_config.py` modified +3/-2; `test/runtime/test_deepseek_v41_cache.py` modified +3/-1; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/runtime/run_deepseek_v41_eval.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1565 - feat: enable pcg for DeepSeek V4.1 Flash

- Link: https://github.com/lightseekorg/tokenspeed/pull/1565
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py` and 7 files; associated commits `fcbfd6467d89`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +328/-27, 531 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0 (12 lines); hunks: -68,6 +68,11; -707,13 +712,20 @@ def _kernel_attn_sink(self):; symbols: _kernel_attn_sink, forward, touching `_kernel_attn_sink, forward`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -149,8 +149,8 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__, touching `V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__`; `test/runtime/test_deepseek_v41_model.py` modified +119/-3 (122 lines); hunks: -774,8 +774,8 @@ def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):; -840,14 +840,130 @@ def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, t...; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager, touching `test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager`; `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15 (95 lines); hunks: -34,6 +34,7; -44,6 +45,9; symbols: _dspark_decode_position_plan, __init__, _bonus_tokens_from_output, capture_prefill_graph, touching `_dspark_decode_position_plan, __init__, _bonus_tokens_from_output`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0 (12 lines); hunks: -68,6 +68,11; -707,13 +712,20 @@ def _kernel_attn_sink(self):; symbols: _kernel_attn_sink, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -149,8 +149,8 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +119/-3 (122 lines); hunks: -774,8 +774,8 @@ def test_cuda_exact_fp8_linear_and_engram_method(monkeypatch):; -840,14 +840,130 @@ def test_cuda_40_layer_real_flatkv_and_moe(monkeypatch, t...; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_40_layer_real_flatkv_and_moe, _assert_prefill_graph_matches_eager
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15 (95 lines); hunks: -34,6 +34,7; -44,6 +45,9; symbols: _dspark_decode_position_plan, __init__, _bonus_tokens_from_output, capture_prefill_graph
  - `test/runtime/test_deepseek_v41_dspark.py` modified +68/-0 (68 lines); hunks: -260,6 +260,7 @@ def test_window_attention_matches_dense_reference():; -304,6 +305,7 @@ def test_draft_forward_graph_and_context_seeding(monkeypatch):; symbols: test_window_attention_matches_dense_reference, test_draft_forward_graph_and_context_seeding, forward, _assert_prefill_graph_matches_eager
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +2/-2; `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +80/-15
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +119/-3; `test/runtime/test_deepseek_v41_dspark.py` modified +68/-0; `test/runtime/test_deepseek_v41_cache.py` modified +1/-1; `test/runtime/test_deepseek_v41_config.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1567 - feat(dsv41): support vision inputs

- Link: https://github.com/lightseekorg/tokenspeed/pull/1567
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/cli/test_serve_smg_deepseek_v41.py` and 8 files; associated commits `cb05b7cf2574`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +811/-276, 1658 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0 (300 lines); hunks: -0,0 +1,300; symbols: get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed, __init__, touching `get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26 (198 lines); hunks: -18,7 +18,7; -64,6 +64,7; symbols: __init__, _select_experts, touching `__init__, _select_experts`; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14 (67 lines); hunks: -18,7 +18,7; -64,13 +64,55 @@ def ngram_context_len(self):; symbols: ngram_context_len, DeepseekV41VisionConfig, __init__, DeepseekV41Config, touching `ngram_context_len, DeepseekV41VisionConfig, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7 (23 lines); hunks: -278,8 +278,8 @@ def forward_backbone(; -289,20 +289,29 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, __init__, resolve_model, touching `forward_backbone, DeepseekV41ForCausalLMDSpark, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0 (300 lines); hunks: -0,0 +1,300; symbols: get_vision_cos_sin, apply_vision_rotary, DeepseekV41VisionPatchEmbed, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26 (198 lines); hunks: -18,7 +18,7; -64,6 +64,7; symbols: __init__, _select_experts
  - `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14 (67 lines); hunks: -18,7 +18,7; -64,13 +64,55 @@ def ngram_context_len(self):; symbols: ngram_context_len, DeepseekV41VisionConfig, __init__, DeepseekV41Config
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7 (23 lines); hunks: -278,8 +278,8 @@ def forward_backbone(; -289,20 +289,29 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, __init__, resolve_model
  - `test/cli/test_serve_smg_deepseek_v41.py` modified +88/-82 (170 lines); hunks: -77,8 +77,9 @@ def GetModelInfo(self, request, context):; -91,6 +92,7 @@ def GetLoads(self, request, context):; symbols: GetModelInfo, HealthCheck, GetLoads, Generate
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` added +300/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +172/-26; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +53/-14; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +16/-7
  - tests: `test/cli/test_serve_smg_deepseek_v41.py` modified +88/-82; `test/runtime/test_deepseek_v41_model.py` modified +112/-8; `test/runtime/test_deepseek_v41_config.py` modified +49/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +5/-2
- Risk and verification: The diff ships test coverage in `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1594 - feat(v41): SWA bounded replay and CED decoder narrowing

- Link: https://github.com/lightseekorg/tokenspeed/pull/1594
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` and 11 files; associated commits `4986d149784c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1508/-290, 3246 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57 (353 lines); hunks: -29,10 +29,17; -108,6 +115,52 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillSpan, V41RowPlan, V41DecoderView, touching `V41Metadata, V41PrefillSpan, V41RowPlan`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19 (144 lines); hunks: -37,9 +37,14; -51,6 +56,7; symbols: _kernel_attn_sink, forward, __init__, touching `_kernel_attn_sink, forward, __init__`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -22,8 +22,12; -168,6 +172,21 @@ def add(; symbols: add, touching `add`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -47,7 +47,10; -910,13 +913,17 @@ def init_forward_metadata(; symbols: init_forward_metadata, touching `init_forward_metadata`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57 (353 lines); hunks: -29,10 +29,17; -108,6 +115,52 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillSpan, V41RowPlan, V41DecoderView
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19 (144 lines); hunks: -37,9 +37,14; -51,6 +56,7; symbols: _kernel_attn_sink, forward, __init__
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -22,8 +22,12; -168,6 +172,21 @@ def add(; symbols: add
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1 (9 lines); hunks: -47,7 +47,10; -910,13 +913,17 @@ def init_forward_metadata(; symbols: init_forward_metadata
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -37,6 +37,9; -280,6 +283,7 @@ def forward_backbone(; symbols: forward_backbone
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +296/-57; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +125/-19; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +22/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v4.py` modified +8/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +213/-111; `test/runtime/test_deepseek_v41_cache.py` modified +306/-17; `test/runtime/test_deepseek_v41_inputs.py` modified +53/-23
- Risk and verification: The diff ships test coverage in `test/runtime/test_cache_group_router.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1595 - feat(dsv41): support basic prefill/decode disaggregation with DSpark for DeepSeek V4.1 Flash

- Link: https://github.com/lightseekorg/tokenspeed/pull/1595
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` and 13 files; associated commits `2dfc2c4dc468`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1318/-240, 2005 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27 (100 lines); hunks: -37,6 +37,8; -45,10 +47,12; symbols: DeepseekV41Recipe, layer_types, max_padding_fraction, dspark_stages, touching `DeepseekV41Recipe, layer_types, max_padding_fraction`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32 (87 lines); hunks: -67,19 +67,45 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; -103,19 +129,16 @@ def forward_v41(; symbols: _quantized_kv, _window_rows, _write_window_rows, _WindowAttention, touching `_quantized_kv, _window_rows, _write_window_rows`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4 (21 lines); hunks: -447,15 +447,28 @@ def _prepare_compressor(self, metadata: V41Metadata) -> None:; -1534,7 +1547,7 @@ def forward_v41(; symbols: _prepare_compressor, _decode_window, window_slots, forward_v41, touching `_prepare_compressor, _decode_window, window_slots`; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0 (18 lines); hunks: -59,6 +59,24; symbols: v41_dspark_field_name, v41_layer_mapping, touching `v41_dspark_field_name, v41_layer_mapping`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27 (100 lines); hunks: -37,6 +37,8; -45,10 +47,12; symbols: DeepseekV41Recipe, layer_types, max_padding_fraction, dspark_stages
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32 (87 lines); hunks: -67,19 +67,45 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; -103,19 +129,16 @@ def forward_v41(; symbols: _quantized_kv, _window_rows, _write_window_rows, _WindowAttention
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4 (21 lines); hunks: -447,15 +447,28 @@ def _prepare_compressor(self, metadata: V41Metadata) -> None:; -1534,7 +1547,7 @@ def forward_v41(; symbols: _prepare_compressor, _decode_window, window_slots, forward_v41
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0 (18 lines); hunks: -59,6 +59,24; symbols: v41_dspark_field_name, v41_layer_mapping
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -23,6 +23,9; -95,6 +98,18 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, zero_new_blocks, dspark_kv, get_key_buffer
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +73/-27; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +55/-32; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-4; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +18/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +15/-0; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +10/-0
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` added +242/-0
- Risk and verification: The diff ships test coverage in `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/runtime/distributed/test_deepseek_v41_pd_1p1d.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1603 - ci: cover DeepSeek V4.1 Flash PD on GB300

- Link: https://github.com/lightseekorg/tokenspeed/pull/1603
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`; associated commits `4438b65134fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +468/-19, 650 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0 (235 lines); hunks: -0,0 +1,235; symbols: launcher, start, calls, wait_for, touching `launcher, start, calls`; `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17 (146 lines); hunks: -1,7 +1,8; -24,6 +25,10 @@ MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}; symbols: main, touching `main`; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57.
- Code diff details:
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0 (235 lines); hunks: -0,0 +1,235; symbols: launcher, start, calls, wait_for
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17 (146 lines); hunks: -1,7 +1,8; -24,6 +25,10 @@ MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}; symbols: main
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0 (57 lines); hunks: -0,0 +1,57
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/ci_system/test_deepseek_v41_pd_launcher.py` added +235/-0; `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +129/-17; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` added +57/-0
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci_system/test_dispatch_workflows.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1611 - refactor(dsv41): retain exactly the attention window and the compressor pair

- Link: https://github.com/lightseekorg/tokenspeed/pull/1611
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `fff486b06521`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +26/-27, 93 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17 (32 lines); hunks: -193,28 +193,26 @@ def add(; symbols: add, touching `add`; `test/runtime/test_deepseek_v41_cache.py` modified +8/-8 (16 lines); hunks: -1041,10 +1041,10 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -1248,8 +1248,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups, touching `test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17 (32 lines); hunks: -193,28 +193,26 @@ def add(; symbols: add
  - `test/runtime/test_deepseek_v41_cache.py` modified +8/-8 (16 lines); hunks: -1041,10 +1041,10 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -1248,8 +1248,8 @@ def test_recipe_exact_geometry_capacity_and_dispatch():; symbols: test_packed_config_and_recipe_capacity, test_recipe_exact_geometry_capacity_and_dispatch, test_recipe_declares_replay_windows_for_the_private_groups
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-17
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +8/-8
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1612 - refactor(dsv4): retain the compressor state window the kernel reads

- Link: https://github.com/lightseekorg/tokenspeed/pull/1612
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `a98c3fc06ed1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +37/-60, 231 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +14/-27 (41 lines); hunks: -68,22 +68,6; -96,18 +80,22 @@ def v4_swa_kv_spec(hf_config) -> CacheGroupSpec:; symbols: v4_c4_state_window, v4_swa_kv_spec, v4_compressor_state_spec, touching `v4_c4_state_window, v4_swa_kv_spec, v4_compressor_state_spec`; `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py` modified +5/-3 (8 lines); hunks: -48,9 +48,11; `test/runtime/test_deepseek_v4_config.py` modified +5/-8 (13 lines); hunks: -96,7 +96,6; -253,17 +252,16 @@ def _extend_kwargs(; symbols: _extend_kwargs, _v4_spec_set, _v4_cache_group_spec, test_deepseek_v4_spec_geometry_is_prefix_granularity_free, touching `_extend_kwargs, _v4_spec_set, _v4_cache_group_spec`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +14/-27 (41 lines); hunks: -68,22 +68,6; -96,18 +80,22 @@ def v4_swa_kv_spec(hf_config) -> CacheGroupSpec:; symbols: v4_c4_state_window, v4_swa_kv_spec, v4_compressor_state_spec
  - `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py` modified +5/-3 (8 lines); hunks: -48,9 +48,11
  - `test/runtime/test_deepseek_v4_config.py` modified +5/-8 (13 lines); hunks: -96,7 +96,6; -253,17 +252,16 @@ def _extend_kwargs(; symbols: _extend_kwargs, _v4_spec_set, _v4_cache_group_spec, test_deepseek_v4_spec_geometry_is_prefix_granularity_free
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py
@@ -68,22 +68,6 @@
-def v4_c4_state_window(decode_input_tokens: int) -> int:
-    """Tokens the ratio-4 compressor state must retain.
-    c4 compression consumes the prior four-token state plus every token in the
-    target verify block. Preserve the historical eight-token window for verify
-    widths <= 4 and grow it for wider block-speculative decoders.
-    """
diff -- python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py
@@ -48,9 +48,11 @@
-# Per compression ratio: how long the compressor tail must be retained, and how
-# many rows of it share one cache block. Both the kernel cache layout and the
-# recipe's group specs read these, so the tables live here once.
+# Per compression ratio: how long the compressor tail must be retained -- the
+# positions the compress kernel reads when a group completes (two groups for
+# the overlapping ratio-4 compressor, one for ratio 128) -- and how many rows
diff -- test/runtime/test_deepseek_v4_config.py
@@ -96,7 +96,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v4.py` modified +14/-27; `python/tokenspeed/runtime/layers/attention/deepseek_v4_geometry.py` modified +5/-3
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +5/-8
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_v4_sliding_window_groups_smoke.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1632 - ci: keep non-DCP DeepSeek V4 Flash evaluations manual

- Link: https://github.com/lightseekorg/tokenspeed/pull/1632
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml`; associated commits `a12a4a4034a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +0/-2, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-deepseek-v4-flash-gsm8k; `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-deepseek-v4-flash-mtp-gsm8k.
- Code diff details:
  - `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-deepseek-v4-flash-gsm8k
  - `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -3,7 +3,6 @@ name: eval-deepseek-v4-flash-mtp-gsm8k
- Key code excerpts:

```diff
diff -- test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml
@@ -3,7 +3,6 @@ name: eval-deepseek-v4-flash-gsm8k
-  - per-commit
diff -- test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml
@@ -3,7 +3,6 @@ name: eval-deepseek-v4-flash-mtp-gsm8k
-  - per-commit
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml` modified +0/-1; `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml` modified +0/-1
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4-flash-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4-flash-mtp-evalscope-gsm8k.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1636 - perf(dsv41): Optimize DeepSeek V4.1-flash on H20

- Link: https://github.com/lightseekorg/tokenspeed/pull/1636
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` and 9 files; associated commits `7c70d5805e68`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1258/-220, 2297 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21 (118 lines); hunks: -18,14 +18,21; -37,9 +44,6; symbols: V41CacheFormat, v41_dspark_field_name, touching `V41CacheFormat, v41_dspark_field_name`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20 (46 lines); hunks: -18,7 +18,7; -37,20 +37,13; symbols: DeepseekV41Recipe, _row_layout, layer_types, add, touching `DeepseekV41Recipe, _row_layout, layer_types`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9 (43 lines); hunks: -231,6 +231,12 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -1034,8 +1040,12 @@ def write_global(; symbols: __init__, write_global, _selection_rows, forward_v41, touching `__init__, write_global, _selection_rows`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2 (43 lines); hunks: -23,6 +23,8; -68,6 +70,7; symbols: v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__, process_weights_after_loading, touching `v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21 (118 lines); hunks: -18,14 +18,21; -37,9 +44,6; symbols: V41CacheFormat, v41_dspark_field_name
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20 (46 lines); hunks: -18,7 +18,7; -37,20 +37,13; symbols: DeepseekV41Recipe, _row_layout, layer_types, add
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9 (43 lines); hunks: -231,6 +231,12 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -1034,8 +1040,12 @@ def write_global(; symbols: __init__, write_global, _selection_rows, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2 (43 lines); hunks: -23,6 +23,8; -68,6 +70,7; symbols: v41_mxfp8_config, _ReferenceFp8LinearMethod, __init__, process_weights_after_loading
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +22/-2 (24 lines); hunks: -21,14 +21,18; -50,6 +54,7 @@ class DeepseekV41Config(SoftmaxAttnConfig):; symbols: is_deepseek_v41_config, DeepseekV41Config, generate, row_layout
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +97/-21; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +26/-20; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +34/-9; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +41/-2; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +22/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +2/-2
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +75/-15; `test/runtime/test_deepseek_v41_model.py` modified +38/-16
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1635 - feat(kimi-k3): add NVFP4 MegaMoE and opt-in autotuning

- Link: https://github.com/lightseekorg/tokenspeed/pull/1635
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `b41ea7d762ac`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 47 files, +18232/-98, 18864 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +0/-1 (1 lines); hunks: -233,7 +233,6 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts, touching `test_router_to_mxfp4_experts`; `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12 (45 lines); hunks: -1426,6 +1426,7 @@ def __init__(; -1437,6 +1438,18 @@ def __init__(; symbols: __init__, touching `__init__`; `python/tokenspeed/runtime/layers/moe/latent.py` modified +13/-5 (18 lines); hunks: -230,6 +230,7 @@ class Kimi3MoEExecutionPlan:; -252,24 +253,31 @@ def build(; symbols: Kimi3MoEExecutionPlan, build, touching `Kimi3MoEExecutionPlan, build`; `python/tokenspeed/runtime/layers/moe/expert.py` modified +9/-7 (16 lines); hunks: -230,12 +230,15 @@ def __init__(; -247,10 +250,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +0/-1 (1 lines); hunks: -233,7 +233,6 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts
  - `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12 (45 lines); hunks: -1426,6 +1426,7 @@ def __init__(; -1437,6 +1438,18 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/layers/moe/latent.py` modified +13/-5 (18 lines); hunks: -230,6 +230,7 @@ class Kimi3MoEExecutionPlan:; -252,24 +253,31 @@ def build(; symbols: Kimi3MoEExecutionPlan, build
  - `python/tokenspeed/runtime/layers/moe/expert.py` modified +9/-7 (16 lines); hunks: -230,12 +230,15 @@ def __init__(; -247,10 +250,9 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/layers/moe/utils.py` modified +2/-2 (4 lines); hunks: -105,10 +105,10 @@ def is_deep_gemm(self):; symbols: is_deep_gemm, is_deep_gemm_mega_moe, is_mega_moe, DeepEPMode
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -233,7 +233,6 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:
-        deepep_group=None,
diff -- python/tokenspeed/runtime/models/kimi_k3.py
@@ -1426,6 +1426,7 @@ def __init__(
+        moe_backend = get_moe_backend()
@@ -1437,6 +1438,18 @@ def __init__(
+        self.execution_plan = Kimi3MoEExecutionPlan.build(
+            mapping,
+            moe_backend,
+            alt_stream,
diff -- python/tokenspeed/runtime/layers/moe/latent.py
@@ -230,6 +230,7 @@ class Kimi3MoEExecutionPlan:
+    use_mega_moe: bool
@@ -252,24 +253,31 @@ def build(
-        use_native = native_latent_moe_available()
+        use_mega_moe = moe_backend.value == "mega_moe"
+        use_native = not use_mega_moe and native_latent_moe_available()
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +0/-1
  - runtime: `python/tokenspeed/runtime/models/kimi_k3.py` modified +33/-12; `python/tokenspeed/runtime/layers/moe/latent.py` modified +13/-5; `python/tokenspeed/runtime/layers/moe/expert.py` modified +9/-7; `python/tokenspeed/runtime/layers/moe/utils.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/mega_moe/epilogue_refactor.py` added +3303/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/mega_moe/kernel_fc12.py` added +2375/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1623 - feat(amd): add gluon DSV4.1 CSA2 indexer

- Link: https://github.com/lightseekorg/tokenspeed/pull/1623
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`; associated commits `547b317ef089`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2001/-33, 2359 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0 (1 lines); hunks: -1247,6 +1247,7 @@ def select_global(; symbols: select_global, touching `select_global`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0 (1 lines); hunks: -1247,6 +1247,7 @@ def select_global(; symbols: select_global
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1247,6 +1247,7 @@ def select_global(
+                None,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml`, `tokenspeed-kernel/test/amd/ops/attention/test_gluon_dsv41_index_topk.py`, `tokenspeed-kernel/test/nvidia/ops/test_attention_dsv41_graph.py`, `tokenspeed-kernel/test/ops/test_attention_dsv41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1660 - perf(dsv41): run the DSpark draft window attention on selected_attention

- Link: https://github.com/lightseekorg/tokenspeed/pull/1660
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_config.py` and 7 files; associated commits `13657d1d6762`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1644/-138, 2410 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54 (356 lines); hunks: -47,6 +47,17; -58,8 +69,8; symbols: key, _row_plan, DeepseekV41Attention, __init__, touching `key, _row_plan, DeepseekV41Attention`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18 (109 lines); hunks: -23,22 +23,26; -68,14 +72,35 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; symbols: _quantized_kv, _window_rows, _WindowSelection, build, touching `_quantized_kv, _window_rows, _WindowSelection`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4 (9 lines); hunks: -202,10 +202,11 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__, touching `V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__`; `test/runtime/test_deepseek_v41_model.py` modified +417/-17 (434 lines); hunks: -32,6 +32,7; -57,7 +58,6; symbols: _config, query_metadata, decoder_view, rows, touching `_config, query_metadata, decoder_view`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54 (356 lines); hunks: -47,6 +47,17; -58,8 +69,8; symbols: key, _row_plan, DeepseekV41Attention, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18 (109 lines); hunks: -23,22 +23,26; -68,14 +72,35 @@ def _quantized_kv(x: torch.Tensor) -> torch.Tensor:; symbols: _quantized_kv, _window_rows, _WindowSelection, build
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4 (9 lines); hunks: -202,10 +202,11 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, DeepseekV41AttentionBackend, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +417/-17 (434 lines); hunks: -32,6 +32,7; -57,7 +58,6; symbols: _config, query_metadata, decoder_view, rows
  - `test/runtime/test_deepseek_v41_dspark.py` modified +121/-2 (123 lines); hunks: -58,6 +58,7; -66,6 +67,7; symbols: __init__, forward, test_window_attention_matches_dense_reference
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +302/-54; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +91/-18; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-4
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +417/-17; `test/runtime/test_deepseek_v41_dspark.py` modified +121/-2; `test/runtime/test_deepseek_v41_cache.py` modified +3/-2; `test/runtime/test_deepseek_v41_config.py` modified +3/-1
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4.1-flash-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`, `test/runtime/execution/test_kda_prefill_graph_cache.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1663 - perf(dsv41): share the native decode schedule across layers in a forward

- Link: https://github.com/lightseekorg/tokenspeed/pull/1663
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `3cfd377de881`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +69/-6, 141 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6 (29 lines); hunks: -249,6 +249,11 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -282,6 +287,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, validate_cache_pool, _publish_cache_pool, init_cuda_graph_state, touching `__init__, validate_cache_pool, _publish_cache_pool`; `test/runtime/test_deepseek_v41_cache.py` modified +46/-0 (46 lines); hunks: -208,6 +208,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -224,6 +225,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward, refresh, touching `test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6 (29 lines); hunks: -249,6 +249,11 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -282,6 +287,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, validate_cache_pool, _publish_cache_pool, init_cuda_graph_state
  - `test/runtime/test_deepseek_v41_cache.py` modified +46/-0 (46 lines); hunks: -208,6 +208,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -224,6 +225,7 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, selected, test_native_decode_schedule_shared_per_length_pair_within_a_forward, refresh
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-6
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +46/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1664 - perf(moe): FlashInfer CUTLASS MXFP4 experts on Hopper (W4A16 auto, W4A8 opt-in) + V4.1 log fixes

- Link: https://github.com/lightseekorg/tokenspeed/pull/1664
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py` and 8 files; associated commits `f93145609230`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +2411/-307, 4046 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80 (118 lines); hunks: -68,6 +68,7; -244,7 +245,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41CompressorPlan, __init__, _publish_cache_pool, init_cuda_graph_state, touching `V41CompressorPlan, __init__, _publish_cache_pool`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3 (46 lines); hunks: -66,13 +66,16; -721,12 +724,20 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward, _load_projection_scale, engram_reduce_lane_width, DeepseekV41Engram, touching `forward, _load_projection_scale, engram_reduce_lane_width`; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -1963,6 +1963,11 @@ def __init__(; symbols: __init__, touching `__init__`; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0 (4 lines); hunks: -98,6 +98,10 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, get_kv_size_bytes, zero_new_blocks, touching `compressor_tail, get_kv_size_bytes, zero_new_blocks`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80 (118 lines); hunks: -68,6 +68,7; -244,7 +245,6 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41CompressorPlan, __init__, _publish_cache_pool, init_cuda_graph_state
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3 (46 lines); hunks: -66,13 +66,16; -721,12 +724,20 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward, _load_projection_scale, engram_reduce_lane_width, DeepseekV41Engram
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0 (5 lines); hunks: -1963,6 +1963,11 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0 (4 lines); hunks: -98,6 +98,10 @@ def compressor_tail(self, owner: int) -> torch.Tensor:; symbols: compressor_tail, get_kv_size_bytes, zero_new_blocks
  - `test/runtime/test_deepseek_v41_cache.py` modified +9/-104 (113 lines); hunks: -220,7 +220,6 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -290,29 +289,6 @@ def _final(lengths, prefixes):; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _final, test_refresh_rejects_missing_history_before_execution, test_packed_refresh_positions_padding_and_token_count
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-80; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +43/-3; `python/tokenspeed/runtime/models/deepseek_v4.py` modified +5/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +4/-0; `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +9/-104; `test/runtime/test_deepseek_v41_inputs.py` modified +58/-0; `test/runtime/test_deepseek_v41_engram.py` modified +14/-0
- Risk and verification: The diff ships test coverage in `test/runtime/layers/test_moe_layer_activation_flag.py`, `test/runtime/layers/test_moe_layer_plan_traits.py`, `test/runtime/test_batch_log.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1686 - perf(dsv41): fuse the DSpark decode prologue, draft tail and sampler sync into a handful of launches

- Link: https://github.com/lightseekorg/tokenspeed/pull/1686
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` and 11 files; associated commits `e87f7267c0b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +3759/-607, 5117 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115 (235 lines); hunks: -2,122 +2,45; -144,27 +67,109 @@ def forward(; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias, touching `_local_vocab_argmax, DSparkVanillaMarkov, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62 (158 lines); hunks: -54,6 +54,7; -81,27 +82,14 @@ class _WindowSelection:; symbols: _WindowSelection, build, _write_window_rows, _WindowAttention, touching `_WindowSelection, build, _write_window_rows`; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64 (81 lines); hunks: -336,17 +336,18 @@ def __init__(; -364,9 +365,6 @@ def __init__(; symbols: __init__, forward_backbone, local_base_logits, refresh_local_base_logits_head, touching `__init__, forward_backbone, local_base_logits`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10 (30 lines); hunks: -468,17 +468,27 @@ def window_slots(; symbols: window_slots, _refresh_decode_window, touching `window_slots, _refresh_decode_window`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115 (235 lines); hunks: -2,122 +2,45; -144,27 +67,109 @@ def forward(; symbols: _local_vocab_argmax, DSparkVanillaMarkov, __init__, local_bias
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62 (158 lines); hunks: -54,6 +54,7; -81,27 +82,14 @@ class _WindowSelection:; symbols: _WindowSelection, build, _write_window_rows, _WindowAttention
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64 (81 lines); hunks: -336,17 +336,18 @@ def __init__(; -364,9 +365,6 @@ def __init__(; symbols: __init__, forward_backbone, local_base_logits, refresh_local_base_logits_head
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10 (30 lines); hunks: -468,17 +468,27 @@ def window_slots(; symbols: window_slots, _refresh_decode_window
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +15/-0 (15 lines); hunks: -290,6 +290,21 @@ def forward(; symbols: forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4_dspark_ops/heads.py` modified +120/-115; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +96/-62; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +17/-64; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +20/-10; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +15/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +95/-142; `test/runtime/test_deepseek_v41_dspark.py` modified +57/-10
- Risk and verification: The diff ships test coverage in `test/runtime/execution/test_draft_target_wiring.py`, `test/runtime/layers/test_vocab_parallel_embedding.py`, `test/runtime/sampling/test_verify_output_pack.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1701 - refactor(kernel): clean up dsv4 mega moe apis

- Link: https://github.com/lightseekorg/tokenspeed/pull/1701
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v4_next.py`, `test/runtime/test_deepseek_v41_model.py` and 7 files; associated commits `828b34272a20`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +952/-991, 3603 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +175/-357 (532 lines); hunks: -35,23 +35,16; -133,8 +126,11; symbols: hc_head, pack_topk_as_router_logits, _DeepseekV4IndexerPrefillChunk, forward, touching `hc_head, pack_topk_as_router_logits, _DeepseekV4IndexerPrefillChunk`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16 (28 lines); hunks: -30,8 +30,8; -112,6 +112,7; symbols: __init__, _select_experts, _renormalize_routing_weights, _routing_inputs, touching `__init__, _select_experts, _renormalize_routing_weights`; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +0/-3 (3 lines); hunks: -37,7 +37,6; -867,8 +866,6 @@ def post_load_weights(self) -> None:; symbols: post_load_weights, touching `post_load_weights`; `python/tokenspeed/runtime/models/deepseek_v4_next.py` modified +0/-3 (3 lines); hunks: -50,7 +50,6; -582,8 +581,6 @@ def post_load_weights(self):; symbols: post_load_weights, touching `post_load_weights`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +175/-357 (532 lines); hunks: -35,23 +35,16; -133,8 +126,11; symbols: hc_head, pack_topk_as_router_logits, _DeepseekV4IndexerPrefillChunk, forward
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16 (28 lines); hunks: -30,8 +30,8; -112,6 +112,7; symbols: __init__, _select_experts, _renormalize_routing_weights, _routing_inputs
  - `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +0/-3 (3 lines); hunks: -37,7 +37,6; -867,8 +866,6 @@ def post_load_weights(self) -> None:; symbols: post_load_weights
  - `python/tokenspeed/runtime/models/deepseek_v4_next.py` modified +0/-3 (3 lines); hunks: -50,7 +50,6; -582,8 +581,6 @@ def post_load_weights(self):; symbols: post_load_weights
  - `test/runtime/test_deepseek_v4_config.py` modified +126/-73 (199 lines); hunks: -29,6 +29,7; -112,6 +113,7; symbols: advance_draft_forward_metadata, _bind_deepseek_v4_moe_methods, _make_fake_deepseek_v4_moe, select_experts
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -35,23 +35,16 @@
-    NoKernelFoundError,
+    dsv4_linear_fp32,
-from tokenspeed_kernel import dsv4_linear_fp32 as _kernel_dsv4_linear_fp32
-from tokenspeed_kernel import (
-    dsv4_mega_moe_apply,
-    dsv4_mega_moe_plan,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -30,8 +30,8 @@
-The generic model loader still owns
-dense/MoELayer postprocessing, while post_load_weights finalizes MegaMoE.
+The generic model loader owns dense and MoELayer postprocessing, including
+MegaMoE weight preparation.
@@ -112,6 +112,7 @@
+from tokenspeed.runtime.layers.moe.expert import MoELayer
diff -- python/tokenspeed/runtime/models/deepseek_v4_dspark.py
@@ -37,7 +37,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +175/-357; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-16; `python/tokenspeed/runtime/models/deepseek_v4_dspark.py` modified +0/-3; `python/tokenspeed/runtime/models/deepseek_v4_next.py` modified +0/-3
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +126/-73; `test/runtime/test_deepseek_v4_mega_moe.py` modified +34/-39; `test/runtime/test_deepseek_v41_model.py` modified +38/-10
- Risk and verification: The diff ships test coverage in `test/ci/ut/ut-tokenspeed-kernel-mi450-sim.yaml`, `test/runtime/layers/test_moe_expert.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1709 - refactor(kernel): remove dsv4 pack topk router

- Link: https://github.com/lightseekorg/tokenspeed/pull/1709
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `4c9e8bcf6134`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +8/-342, 483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2/-36 (38 lines); hunks: -45,7 +45,6; -124,14 +123,7; symbols: __init__, forward, touching `__init__, forward`; `test/runtime/test_deepseek_v4_config.py` modified +6/-24 (30 lines); hunks: -113,7 +113,6; -778,7 +777,7 @@ def shared_experts(states):; symbols: shared_experts, test_deepseek_v4_topk_builds_standard_and_bypassed_outputs, test_deepseek_v4_topk_builds_precomputed_output, fake_moe_topk, touching `shared_experts, test_deepseek_v4_topk_builds_standard_and_bypassed_outputs, test_deepseek_v4_topk_builds_precomputed_output`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2/-36 (38 lines); hunks: -45,7 +45,6; -124,14 +123,7; symbols: __init__, forward
  - `test/runtime/test_deepseek_v4_config.py` modified +6/-24 (30 lines); hunks: -113,7 +113,6; -778,7 +777,7 @@ def shared_experts(states):; symbols: shared_experts, test_deepseek_v4_topk_builds_standard_and_bypassed_outputs, test_deepseek_v4_topk_builds_precomputed_output, fake_moe_topk
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -45,7 +45,6 @@
-    pack_topk_router_logits,
@@ -124,14 +123,7 @@
-from tokenspeed.runtime.layers.moe.topk import (
-    BypassedTopKOutput,
-    ExpertLocationDispatchInfo,
-    StandardTopKOutput,
diff -- test/runtime/test_deepseek_v4_config.py
@@ -113,7 +113,6 @@
-from tokenspeed.runtime.layers.moe.topk import TopKOutputFormat
@@ -778,7 +777,7 @@ def shared_experts(states):
-    def test_deepseek_v4_topk_builds_standard_and_bypassed_outputs(self):
+    def test_deepseek_v4_topk_builds_precomputed_output(self):
@@ -791,36 +790,18 @@ def fake_moe_topk(*args, **kwargs):
-            standard = DeepseekV4TopK(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +2/-36
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +6/-24
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/ops/test_pack_topk_router_logits.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1706 - refactor(kernel): move top-k related kernel after moe_topk api

- Link: https://github.com/lightseekorg/tokenspeed/pull/1706
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py`; associated commits `b62ead61c606`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 17 files, +313/-90, 890 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` modified +92/-0 (92 lines); hunks: -76,3 +76,95 @@ def test_hash_router_rejects_correction_bias() -> None:; symbols: test_hash_router_rejects_correction_bias, test_sqrt_softplus_router_preserves_output_dtypes, test_unified_router_preserves_override_and_output_dtypes, touching `test_hash_router_rejects_correction_bias, test_sqrt_softplus_router_preserves_output_dtypes, test_unified_router_preserves_override_and_output_dtypes`; `python/tokenspeed/runtime/layers/moe/topk.py` modified +11/-8 (19 lines); hunks: -25,7 +25,7; -532,14 +532,16 @@ def select_experts(; symbols: select_experts, touching `select_experts`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +45/-26 (71 lines); hunks: -36,7 +36,6; -44,8 +43,7; symbols: _assert_indices_in_range, moe_topk, touching `_assert_indices_in_range, moe_topk`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/sigmoid_topk.py` modified +15/-7 (22 lines); hunks: -1,6 +1,6; -42,7 +42,7 @@ def _gluon_eligible(; symbols: _gluon_eligible, moe_sigmoid_bias_topk, _moe_sigmoid_bias_topk, touching `_gluon_eligible, moe_sigmoid_bias_topk, _moe_sigmoid_bias_topk`.
- Code diff details:
  - `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` modified +92/-0 (92 lines); hunks: -76,3 +76,95 @@ def test_hash_router_rejects_correction_bias() -> None:; symbols: test_hash_router_rejects_correction_bias, test_sqrt_softplus_router_preserves_output_dtypes, test_unified_router_preserves_override_and_output_dtypes
  - `python/tokenspeed/runtime/layers/moe/topk.py` modified +11/-8 (19 lines); hunks: -25,7 +25,7; -532,14 +532,16 @@ def select_experts(; symbols: select_experts
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +45/-26 (71 lines); hunks: -36,7 +36,6; -44,8 +43,7; symbols: _assert_indices_in_range, moe_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/sigmoid_topk.py` modified +15/-7 (22 lines); hunks: -1,6 +1,6; -42,7 +42,7 @@ def _gluon_eligible(; symbols: _gluon_eligible, moe_sigmoid_bias_topk, _moe_sigmoid_bias_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/softmax_topk.py` modified +13/-6 (19 lines); hunks: -18,7 +18,7; -48,13 +48,14 @@ def _triton_eligible(router_logits: torch.Tensor, topk: int)...; symbols: _triton_eligible, moe_softmax_topk, _moe_softmax_topk
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/ops/test_dsv4_router_validation.py
@@ -76,3 +76,95 @@ def test_hash_router_rejects_correction_bias() -> None:
+@pytest.mark.parametrize("tokens", [0, 2])
+@pytest.mark.parametrize("renormalize", [False, True])
+@pytest.mark.parametrize("routing", ["plain", "bias", "per_token_bias", "hash"])
+@pytest.mark.parametrize("override", [None, "torch_sqrt_softplus_topk"])
+def test_sqrt_softplus_router_preserves_output_dtypes(
+    tokens: int, renormalize: bool, routing: str, override: str | None
diff -- python/tokenspeed/runtime/layers/moe/topk.py
@@ -25,7 +25,7 @@
-from tokenspeed_kernel.ops.moe import moe_sigmoid_bias_topk, moe_softmax_topk
+from tokenspeed_kernel.ops.moe import moe_topk
@@ -532,14 +532,16 @@ def select_experts(
-                topk_weights, topk_ids = moe_sigmoid_bias_topk(
+                topk_weights, topk_ids = moe_topk(
-                    correction_bias,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py
@@ -36,7 +36,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` modified +92/-0
  - runtime: `python/tokenspeed/runtime/layers/moe/topk.py` modified +11/-8; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +45/-26; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/sigmoid_topk.py` modified +15/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/softmax_topk.py` modified +13/-6; `tokenspeed-kernel/python/tokenspeed_kernel/__init__.py` modified +0/-4; `tokenspeed-kernel/README.md` modified +1/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1748 - ci: turn on dspark for dsv4.1 ci

- Link: https://github.com/lightseekorg/tokenspeed/pull/1748
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`; associated commits `162de66c7166`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +15/-8, 76 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:.
- Code diff details:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1 (3 lines); hunks: -1,5 +1,5; -16,6 +16,7 @@ server:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` renamed +2/-1; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` renamed +2/-1
- Risk and verification: The diff ships test coverage in `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci_system/test_eval_configs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1844 - feat(dsv41): support vit batching

- Link: https://github.com/lightseekorg/tokenspeed/pull/1844
- Status/date: merged / 2026-09-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py`; associated commits `b9544177b196`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +557/-62, 728 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19 (127 lines); hunks: -23,6 +23,7; -34,7 +35,9; symbols: __init__, forward, touching `__init__, forward`; `test/runtime/test_deepseek_v41_vision.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: _model, _item, test_batch_limits_and_order, encode, touching `_model, _item, test_batch_limits_and_order`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19 (127 lines); hunks: -23,6 +23,7; -34,7 +35,9; symbols: __init__, forward
  - `test/runtime/test_deepseek_v41_vision.py` added +224/-0 (224 lines); hunks: -0,0 +1,224; symbols: _model, _item, test_batch_limits_and_order, encode
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +108/-19
  - tests: `test/runtime/test_deepseek_v41_vision.py` added +224/-0
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_encoder_batching.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1841 - fix(dcp): support FP8 query gathers and DeepGEMM V4 indexing

- Link: https://github.com/lightseekorg/tokenspeed/pull/1841
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v4.py`; associated commits `e0c2f513744d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +383/-77, 595 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v4.py` modified +14/-30 (44 lines); hunks: -47,9 +47,9; -59,7 +59,6; symbols: _forward_sharded_indexer, touching `_forward_sharded_indexer`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v4.py` modified +14/-30 (44 lines); hunks: -47,9 +47,9; -59,7 +59,6; symbols: _forward_sharded_indexer
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v4.py
@@ -47,9 +47,9 @@
-from tokenspeed_kernel.ops.attention.dsa.triton import triton_dsa_index_candidates
+    dsv4_index_candidates,
@@ -59,7 +59,6 @@
-    triton_dsv4_index_candidates,
@@ -2412,34 +2411,19 @@ def _forward_sharded_indexer(
-            if self.use_fp4_cache:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v4.py` modified +14/-30
- Risk and verification: The diff ships test coverage in `test/runtime/test_flashmla_dcp.py`, `tokenspeed-kernel/test/ops/test_attention_dsv4_dcp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1863 - perf(dsv41): skip decoder work for incomplete prefill chunks

- Link: https://github.com/lightseekorg/tokenspeed/pull/1863
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` and 8 files; associated commits `cb127fde197a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 39 files, +1842/-173, 3184 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21 (65 lines); hunks: -809,6 +809,18 @@ def _kernel_attn_sink(self):; -834,6 +846,9 @@ def forward(; symbols: _kernel_attn_sink, _write_global_kv, forward, touching `_kernel_attn_sink, _write_global_kv, forward`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9 (28 lines); hunks: -210,6 +210,8 @@ class DeepseekV41AttentionBackend(AttentionBackend):; -671,20 +673,27 @@ def _build_decoder_view(; symbols: DeepseekV41AttentionBackend, __init__, _build_decoder_view, touching `DeepseekV41AttentionBackend, __init__, _build_decoder_view`; `test/runtime/test_deepseek_v41_model.py` modified +54/-15 (69 lines); hunks: -57,6 +57,7; -189,6 +190,12 @@ def _ctx(backend, tokens, mode):; symbols: _ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes, observe_qkv, touching `_ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes`; `test/runtime/test_deepseek_v41_cache.py` modified +50/-15 (65 lines); hunks: -570,14 +570,20 @@ def test_write_global_masks_rows_below_the_replay_floor(mo...; -608,10 +614,29 @@ def test_decoder_view_is_the_identity_for_decode_and_compl...; symbols: test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window, test_decoder_view_preserves_compute_rows_without_open_chunk_logits, touching `test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21 (65 lines); hunks: -809,6 +809,18 @@ def _kernel_attn_sink(self):; -834,6 +846,9 @@ def forward(; symbols: _kernel_attn_sink, _write_global_kv, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9 (28 lines); hunks: -210,6 +210,8 @@ class DeepseekV41AttentionBackend(AttentionBackend):; -671,20 +673,27 @@ def _build_decoder_view(; symbols: DeepseekV41AttentionBackend, __init__, _build_decoder_view
  - `test/runtime/test_deepseek_v41_model.py` modified +54/-15 (69 lines); hunks: -57,6 +57,7; -189,6 +190,12 @@ def _ctx(backend, tokens, mode):; symbols: _ctx, test_decoder_narrowing_projects_global_from_all_rows_then_runs_the_tail, observe_mixes, observe_qkv
  - `test/runtime/test_deepseek_v41_cache.py` modified +50/-15 (65 lines); hunks: -570,14 +570,20 @@ def test_write_global_masks_rows_below_the_replay_floor(mo...; -608,10 +614,29 @@ def test_decoder_view_is_the_identity_for_decode_and_compl...; symbols: test_write_global_masks_rows_below_the_replay_floor, test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks, test_decoder_view_keeps_one_row_per_open_chunk_and_the_final_window, test_decoder_view_preserves_compute_rows_without_open_chunk_logits
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +14/-4 (18 lines); hunks: -46,6 +46,7; -164,6 +165,7 @@ def _draft_decode_rows(; symbols: _draft_decode_rows, run, draft
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +44/-21; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +19/-9; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +14/-4; `python/tokenspeed/runtime/execution/drafter/deepseek_v4_dspark.py` modified +2/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +54/-15; `test/runtime/test_deepseek_v41_cache.py` modified +50/-15; `test/runtime/test_deepseek_v41_inputs.py` modified +5/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +4/-0
- Risk and verification: The diff ships test coverage in `test/runtime/distributed/test_draft_moe_capture_global_bs.py`, `test/runtime/execution/test_draft_target_wiring.py`, `test/runtime/models/test_qwen3_moe_models.py`, `test/runtime/sampling/test_mixed_batch_sampling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1971 - refactor(linear): select V4.1 FP8 methods during construction

- Link: https://github.com/lightseekorg/tokenspeed/pull/1971
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `408f926466b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +445/-119, 812 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60 (128 lines); hunks: -193,7 +193,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; -205,7 +205,7 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None...; symbols: v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config, touching `v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30 (42 lines); hunks: -38,9 +38,9; -67,9 +67,10; symbols: forward, _load_projection_scale, engram_reduce_lane_width, __init__, touching `forward, _load_projection_scale, engram_reduce_lane_width`; `test/runtime/test_deepseek_v41_model.py` modified +106/-17 (123 lines); hunks: -77,7 +77,6; -432,23 +431,31 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference, touching `test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference`; `test/runtime/test_deepseek_v41_engram.py` modified +13/-4 (17 lines); hunks: -46,7 +46,9; -340,7 +342,7 @@ def _model(device, quant_config):; symbols: _model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata, touching `_model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60 (128 lines); hunks: -193,7 +193,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; -205,7 +205,7 @@ def v41_mxfp8_config(quant_config: QuantizationConfig | None...; symbols: v41_quantize_fp8, v41_mxfp8_config, _V41Fp8Config
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30 (42 lines); hunks: -38,9 +38,9; -67,9 +67,10; symbols: forward, _load_projection_scale, engram_reduce_lane_width, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +106/-17 (123 lines); hunks: -77,7 +77,6; -432,23 +431,31 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding, test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference
  - `test/runtime/test_deepseek_v41_engram.py` modified +13/-4 (17 lines); hunks: -46,7 +46,9; -340,7 +342,7 @@ def _model(device, quant_config):; symbols: _model, test_gate_matches_reference_and_mask_is_identity, test_quantized_projection_loader_aliases_and_real_table_metadata
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +68/-60; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +12/-30
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +106/-17; `test/runtime/test_deepseek_v41_engram.py` modified +13/-4
- Risk and verification: The diff ships test coverage in `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_linear_method_construction.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1978 - feat(numerics): rl-bitwise reproduces the trainer's operation order; in-switch all-reduce

- Link: https://github.com/lightseekorg/tokenspeed/pull/1978
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_config.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `00b613a3bcd3`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 111 files, +6162/-485, 9279 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -1706,7 +1706,7 @@ def test_deepseek_v4_model_config_uses_mla_runtime_metadat...; -1746,7 +1746,7 @@ def test_deepseek_v4_nextn_architecture_uses_v4_runtime_me...; symbols: test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata, touching `test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata`; `test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines); hunks: -360,7 +360,7 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scal...; symbols: test_model_config_uses_nested_mla_dims_without_yarn_scale, touching `test_model_config_uses_nested_mla_dims_without_yarn_scale`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -235,6 +235,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts, touching `test_router_to_mxfp4_experts`; `python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20 (108 lines); hunks: -36,6 +36,7; -292,6 +293,42 @@ def torch_native_fused_topk(; symbols: TopKOutputFormat, torch_native_fused_topk, torch_router_topk, grouped_topk_gpu, touching `TopKOutputFormat, torch_native_fused_topk, torch_router_topk`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +2/-2 (4 lines); hunks: -1706,7 +1706,7 @@ def test_deepseek_v4_model_config_uses_mla_runtime_metadat...; -1746,7 +1746,7 @@ def test_deepseek_v4_nextn_architecture_uses_v4_runtime_me...; symbols: test_deepseek_v4_model_config_uses_mla_runtime_metadata, test_deepseek_v4_nextn_architecture_uses_v4_runtime_metadata
  - `test/runtime/test_deepseek_v41_config.py` modified +1/-1 (2 lines); hunks: -360,7 +360,7 @@ def test_model_config_uses_nested_mla_dims_without_yarn_scal...; symbols: test_model_config_uses_nested_mla_dims_without_yarn_scale
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -235,6 +235,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts
  - `python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20 (108 lines); hunks: -36,6 +36,7; -292,6 +293,42 @@ def torch_native_fused_topk(; symbols: TopKOutputFormat, torch_native_fused_topk, torch_router_topk, grouped_topk_gpu
  - `python/tokenspeed/runtime/configs/numerics.py` modified +85/-5 (90 lines); hunks: -34,13 +34,70; -48,6 +105,7 @@ def require_verified_numerics(; symbols: require_verified_numerics
- Key code excerpts:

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
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -235,6 +235,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:
+        combine_order="rank",
diff -- python/tokenspeed/runtime/layers/moe/topk.py
@@ -36,6 +36,7 @@
+from tokenspeed.runtime.utils.env import global_server_args_dict
@@ -292,6 +293,42 @@ def torch_native_fused_topk(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +2/-2; `test/runtime/test_deepseek_v41_config.py` modified +1/-1; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/moe/topk.py` modified +88/-20; `python/tokenspeed/runtime/configs/numerics.py` modified +85/-5; `python/tokenspeed/runtime/models/longcat_flash.py` modified +61/-17; `python/tokenspeed/runtime/layers/rotary_embedding.py` modified +57/-4; `python/tokenspeed/runtime/layers/logits_processor.py` modified +44/-8
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_config.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #1972 - fix(test): restore loading dtype on failure and update V4.1 runtime tests

- Link: https://github.com/lightseekorg/tokenspeed/pull/1972
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `0cd4363c3a73`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +42/-24, 189 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_model.py` modified +31/-19 (50 lines); hunks: -1344,7 +1344,13 @@ def run(request, tables, start, count, replay, prompt_len):; -1368,7 +1374,8 @@ def run(request, tables, start, count, replay, prompt_len):; symbols: run, land, context, touching `run, land, context`; `test/runtime/test_deepseek_v41_dspark.py` modified +6/-2 (8 lines); hunks: -384,7 +384,9 @@ def test_window_attention_kernel_matches_reference():; -833,7 +835,9 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention, touching `test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention`; `python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3 (8 lines); hunks: -36,11 +36,13; symbols: set_default_torch_dtype, get_model_architecture, touching `set_default_torch_dtype, get_model_architecture`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_model.py` modified +31/-19 (50 lines); hunks: -1344,7 +1344,13 @@ def run(request, tables, start, count, replay, prompt_len):; -1368,7 +1374,8 @@ def run(request, tables, start, count, replay, prompt_len):; symbols: run, land, context
  - `test/runtime/test_deepseek_v41_dspark.py` modified +6/-2 (8 lines); hunks: -384,7 +384,9 @@ def test_window_attention_kernel_matches_reference():; -833,7 +835,9 @@ def test_checkpoint_model_config_and_no_draft_paged_attention(; symbols: test_window_attention_kernel_matches_reference, test_checkpoint_model_config_and_no_draft_paged_attention
  - `python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3 (8 lines); hunks: -36,11 +36,13; symbols: set_default_torch_dtype, get_model_architecture
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +31/-19; `test/runtime/test_deepseek_v41_dspark.py` modified +6/-2
  - runtime: `python/tokenspeed/runtime/model_loader/utils.py` modified +5/-3
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2030 - feat(amd): support DeepSeek V4.1 Flash with Gluon Petit

- Link: https://github.com/lightseekorg/tokenspeed/pull/2030
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `31021d0f2937`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +166/-35, 384 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20 (75 lines); hunks: -1104,13 +1104,20 @@ def __init__(; -1165,23 +1172,28 @@ def forward(self, hidden_states, pre_mix, positions, ima...; symbols: __init__, forward, _forward_ffn, _ced_decoder_start, touching `__init__, forward, _forward_ffn`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20 (75 lines); hunks: -1104,13 +1104,20 @@ def __init__(; -1165,23 +1172,28 @@ def forward(self, hidden_states, pre_mix, positions, ima...; symbols: __init__, forward, _forward_ffn, _ced_decoder_start
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +55/-20
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2004 - refactor(kernel): remove top-level operator exports

- Link: https://github.com/lightseekorg/tokenspeed/pull/2004
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `dacad6bac383`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 87 files, +568/-629, 4070 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -561,7 +561,7 @@ def v41_hc_post(; symbols: v41_hc_post, touching `v41_hc_post`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-6 (7 lines); hunks: -26,12 +26,7; `test/runtime/test_deepseek_v41_model.py` modified +2/-3 (5 lines); hunks: -40,7 +40,6; -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):; symbols: _mock_loader_hardware, touching `_mock_loader_hardware`; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -917,7 +917,7 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: fake_apply, touching `fake_apply`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -561,7 +561,7 @@ def v41_hc_post(; symbols: v41_hc_post
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-6 (7 lines); hunks: -26,12 +26,7
  - `test/runtime/test_deepseek_v41_model.py` modified +2/-3 (5 lines); hunks: -40,7 +40,6; -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):; symbols: _mock_loader_hardware
  - `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1 (2 lines); hunks: -917,7 +917,7 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: fake_apply
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -561,7 +561,7 @@ def v41_hc_post(
-    from tokenspeed_kernel import mhc_post
+    from tokenspeed_kernel.ops.residual import mhc_post
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -26,12 +26,7 @@
-from tokenspeed_kernel import (
-    moe_apply,
-    moe_plan,
-    moe_process_weights,
-    moe_topk,
-)
diff -- test/runtime/test_deepseek_v41_model.py
@@ -40,7 +40,6 @@
-import tokenspeed_kernel
@@ -1826,8 +1825,8 @@ def _mock_loader_hardware(monkeypatch, mapping):
-        tokenspeed_kernel,
-        "moe_plan",
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-6; `test/runtime/test_deepseek_v41_model.py` modified +2/-3; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_inputs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2196 - perf(amd): move DSv4.1 mHC and FP8 activation quantization to Gluon

- Link: https://github.com/lightseekorg/tokenspeed/pull/2196
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `ca490ce39e1d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +1460/-10, 1611 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7 (22 lines); hunks: -157,6 +157,14; -175,7 +183,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8, v41_hc_pre, v41_hc_post, touching `v41_quantize_fp8, v41_hc_pre, v41_hc_post`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7 (22 lines); hunks: -157,6 +157,14; -175,7 +183,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8, v41_hc_pre, v41_hc_post
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-7
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2310 - refactor: remove deepseek v4 attention state and dependent runtime paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/2310
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py` and 7 files; associated commits `0c1bc3ed350c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +792/-13604, 3779 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0 (538 lines); hunks: -0,0 +1,538; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward, touching `_deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2 (26 lines); hunks: -49,7 +49,6; -214,7 +213,30 @@ def _reference_forward(self, q, kv, attn_sink, softmax_scale):; symbols: _reference_forward, DeepseekV41DSparkModel, local_base_logits, __init__, touching `_reference_forward, DeepseekV41DSparkModel, local_base_logits`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7 (13 lines); hunks: -126,18 +126,15; -1738,8 +1735,10 @@ def set_dspark_layers_to_capture(self, layer_ids: list[in...; symbols: set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model, touching `set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model`; `test/runtime/test_deepseek_v4_config.py` modified +114/-4473 (4587 lines).
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0 (538 lines); hunks: -0,0 +1,538; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2 (26 lines); hunks: -49,7 +49,6; -214,7 +213,30 @@ def _reference_forward(self, q, kv, attn_sink, softmax_scale):; symbols: _reference_forward, DeepseekV41DSparkModel, local_base_logits, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7 (13 lines); hunks: -126,18 +126,15; -1738,8 +1735,10 @@ def set_dspark_layers_to_capture(self, layer_ids: list[in...; symbols: set_dspark_layers_to_capture, get_model_config_for_expert_location, resolve_model
  - `test/runtime/test_deepseek_v4_config.py` modified +114/-4473 (4587 lines)
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +0/-152 (152 lines); hunks: -15,10 +15,8; -27,156 +25,6; symbols: test_deepseek_v4_swa_slot_mapping_expands_mtp_decode_requests, test_deepseek_v4_swa_slot_mapping_prefers_draft_prefill_metadata, test_deepseek_v4_swa_slot_mapping_masks_invalid_and_overflow_slots, test_deepseek_v4_swa_slot_mapping_fails_closed_without_capacity
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` added +538/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +24/-2; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-7
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +114/-4473; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +0/-152; `test/runtime/test_deepseek_v41_dspark.py` modified +46/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2359 - chore(dsv41): drop explicit reasoning parser for dsv41

- Link: https://github.com/lightseekorg/tokenspeed/pull/2359
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`; associated commits `6ceff9174167`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +0/-8, 64 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2 (2 lines); hunks: -26,7 +26,6 @@ MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-131072}; -335,7 +334,6 @@ python3 -m smg launch \; `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2 (2 lines); hunks: -176,7 +176,6 @@ def test_two_node_roles_keep_engines_independent(launcher):; -201,7 +200,6 @@ def test_single_node_defaults_still_launch_both_roles(launch...; symbols: test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles, touching `test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles`; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -27,7 +27,6 @@ server:; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -28,7 +28,6 @@ server:.
- Code diff details:
  - `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2 (2 lines); hunks: -26,7 +26,6 @@ MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-131072}; -335,7 +334,6 @@ python3 -m smg launch \
  - `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2 (2 lines); hunks: -176,7 +176,6 @@ def test_two_node_roles_keep_engines_independent(launcher):; -201,7 +200,6 @@ def test_single_node_defaults_still_launch_both_roles(launch...; symbols: test_two_node_roles_keep_engines_independent, test_single_node_defaults_still_launch_both_roles
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -27,7 +27,6 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1 (1 lines); hunks: -28,7 +28,6 @@ server:
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-1 (1 lines); hunks: -26,7 +26,6 @@ env:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh` modified +0/-2; `test/ci_system/test_deepseek_v41_pd_launcher.py` modified +0/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +0/-1; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +0/-1
- Risk and verification: The selected diff files include tests in `test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh`, `test/ci_system/test_deepseek_v41_pd_launcher.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2352 - refactor: remove deepseek v4 runtime leftovers

- Link: https://github.com/lightseekorg/tokenspeed/pull/2352
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py` and 6 files; associated commits `933fc22650ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +159/-6418, 7215 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26 (27 lines); hunks: -2,7 +2,7; -42,31 +42,6 @@ def __init__(; symbols: __init__, DSparkConfidenceHead, forward, dspark_greedy_workspace, touching `__init__, DSparkConfidenceHead, forward`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -60,6 +59,7; `test/runtime/test_deepseek_v4_config.py` modified +6/-746 (752 lines); hunks: -43,11 +43,7; -56,38 +52,11; symbols: _v4_spec_set, _v4_recipe, _v4_layout, _fake_pool, touching `_v4_spec_set, _v4_recipe, _v4_layout`; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5 (16 lines); hunks: -39,9 +39,6; -50,7 +47,7; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens, touching `__init__, _validate_tp_only_mapping, idle_forward_global_num_tokens`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26 (27 lines); hunks: -2,7 +2,7; -42,31 +42,6 @@ def __init__(; symbols: __init__, DSparkConfidenceHead, forward, dspark_greedy_workspace
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1 (2 lines); hunks: -49,7 +49,6; -60,6 +59,7
  - `test/runtime/test_deepseek_v4_config.py` modified +6/-746 (752 lines); hunks: -43,11 +43,7; -56,38 +52,11; symbols: _v4_spec_set, _v4_recipe, _v4_layout, _fake_pool
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5 (16 lines); hunks: -39,9 +39,6; -50,7 +47,7; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +1/-4 (5 lines); hunks: -51,9 +51,6 @@ def test_draft_idle_global_num_tokens_match_multi_step_decode_...; -62,7 +59,7 @@ def test_block_drafters_idle_with_one_forward_of_the_targets_r...; symbols: test_draft_idle_global_num_tokens_match_multi_step_decode_shape, test_block_drafters_idle_with_one_forward_of_the_targets_rows
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` renamed +1/-26; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-1; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-5
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +6/-746; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +1/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2079 - perf(amd): speed up DeepSeek-V4.1-Flash on gfx1250

- Link: https://github.com/lightseekorg/tokenspeed/pull/2079
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `34ee21a4b231`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 36 files, +3295/-452, 4761 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10 (13 lines); hunks: -154,20 +154,13; -180,7 +173,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8, touching `v41_quantize_fp8`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10 (13 lines); hunks: -154,20 +154,13; -180,7 +173,7 @@ def v41_quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor,...; symbols: v41_quantize_fp8
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -154,20 +154,13 @@
-# Kernels implementing the reference 1x32 rounding below, bit for bit.
-_V41_FP8_QUANTIZER = (
-    "gluon_quantize_fp8_group32_ue8m0_gfx950"
-    if current_platform().is_cdna4
-    else "triton_quantize_fp8_group32_ue8m0"
-)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +3/-10
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2283 - perf(qsa): bound score work and add length-aware top-k

- Link: https://github.com/lightseekorg/tokenspeed/pull/2283
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; associated commits `eda73219084f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 25 files, +1656/-274, 2969 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +96/-32 (128 lines); hunks: -446,10 +446,10 @@ namespace {; -465,7 +465,7 @@ cudaError_t launch_persistent_cluster_topk(; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +21/-21 (42 lines); hunks: -643,7 +643,6 @@ struct TopKRegister : TopKRadixBase {; -659,7 +658,6 @@ struct TopKRegister : TopKRadixBase {; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +19/-1 (20 lines); hunks: -157,8 +157,25 @@ def persistent_topk(; -179,4 +196,5 @@ def persistent_topk(; symbols: persistent_topk, touching `persistent_topk`; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +2/-1 (3 lines); hunks: -52,7 +52,8 @@ void dsv4_persistent_topk(TensorView logits,.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +96/-32 (128 lines); hunks: -446,10 +446,10 @@ namespace {; -465,7 +465,7 @@ cudaError_t launch_persistent_cluster_topk(
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +21/-21 (42 lines); hunks: -643,7 +643,6 @@ struct TopKRegister : TopKRadixBase {; -659,7 +658,6 @@ struct TopKRegister : TopKRadixBase {
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +19/-1 (20 lines); hunks: -157,8 +157,25 @@ def persistent_topk(; -179,4 +196,5 @@ def persistent_topk(; symbols: persistent_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +2/-1 (3 lines); hunks: -52,7 +52,8 @@ void dsv4_persistent_topk(TensorView logits,
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu
@@ -446,10 +446,10 @@ namespace {
-    const vllm::persistent::PersistentTopKParams& params,
-    uint32_t num_rows, uint32_t cluster_size, cudaStream_t stream,
-    void (*kernel)(vllm::persistent::PersistentTopKParams),
-    bool allow_nonportable_cluster_size = false) {
+    const vllm::persistent::PersistentTopKParams& params, uint32_t num_rows,
+    uint32_t cluster_size, cudaStream_t stream,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh
@@ -643,7 +643,6 @@ struct TopKRegister : TopKRadixBase<12> {
-  template <bool kUsePDL>
@@ -659,7 +658,6 @@ struct TopKRegister : TopKRadixBase<12> {
-    PDLWaitPrimary<kUsePDL>();
@@ -743,7 +741,6 @@ struct TopKStreaming : TopKRegister<2> {
-  template <bool kUsePDL>
@@ -758,7 +755,6 @@ struct TopKStreaming : TopKRegister<2> {
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py
@@ -157,8 +157,25 @@ def persistent_topk(
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +96/-32; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +21/-21; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +19/-1; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +2/-1
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2466 - ci: switch DeepSeek V4.1 Flash to the 1017 checkpoint

- Link: https://github.com/lightseekorg/tokenspeed/pull/2466
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`; associated commits `91ece79afa0f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +15/-7, 99 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -39,7 +39,7 @@ eval:; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -40,7 +40,7 @@ eval:; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1 (3 lines); hunks: -12,6 +12,7 @@ slurm:; -42,7 +43,7 @@ eval:; `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0 (1 lines); hunks: -9,6 +9,7 @@ runner:.
- Code diff details:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -39,7 +39,7 @@ eval:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2 (4 lines); hunks: -15,7 +15,7 @@ install:; -40,7 +40,7 @@ eval:
  - `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1 (3 lines); hunks: -12,6 +12,7 @@ slurm:; -42,7 +43,7 @@ eval:
  - `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0 (1 lines); hunks: -9,6 +9,7 @@ runner:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +2/-2; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml` modified +2/-2; `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml` modified +2/-1; `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k.yaml`, `test/ci/eval/deepseek-v4.1-flash-pd-1p1d-dspark-evalscope-gsm8k-gb300-slurm.yaml`, `test/ci/ut/deepseek-v4.1-flash-pd-1p1d.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2292 - fix(fp8): restore cached MXFP8 scales for DSV41

- Link: https://github.com/lightseekorg/tokenspeed/pull/2292
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `366d2a009161`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +535/-9, 680 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1 (52 lines); hunks: -79,7 +79,12; -224,6 +229,9 @@ def get_quant_method(; symbols: get_quant_method, _ReferenceFp8LinearMethod, __init__, load_scale, touching `get_quant_method, _ReferenceFp8LinearMethod, __init__`; `test/runtime/test_deepseek_v41_model.py` modified +99/-2 (101 lines); hunks: -44,8 +44,9; -61,7 +62,7; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel, __init__, touching `test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1 (52 lines); hunks: -79,7 +79,12; -224,6 +229,9 @@ def get_quant_method(; symbols: get_quant_method, _ReferenceFp8LinearMethod, __init__, load_scale
  - `test/runtime/test_deepseek_v41_model.py` modified +99/-2 (101 lines); hunks: -44,8 +44,9; -61,7 +62,7; symbols: test_cuda_exact_fp8_linear_and_engram_method, test_cuda_fp8_weight_update_preserves_graph, TinyModel, __init__
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +99/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2439 - refactor(qsa): separate CUDA top-k and remove unused workspace

- Link: https://github.com/lightseekorg/tokenspeed/pull/2439
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; associated commits `ffc58d7b400b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 25 files, +640/-390, 1788 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +18/-38 (56 lines); hunks: -443,8 +443,6 @@ void dsv4_indexer_topk_prefill(TensorView logits, TensorView...; -557,18 +555,13 @@ void launch_noncluster_persistent_topk(; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +3/-8 (11 lines); hunks: -46,14 +46,9 @@ void dsv4_gather_paged_indexer_mxfp4_cache(TensorView kv_cache,; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +0/-5 (5 lines); hunks: -154,7 +154,6 @@ def persistent_topk(; -167,7 +166,6 @@ def persistent_topk(; symbols: persistent_topk, touching `persistent_topk`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +18/-38 (56 lines); hunks: -443,8 +443,6 @@ void dsv4_indexer_topk_prefill(TensorView logits, TensorView...; -557,18 +555,13 @@ void launch_noncluster_persistent_topk(
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +3/-8 (11 lines); hunks: -46,14 +46,9 @@ void dsv4_gather_paged_indexer_mxfp4_cache(TensorView kv_cache,
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +0/-5 (5 lines); hunks: -154,7 +154,6 @@ def persistent_topk(; -167,7 +166,6 @@ def persistent_topk(; symbols: persistent_topk
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu
@@ -443,8 +443,6 @@ void dsv4_indexer_topk_prefill(TensorView logits, TensorView row_starts,
-constexpr int64_t kRadixTopkWorkspaceSize = 1024 * 1024;
@@ -557,18 +555,13 @@ void launch_noncluster_persistent_topk(
-void launch_persistent_topk(const TensorView& logits,
-                            const TensorView& lengths,
-                            TensorView& output,
-                            TensorView& workspace,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu
@@ -46,14 +46,9 @@ void dsv4_gather_paged_indexer_mxfp4_cache(TensorView kv_cache,
-void dsv4_persistent_topk(TensorView logits,
-                                 TensorView lengths,
-                                 TensorView output,
-                                 TensorView workspace,
-                                 int64_t k,
-                                 int64_t max_seq_len,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py
@@ -154,7 +154,6 @@ def persistent_topk(
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +18/-38; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +3/-8; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +0/-5
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #1770 - perf(moe): Optimize DeepSeek-V4/V4.1 routing and expert execution

- Link: https://github.com/lightseekorg/tokenspeed/pull/1770
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv4_router_gemm.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` and 6 files; associated commits `a24104a75258`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +1252/-120, 2248 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1 (31 lines); hunks: -25,6 +25,8; -185,6 +187,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: test_weight_dtype_scales_in_fp32_before_store, run, test_router_preserves_score_order_and_ties, test_router_pdl_chain_reads_updated_graph_input, touching `test_weight_dtype_scales_in_fp32_before_store, run, test_router_preserves_score_order_and_ties`; `test/runtime/test_deepseek_v4_config.py` modified +150/-4 (154 lines); hunks: -27,7 +27,7; -402,12 +402,14 @@ def fake_moe_topk(*args, **kwargs):; symbols: fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts, __init__, touching `fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts`; `tokenspeed-kernel/test/nvidia/ops/test_dsv4_router_gemm.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: test_shared_router_accuracy_and_graph, test_unsupported_inputs_keep_cuda_dispatch, test_missing_cute_dependency_keeps_cuda_fallback, test_serving_fallback_preserves_captured_router, touching `test_shared_router_accuracy_and_graph, test_unsupported_inputs_keep_cuda_dispatch, test_missing_cute_dependency_keeps_cuda_fallback`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1 (31 lines); hunks: -25,6 +25,8; -185,6 +187,7 @@ def __init__(; symbols: __init__, forward
  - `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py` added +189/-0 (189 lines); hunks: -0,0 +1,189; symbols: test_weight_dtype_scales_in_fp32_before_store, run, test_router_preserves_score_order_and_ties, test_router_pdl_chain_reads_updated_graph_input
  - `test/runtime/test_deepseek_v4_config.py` modified +150/-4 (154 lines); hunks: -27,7 +27,7; -402,12 +402,14 @@ def fake_moe_topk(*args, **kwargs):; symbols: fake_moe_topk, test_deepseek_v4_topk_routes_simulated_logits, FakeExperts, __init__
  - `tokenspeed-kernel/test/nvidia/ops/test_dsv4_router_gemm.py` added +129/-0 (129 lines); hunks: -0,0 +1,129; symbols: test_shared_router_accuracy_and_graph, test_unsupported_inputs_keep_cuda_dispatch, test_missing_cute_dependency_keeps_cuda_fallback, test_serving_fallback_preserves_captured_router
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +60/-4 (64 lines); hunks: -29,12 +29,59; -68,7 +115,8 @@ def test_router_matches_reference(; symbols: test_router_reuses_compilation_across_token_counts, run, test_router_matches_reference
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -25,6 +25,8 @@
+from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
+from tokenspeed_kernel.platform import pdl_enabled
@@ -185,6 +187,7 @@ def __init__(
+        weights_dtype: torch.dtype,
@@ -193,6 +196,7 @@ def __init__(
+        self.weights_dtype = weights_dtype
diff -- tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py
@@ -0,0 +1,189 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_deepseek_v4_config.py
@@ -27,7 +27,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +30/-1
  - tests: `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py` added +189/-0; `test/runtime/test_deepseek_v4_config.py` modified +150/-4; `tokenspeed-kernel/test/nvidia/ops/test_dsv4_router_gemm.py` added +129/-0; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +60/-4; `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` modified +51/-3
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/nvidia/ops/moe/test_dsv4_routing_topk.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/nvidia/ops/test_dsv4_router_gemm.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2219 - perf(dsv41): Fuse attention preprocessing and share Q quantization

- Link: https://github.com/lightseekorg/tokenspeed/pull/2219
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py` and 7 files; associated commits `2d328a89463a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +3051/-120, 3912 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15 (135 lines); hunks: -76,6 +76,9; -85,7 +88,10; symbols: prepare_weight_scales, apply, __init__, forward, touching `prepare_weight_scales, apply, __init__`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11 (80 lines); hunks: -1022,20 +1022,34 @@ def compress(; -1053,9 +1067,41 @@ def write_global(; symbols: compress, write_global, select_global, forward_v41, touching `compress, write_global, select_global`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4 (18 lines); hunks: -124,7 +124,7 @@ def __init__(; -136,15 +136,21 @@ def _workspace(self, swa, positions, swa_rope_cache):; symbols: __init__, query_metadata, _workspace, touching `__init__, query_metadata, _workspace`; `test/runtime/test_deepseek_v41_attention.py` added +378/-0 (378 lines); hunks: -0,0 +1,378; symbols: _Projection, __init__, forward, _make_indexer, touching `_Projection, __init__, forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15 (135 lines); hunks: -76,6 +76,9; -85,7 +88,10; symbols: prepare_weight_scales, apply, __init__, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11 (80 lines); hunks: -1022,20 +1022,34 @@ def compress(; -1053,9 +1067,41 @@ def write_global(; symbols: compress, write_global, select_global, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4 (18 lines); hunks: -124,7 +124,7 @@ def __init__(; -136,15 +136,21 @@ def _workspace(self, swa, positions, swa_rope_cache):; symbols: __init__, query_metadata, _workspace
  - `test/runtime/test_deepseek_v41_attention.py` added +378/-0 (378 lines); hunks: -0,0 +1,378; symbols: _Projection, __init__, forward, _make_indexer
  - `test/runtime/test_deepseek_v41_cache.py` modified +237/-6 (243 lines); hunks: -25,6 +25,7; -541,6 +542,7 @@ def test_write_global_masks_rows_below_the_replay_floor(monk...; symbols: test_write_global_masks_rows_below_the_replay_floor, _decode_compute
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +120/-15; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +69/-11; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +14/-4
  - tests: `test/runtime/test_deepseek_v41_attention.py` added +378/-0; `test/runtime/test_deepseek_v41_cache.py` modified +237/-6; `test/runtime/test_deepseek_v41_model.py` modified +88/-45; `test/runtime/test_deepseek_v41_dspark.py` modified +54/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2290 - perf(dsv41): Optimize sparse indexer scoring and Top-K preparation

- Link: https://github.com/lightseekorg/tokenspeed/pull/2290
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py` and 6 files; associated commits `f6ef2a8c8c70`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +2169/-177, 2829 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26 (112 lines); hunks: -1133,9 +1133,10 @@ def select_global(; -1186,7 +1187,13 @@ def select_global(; symbols: select_global, touching `select_global`; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5 (13 lines); hunks: -115,13 +115,16 @@ class V41CacheFormat:; symbols: V41CacheFormat, touching `V41CacheFormat`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -147,22 +147,29 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: groups, add, touching `groups, add`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3 (9 lines); hunks: -1028,9 +1028,12 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26 (112 lines); hunks: -1133,9 +1133,10 @@ def select_global(; -1186,7 +1187,13 @@ def select_global(; symbols: select_global
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5 (13 lines); hunks: -115,13 +115,16 @@ class V41CacheFormat:; symbols: V41CacheFormat
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -147,22 +147,29 @@ def groups(self) -> tuple[CacheGroupDeclaration, ...]:; symbols: groups, add
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3 (9 lines); hunks: -1028,9 +1028,12 @@ def forward(; symbols: forward
  - `test/runtime/test_deepseek_v41_cache.py` modified +301/-46 (347 lines); hunks: -236,32 +236,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -1071,24 +1047,28 @@ def test_pool_reports_the_whole_arena_as_kv_bytes():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _tables, _extend, test_pool_reports_the_whole_arena_as_kv_bytes
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +86/-26; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +8/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-2; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-3
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +301/-46; `test/runtime/test_deepseek_v41_model.py` modified +37/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2377 - perf(dsv41): Reuse indexer metadata across attention layers

- Link: https://github.com/lightseekorg/tokenspeed/pull/2377
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `69e6f9b22e3e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +588/-61, 1028 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17 (116 lines); hunks: -205,6 +205,19 @@ class V41SWAQueryPlan:; -262,6 +275,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend, __init__, touching `V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1 (9 lines); hunks: -1572,6 +1572,8 @@ def forward(; -1584,7 +1586,9 @@ def forward(; symbols: forward, _run_layer, encoder_forward, narrowing_forward, touching `forward, _run_layer, encoder_forward`; `test/runtime/test_deepseek_v41_cache.py` modified +133/-0 (133 lines); hunks: -215,6 +215,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -231,6 +233,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute, scored, touching `test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute`; `test/runtime/test_deepseek_v41_model.py` modified +15/-0 (15 lines); hunks: -328,6 +328,15 @@ def forward_v41(; -1009,6 +1018,9 @@ def whole():; symbols: forward_v41, indexer_needs_scores, begin_indexer_forward, end_indexer_forward, touching `forward_v41, indexer_needs_scores, begin_indexer_forward`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17 (116 lines); hunks: -205,6 +205,19 @@ class V41SWAQueryPlan:; -262,6 +275,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; symbols: V41SWAQueryPlan, V41IndexGeometry, DeepseekV41AttentionBackend, __init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1 (9 lines); hunks: -1572,6 +1572,8 @@ def forward(; -1584,7 +1586,9 @@ def forward(; symbols: forward, _run_layer, encoder_forward, narrowing_forward
  - `test/runtime/test_deepseek_v41_cache.py` modified +133/-0 (133 lines); hunks: -215,6 +215,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -231,6 +233,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; symbols: test_rebinding_cache_pool_drops_pool_derived_state, test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits, _decode_compute, scored
  - `test/runtime/test_deepseek_v41_model.py` modified +15/-0 (15 lines); hunks: -328,6 +328,15 @@ def forward_v41(; -1009,6 +1018,9 @@ def whole():; symbols: forward_v41, indexer_needs_scores, begin_indexer_forward, end_indexer_forward
- Key code excerpts:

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
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -215,6 +215,8 @@ def test_rebinding_cache_pool_drops_pool_derived_state():
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +99/-17; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +133/-0; `test/runtime/test_deepseek_v41_model.py` modified +15/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2378 - fix(dsv41): derive image routing masks from multimodal spans

- Link: https://github.com/lightseekorg/tokenspeed/pull/2378
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`; associated commits `c6027a816540`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +109/-4, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -147,8 +147,8; -1717,6 +1717,34 @@ def allocate_decoder_state(self, rows: int) -> V41RowState:; symbols: allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM, prepare_model_kwargs, touching `allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM`; `test/runtime/test_deepseek_v41_inputs.py` modified +75/-0 (75 lines); hunks: -34,6 +34,7; -56,6 +57,13; symbols: test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp, touching `test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -147,8 +147,8; -1717,6 +1717,34 @@ def allocate_decoder_state(self, rows: int) -> V41RowState:; symbols: allocate_decoder_state, _image_mask_from_spans, DeepseekV41ForCausalLM, prepare_model_kwargs
  - `test/runtime/test_deepseek_v41_inputs.py` modified +75/-0 (75 lines); hunks: -34,6 +34,7; -56,6 +57,13; symbols: test_forced_single_token_resets_draft_tree_parents, test_image_mask_survives_input_clamp
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +31/-3
  - tests: `test/runtime/test_deepseek_v41_inputs.py` modified +75/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_inputs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2477 - fix(dsv41): address the post-merge review of the DSV4.1 performance PRs

- Link: https://github.com/lightseekorg/tokenspeed/pull/2477
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py` and 12 files; associated commits `d6c64a4b6851`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +724/-333, 1764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28 (100 lines); hunks: -36,7 +36,8; -155,7 +156,6; symbols: prepare_weight_scales, apply, __init__, forward, touching `prepare_weight_scales, apply, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37 (37 lines); hunks: -56,7 +56,6; -83,7 +82,6; symbols: from_config, build_engram_previous_tokens, EngramHashState, touching `from_config, build_engram_previous_tokens, EngramHashState`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5 (7 lines); hunks: -146,11 +146,8 @@ def _workspace(self, swa, positions, swa_rope_cache, swa_no...; symbols: _workspace, touching `_workspace`; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4 (5 lines); hunks: -513,7 +513,7 @@ def forward_normal(; -530,9 +530,6 @@ def forward_normal(; symbols: forward_normal, touching `forward_normal`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28 (100 lines); hunks: -36,7 +36,8; -155,7 +156,6; symbols: prepare_weight_scales, apply, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37 (37 lines); hunks: -56,7 +56,6; -83,7 +82,6; symbols: from_config, build_engram_previous_tokens, EngramHashState
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5 (7 lines); hunks: -146,11 +146,8 @@ def _workspace(self, swa, positions, swa_rope_cache, swa_no...; symbols: _workspace
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4 (5 lines); hunks: -513,7 +513,7 @@ def forward_normal(; -530,9 +530,6 @@ def forward_normal(; symbols: forward_normal
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +3/-0 (3 lines); hunks: -1544,6 +1544,9 @@ def forward_v41(; symbols: forward_v41
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +72/-28; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +0/-37; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-5; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-4; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +3/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +90/-19; `test/runtime/test_deepseek_v4_config.py` modified +37/-69; `test/runtime/test_deepseek_v41_dspark.py` modified +30/-6
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2484 - test(dsv41): run the V4.1 runtime tests in the per-commit CI suite

- Link: https://github.com/lightseekorg/tokenspeed/pull/2484
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_eval.py` and 10 files; associated commits `3fa6135f4f42`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +106/-12, 342 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0 (6 lines); hunks: -29,6 +29,7; -38,6 +39,11; symbols: base_tokenizer, touching `base_tokenizer`; `test/runtime/test_deepseek_v41_vision.py` modified +12/-1 (13 lines); hunks: -20,17 +20,25; -159,7 +167,10 @@ def test_packed_metadata_and_rope():; symbols: _model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation, touching `_model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation`; `test/runtime/test_deepseek_v41_engram.py` modified +11/-1 (12 lines); hunks: -44,6 +44,7; -59,6 +60,11; symbols: build_engram_previous_tokens, test_cuda_quantized_projection_forward, touching `build_engram_previous_tokens, test_cuda_quantized_projection_forward`; `test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -32,6 +32,7; -91,6 +92,11; symbols: test_cuda_exact_fp8_linear_and_engram_method, touching `test_cuda_exact_fp8_linear_and_engram_method`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0 (6 lines); hunks: -29,6 +29,7; -38,6 +39,11; symbols: base_tokenizer
  - `test/runtime/test_deepseek_v41_vision.py` modified +12/-1 (13 lines); hunks: -20,17 +20,25; -159,7 +167,10 @@ def test_packed_metadata_and_rope():; symbols: _model, test_packed_metadata_and_rope, test_packed_matches_independent_images_and_isolation
  - `test/runtime/test_deepseek_v41_engram.py` modified +11/-1 (12 lines); hunks: -44,6 +44,7; -59,6 +60,11; symbols: build_engram_previous_tokens, test_cuda_quantized_projection_forward
  - `test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -32,6 +32,7; -91,6 +92,11; symbols: test_cuda_exact_fp8_linear_and_engram_method
  - `test/runtime/test_deepseek_v41_cache.py` modified +10/-1 (11 lines); hunks: -18,6 +18,8; -70,6 +72,11; symbols: test_packed_compressor_rejected_suffix_every_acceptance
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` modified +6/-0; `test/runtime/test_deepseek_v41_vision.py` modified +12/-1; `test/runtime/test_deepseek_v41_engram.py` modified +11/-1; `test/runtime/test_deepseek_v41_model.py` modified +7/-5; `test/runtime/test_deepseek_v41_cache.py` modified +10/-1; `test/runtime/test_deepseek_v41_attention.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2494 - test(kernel): consolidate torch references under numerics/torch

- Link: https://github.com/lightseekorg/tokenspeed/pull/2494
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `323beb2ebd3f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 183 files, +7097/-3546, 14764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +15/-46 (61 lines); hunks: -19,6 +19,10; -100,17 +104,6 @@ def _fake_pool(*group_specs, **arena_attrs) -> SimpleNamesp...; symbols: _fake_pool, _mhc_sinkhorn_reference, _mhc_pre_reference, _mhc_post_reference, touching `_fake_pool, _mhc_sinkhorn_reference, _mhc_pre_reference`; `test/runtime/test_deepseek_v41_model.py` modified +2/-20 (22 lines); hunks: -45,6 +45,7; -588,25 +589,6 @@ def test_reference_linear_construction_preserves_checkpoint...; symbols: test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference, test_single_pass_two_layer_chain_and_comb_orientation, touching `test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference, test_single_pass_two_layer_chain_and_comb_orientation`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7; `python/tokenspeed/runtime/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py` modified +2/-2 (4 lines); hunks: -110,7 +110,7 @@ def fp8_channel_gemm_available(platform=None) -> bool:; -128,7 +128,7 @@ def fp8_unscaled_gemm_available(platform=None) -> bool:; symbols: fp8_channel_gemm_available, fp8_unscaled_gemm_available, fp8_unscaled_linear, touching `fp8_channel_gemm_available, fp8_unscaled_gemm_available, fp8_unscaled_linear`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +15/-46 (61 lines); hunks: -19,6 +19,10; -100,17 +104,6 @@ def _fake_pool(*group_specs, **arena_attrs) -> SimpleNamesp...; symbols: _fake_pool, _mhc_sinkhorn_reference, _mhc_pre_reference, _mhc_post_reference
  - `test/runtime/test_deepseek_v41_model.py` modified +2/-20 (22 lines); hunks: -45,6 +45,7; -588,25 +589,6 @@ def test_reference_linear_construction_preserves_checkpoint...; symbols: test_reference_linear_construction_preserves_checkpoint_loading, _mix_reference, test_single_pass_two_layer_chain_and_comb_orientation
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7
  - `python/tokenspeed/runtime/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py` modified +2/-2 (4 lines); hunks: -110,7 +110,7 @@ def fp8_channel_gemm_available(platform=None) -> bool:; -128,7 +128,7 @@ def fp8_unscaled_gemm_available(platform=None) -> bool:; symbols: fp8_channel_gemm_available, fp8_unscaled_gemm_available, fp8_unscaled_linear
  - `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` added +448/-0 (448 lines); hunks: -0,0 +1,448; symbols: torch_dsv41_cache_quantize, torch_dsv41_compressor_pairs, slot, dsv41_key_norm_rope
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -19,6 +19,10 @@
+from tokenspeed_kernel.numerics.torch.residual import (
+    torch_mhc_post,
+    torch_mhc_pre,
+)
@@ -100,17 +104,6 @@ def _fake_pool(*group_specs, **arena_attrs) -> SimpleNamespace:
-def _mhc_sinkhorn_reference(
diff -- test/runtime/test_deepseek_v41_model.py
@@ -45,6 +45,7 @@
+from tokenspeed_kernel.numerics.torch.residual import torch_mhc_mixes
@@ -588,25 +589,6 @@ def test_reference_linear_construction_preserves_checkpoint_loading(
-def _mix_reference(x, weight, scale, base, eps, hc_eps, iters):
-    hc = x.shape[-2]
-    flat = x.float().flatten(-2)
-    logits = F.linear(flat, weight) * torch.rsqrt(
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -25,7 +25,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +15/-46; `test/runtime/test_deepseek_v41_model.py` modified +2/-20; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/dsv41.py` added +448/-0; `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/moe.py` added +391/-0; `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/attention/kpool.py` added +332/-0; `tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/residual.py` added +328/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2480 - perf(dsv41): apply various fusion optimizations

- Link: https://github.com/lightseekorg/tokenspeed/pull/2480
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_attention.py` and 6 files; associated commits `5794e514edbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1476/-80, 2465 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22 (186 lines); hunks: -86,20 +86,28; -111,6 +119,7; symbols: apply_with_activation, _v41_hc_input, _all_reduce_output, _reduce_hc_post, touching `apply_with_activation, _v41_hc_input, _all_reduce_output`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1 (24 lines); hunks: -1517,8 +1517,12 @@ def forward_v41(; -1607,6 +1611,7 @@ def forward_v41(; symbols: forward_v41, forward_decode, touching `forward_v41, forward_decode`; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4 (19 lines); hunks: -506,9 +506,14 @@ def forward_normal(; -530,7 +535,7 @@ def forward_normal(; symbols: forward_normal, forward, touching `forward_normal, forward`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2 (9 lines); hunks: -170,15 +170,20 @@ def forward_v41(; symbols: forward_v41, _kernel_forward, touching `forward_v41, _kernel_forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22 (186 lines); hunks: -86,20 +86,28; -111,6 +119,7; symbols: apply_with_activation, _v41_hc_input, _all_reduce_output, _reduce_hc_post
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1 (24 lines); hunks: -1517,8 +1517,12 @@ def forward_v41(; -1607,6 +1611,7 @@ def forward_v41(; symbols: forward_v41, forward_decode
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4 (19 lines); hunks: -506,9 +506,14 @@ def forward_normal(; -530,7 +535,7 @@ def forward_normal(; symbols: forward_normal, forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2 (9 lines); hunks: -170,15 +170,20 @@ def forward_v41(; symbols: forward_v41, _kernel_forward
  - `test/runtime/test_deepseek_v41_model.py` modified +33/-9 (42 lines); hunks: -245,8 +245,16 @@ def __init__(self, config, mapping, quant_config, layer_ind...; -314,6 +322,7 @@ def forward_v41(; symbols: __init__, forward, forward_v41, test_single_pass_two_layer_chain_and_comb_orientation
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +164/-22; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +23/-1; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +15/-4; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-2
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +33/-9; `test/runtime/test_deepseek_v41_attention.py` modified +5/-5
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2511 - fix(dsv41): post-process weights after the loader frame releases them

- Link: https://github.com/lightseekorg/tokenspeed/pull/2511
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `b6cc3882a0f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +29/-1, 58 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1 (7 lines); hunks: -2517,7 +2517,6 @@ def _load_text_weights(; -2638,6 +2637,12 @@ def text_weights():; symbols: _load_text_weights, _load_missing_engram_tables, text_weights, touching `_load_text_weights, _load_missing_engram_tables, text_weights`; `test/runtime/test_deepseek_v41_model.py` modified +23/-0 (23 lines); hunks: -33,6 +33,7; -2407,6 +2408,28 @@ def test_strict_checkpoint_load_tp4_ep4(monkeypatch, rank...; symbols: test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights, touching `test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1 (7 lines); hunks: -2517,7 +2517,6 @@ def _load_text_weights(; -2638,6 +2637,12 @@ def text_weights():; symbols: _load_text_weights, _load_missing_engram_tables, text_weights
  - `test/runtime/test_deepseek_v41_model.py` modified +23/-0 (23 lines); hunks: -33,6 +33,7; -2407,6 +2408,28 @@ def test_strict_checkpoint_load_tp4_ep4(monkeypatch, rank...; symbols: test_strict_checkpoint_load_tp4_ep4, test_post_load_can_free_the_loaded_experts, post_load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +23/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2479 - fix(topk): refine overflowing CUDA persistent buckets

- Link: https://github.com/lightseekorg/tokenspeed/pull/2479
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`; associated commits `c8b4c742fd18`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +645/-108, 952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +181/-102 (283 lines); hunks: -32,8 +32,8; -175,8 +175,11 @@ struct MaxSmem {.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +181/-102 (283 lines); hunks: -32,8 +32,8; -175,8 +175,11 @@ struct MaxSmem {
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh
@@ -32,8 +32,8 @@
-/// Algorithm: fp16 coarse histogram -> threshold bin -> fp32-boundary collect ->
-/// exact radix tie-break.
+/// Algorithm: fp16 coarse histogram -> threshold bin -> fp32 radix refinement
+/// on overflow -> ordered-key collect -> exact radix tie-break.
@@ -175,8 +175,11 @@ struct MaxSmem {
-  uint32_t bits = __float_as_uint(x);
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh` modified +181/-102
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_persistent_topk.cuh`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2512 - fix(dspark): support dsv41 DSpark with TP1 attention and fused EP

- Link: https://github.com/lightseekorg/tokenspeed/pull/2512
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_inputs.py` and 7 files; associated commits `3e79886acd82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +234/-78, 670 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9 (18 lines); hunks: -45,9 +45,9; -1620,16 +1620,16 @@ def __init__(; symbols: __init__, narrowing_forward, touching `__init__, narrowing_forward`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2 (4 lines); hunks: -251,8 +251,8 @@ def local_base_logits(; symbols: local_base_logits, __init__, touching `local_base_logits, __init__`; `test/runtime/test_deepseek_v41_dspark.py` modified +83/-2 (85 lines); hunks: -655,7 +655,10 @@ def _assert_drafts_follow_their_rows(adapter, windows, pool):; -727,6 +730,11 @@ def run(order):; symbols: _assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts, test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, touching `_assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts`; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29 (82 lines); hunks: -91,8 +91,6 @@ def __init__(; -115,25 +113,21 @@ def __init__(; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens, wire_target, touching `__init__, _validate_tp_only_mapping, idle_forward_global_num_tokens`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9 (18 lines); hunks: -45,9 +45,9; -1620,16 +1620,16 @@ def __init__(; symbols: __init__, narrowing_forward
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2 (4 lines); hunks: -251,8 +251,8 @@ def local_base_logits(; symbols: local_base_logits, __init__
  - `test/runtime/test_deepseek_v41_dspark.py` modified +83/-2 (85 lines); hunks: -655,7 +655,10 @@ def _assert_drafts_follow_their_rows(adapter, windows, pool):; -727,6 +730,11 @@ def run(order):; symbols: _assert_drafts_follow_their_rows, run, _assert_drafter_run_writes_rows_and_drafts, test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29 (82 lines); hunks: -91,8 +91,6 @@ def __init__(; -115,25 +113,21 @@ def __init__(; symbols: __init__, _validate_tp_only_mapping, idle_forward_global_num_tokens, wire_target
  - `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +8/-9 (17 lines); hunks: -34,15 +34,17 @@ def test_draft_idle_global_num_tokens_match_multi_step_decod...; -51,20 +53,17 @@ def test_draft_idle_global_num_tokens_match_multi_step_decod...; symbols: test_draft_idle_global_num_tokens_match_multi_step_decode_shape, test_block_drafters_idle_with_one_forward_of_the_targets_rows
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-9; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-2; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +53/-29
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +83/-2; `test/runtime/test_deepseek_v4_mtp_prefix_cache.py` modified +8/-9; `test/runtime/test_deepseek_v4_config.py` modified +0/-9; `test/runtime/test_deepseek_v41_inputs.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_mtp_prefix_cache.py`, `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_inputs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2274 - feat(dsv41): context parallelism with QCP, KVP and DCP

- Link: https://github.com/lightseekorg/tokenspeed/pull/2274
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` and 11 files; associated commits `d1231abc428f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +2497/-75, 3357 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44 (518 lines); hunks: -42,13 +42,16; -58,6 +61,14; symbols: V41CompressorPlan, DeepseekV41AttentionBackend, __init__, validate_cache_pool, touching `V41CompressorPlan, DeepseekV41AttentionBackend, __init__`; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: gather_paged_history, gather_decode_history, touching `gather_paged_history, gather_decode_history`; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -55,13 +55,28 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -98,12 +113,48 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: DeepseekV41Config, generate, touching `DeepseekV41Config, generate`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2 (31 lines); hunks: -1137,17 +1137,43 @@ def forward(; -1156,6 +1182,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44 (518 lines); hunks: -42,13 +42,16; -58,6 +61,14; symbols: V41CompressorPlan, DeepseekV41AttentionBackend, __init__, validate_cache_pool
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0 (116 lines); hunks: -0,0 +1,116; symbols: gather_paged_history, gather_decode_history
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -55,13 +55,28 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -98,12 +113,48 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: DeepseekV41Config, generate
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2 (31 lines); hunks: -1137,17 +1137,43 @@ def forward(; -1156,6 +1182,7 @@ def forward(; symbols: forward
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-2 (17 lines); hunks: -221,6 +221,7 @@ def add(; -276,7 +277,10 @@ def token_capacity(self, layout: CacheLayout, num_lcm_block...; symbols: add, token_capacity, workspace_bytes
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +474/-44; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` added +116/-0; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +51/-0; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-2; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-0
  - tests: `test/runtime/test_deepseek_v41_kvp.py` added +436/-0; `test/runtime/test_deepseek_v41_cache.py` modified +129/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_kvp.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2529 - feat(numerics): plan batch-invariant kernels by capability

- Link: https://github.com/lightseekorg/tokenspeed/pull/2529
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `bc7edb188843`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 74 files, +2600/-277, 4450 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) ->...; symbols: process_weights_after_loading, prepare_weight_scales, touching `process_weights_after_loading, prepare_weight_scales`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -287,6 +287,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts, touching `test_router_to_mxfp4_experts`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) ->...; symbols: process_weights_after_loading, prepare_weight_scales
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -287,6 +287,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:; symbols: test_router_to_mxfp4_experts
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -321,6 +321,8 @@ def process_weights_after_loading(self, layer: nn.Module) -> None:
+        # Plans the batch-invariant GEMM under a bitwise envelope.
+        layer.quant_method.process_weights_after_loading(layer)
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -287,6 +287,7 @@ def test_router_to_mxfp4_experts(tokens: int) -> None:
+        features=frozenset(),
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-0
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2491 - perf(dsv41): speed up decode MoE experts and router on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/2491
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `11dbfba56ec0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +509/-21, 817 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0 (32 lines); hunks: -90,13 +90,15; -136,6 +138,7; symbols: _routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer, touching `_routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +26/-0 (26 lines); hunks: -27,6 +27,7; -145,6 +146,31 @@ def test_router_matches_reference(; symbols: test_router_matches_reference, test_fused_router_matches_logits_path, test_router_ties_and_graph_replay, touching `test_router_matches_reference, test_fused_router_matches_logits_path, test_router_ties_and_graph_replay`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0 (32 lines); hunks: -90,13 +90,15; -136,6 +138,7; symbols: _routing_inputs, _compute_topk_output, DeepseekV41DecoderLayer
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +26/-0 (26 lines); hunks: -27,6 +27,7; -145,6 +146,31 @@ def test_router_matches_reference(; symbols: test_router_matches_reference, test_fused_router_matches_logits_path, test_router_ties_and_graph_replay
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -90,13 +90,15 @@
+from tokenspeed_kernel.ops.moe import moe_topk
+from tokenspeed_kernel.selection import NoKernelFoundError
@@ -136,6 +138,7 @@
+from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
@@ -1337,6 +1340,35 @@ def _routing_inputs(self, hidden_states, image_mask):
+    def _compute_topk_output(self, hidden_states, image_mask):
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -27,6 +27,7 @@
+from tokenspeed_kernel.selection import NoKernelFoundError
@@ -145,6 +146,31 @@ def test_router_matches_reference(
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
+@pytest.mark.parametrize("experts", [256, 384])
+@pytest.mark.parametrize("tokens", [1, 16, 17])
+def test_fused_router_matches_logits_path(experts: int, tokens: int) -> None:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +32/-0
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +26/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2552 - perf(dsv41): gather Engram embeddings from strided hash IDs

- Link: https://github.com/lightseekorg/tokenspeed/pull/2552
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`; associated commits `f8abcfcff8b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +172/-8, 259 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1 (6 lines); hunks: -676,10 +676,14 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward, touching `forward`; `test/runtime/test_deepseek_v41_engram.py` modified +34/-0 (34 lines); hunks: -374,6 +374,40 @@ def test_scale_bytes_and_loader_validation():; symbols: test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model, touching `test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1 (6 lines); hunks: -676,10 +676,14 @@ def forward(self, indices: torch.Tensor) -> torch.Tensor:; symbols: forward
  - `test/runtime/test_deepseek_v41_engram.py` modified +34/-0 (34 lines); hunks: -374,6 +374,40 @@ def test_scale_bytes_and_loader_validation():; symbols: test_scale_bytes_and_loader_validation, test_embedding_noncontiguous_ids, _model
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-1
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +34/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2557 - perf(dsv41): fuse indexer RoPE and projection-weight scaling

- Link: https://github.com/lightseekorg/tokenspeed/pull/2557
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `c5b1dbed5a30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +191/-6, 277 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -82,6 +82,7; -819,6 +820,11 @@ def forward(; symbols: forward, key, touching `forward, key`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -82,6 +82,7; -819,6 +820,11 @@ def forward(; symbols: forward, key
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -82,6 +82,7 @@
+    rope_weights_inplace,
@@ -819,6 +820,11 @@ def forward(
+        if q.is_cuda and current_platform().is_cdna4:
+            rotary._prepare_cache(q.device)
+            return rope_weights_inplace(
+                q, positions, rotary.cos_sin_cache, weights, self.scale, None
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2719 - perf(amd): port gfx950 optimizations through 2026-10-26 to gfx1250

- Link: https://github.com/lightseekorg/tokenspeed/pull/2719
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `fb3e2f4a4d11`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +1292/-148, 1924 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -820,7 +820,7 @@ def forward(; symbols: forward, touching `forward`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +59/-5 (64 lines); hunks: -28,6 +28,18; -77,7 +89,9 @@ def run(tokens):; symbols: run, test_router_matches_reference, test_fused_router_matches_logits_path, touching `run, test_router_matches_reference, test_fused_router_matches_logits_path`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -820,7 +820,7 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +59/-5 (64 lines); hunks: -28,6 +28,18; -77,7 +89,9 @@ def run(tokens):; symbols: run, test_router_matches_reference, test_fused_router_matches_logits_path
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -820,7 +820,7 @@ def forward(
-        if q.is_cuda and current_platform().is_cdna4:
+        if q.is_cuda and (current_platform().is_cdna4 or current_platform().is_cdna5):
diff -- tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py
@@ -28,6 +28,18 @@
+from utils import kernel_supported
+_TOPK_KERNELS = [
+    "triton_sqrt_softplus_topk",
+    pytest.param(
+        "gluon_sqrt_softplus_topk_gfx1250",
+        marks=pytest.mark.skipif(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-1
  - tests: `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +59/-5
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2835 - refactor: remove DeepSeek V4 support

- Link: https://github.com/lightseekorg/tokenspeed/pull/2835
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `test/cli/test_serve_smg_deepseek_v41.py`, `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` and 6 files; associated commits `1addfa453060`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +392/-12454, 14146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10 (13 lines); hunks: -68,7 +68,7 @@ def base_tokenizer():; -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding, touching `base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend`; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +2/-423 (425 lines); hunks: -6,17 +6,12; -25,422 +20,6; `test/runtime/test_deepseek_v4_config.py` modified +4/-335 (339 lines); hunks: -23,29 +23,14; -55,9 +40,6; symbols: TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, refresh_decode_metadata, touching `TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config`; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +1/-119 (120 lines); hunks: -1,4 +1,4; -24,30 +24,6 @@ def _load_dsv4_attention_module():; symbols: _load_dsv4_attention_module, has_fused_qnorm_rope_kv_insert, has_indexer_topk_prefill, has_indexer_mxfp4_paged_gather, touching `_load_dsv4_attention_module, has_fused_qnorm_rope_kv_insert, has_indexer_topk_prefill`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10 (13 lines); hunks: -68,7 +68,7 @@ def base_tokenizer():; -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(; symbols: base_tokenizer, test_effort_is_forwarded_without_v4_filtering, test_tokenization_has_one_bos_and_preserves_backend, test_media_is_rejected_before_encoding
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +2/-423 (425 lines); hunks: -6,17 +6,12; -25,422 +20,6
  - `test/runtime/test_deepseek_v4_config.py` modified +4/-335 (339 lines); hunks: -23,29 +23,14; -55,9 +40,6; symbols: TestDeepseekV4Config, test_config_registry, test_fp4_expert_contract_overrides_model_wide_fp8_config, refresh_decode_metadata
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +1/-119 (120 lines); hunks: -1,4 +1,4; -24,30 +24,6 @@ def _load_dsv4_attention_module():; symbols: _load_dsv4_attention_module, has_fused_qnorm_rope_kv_insert, has_indexer_topk_prefill, has_indexer_mxfp4_paged_gather
  - `tokenspeed-kernel/test/ops/attention/test_triton_dsv4_attention.py` modified +11/-57 (68 lines); hunks: -25,18 +25,7; -51,73 +40,38 @@ def _reference(; symbols: _cache, _reference, test_selected_attention_and_graph_replay
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v41_tokenizer.py
@@ -68,7 +68,7 @@ def base_tokenizer():
-    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder, is_v41=True)
+    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder)
@@ -93,7 +93,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(
-    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder, is_v41=True)
+    tokenizer = hf._wrap_deepseek_tokenizer(base_tokenizer, encoder)
@@ -140,7 +140,7 @@ def test_tokenization_has_one_bos_and_preserves_backend(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu
@@ -6,17 +6,12 @@
- *   - Exposed only the DeepSeek V4 CSA top-k contracts needed by the model
- *     runtime.
+ *   - Exposed only the persistent decode top-k contract needed by the
+ *     model runtime.
-#include <algorithm>
-#include <cfloat>
diff -- test/runtime/test_deepseek_v4_config.py
@@ -23,29 +23,14 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_tokenizer.py` modified +3/-10; `test/runtime/test_deepseek_v4_config.py` modified +4/-335; `tokenspeed-kernel/test/ops/attention/test_triton_dsv4_attention.py` modified +11/-57; `test/cli/test_serve_smg_deepseek_v41.py` modified +1/-4
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_topk.cu` modified +2/-423; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +1/-119; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/csrc/dsv4_attention_binding.cu` modified +0/-30
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_tokenizer.py`, `test/runtime/test_deepseek_v4_config.py`, `tokenspeed-kernel/test/ops/attention/test_triton_dsv4_attention.py`, `test/cli/test_serve_smg_deepseek_v41.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2918 - perf(dsv41): rotate the decode query tail in place, 8 heads per program

- Link: https://github.com/lightseekorg/tokenspeed/pull/2918
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `6f1e875af081`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +81/-17, 179 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4 (16 lines); hunks: -887,6 +887,8 @@ def __init__(; -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: to...; symbols: __init__, load_sink, _kernel_attn_sink, forward, touching `__init__, load_sink, _kernel_attn_sink`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4 (16 lines); hunks: -887,6 +887,8 @@ def __init__(; -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: to...; symbols: __init__, load_sink, _kernel_attn_sink, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -887,6 +887,8 @@ def __init__(
+        # FlashMLA decode takes 64 or 128 query heads.
+        self.n_kernel_heads = 64 if self.n_local_heads <= 64 else 128
@@ -970,14 +972,15 @@ def load_sink(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
-        padded = 64 if self.n_local_heads <= 64 else 128
-        if not self.attn_sink.is_cuda or padded == self.n_local_heads:
+        if not self.attn_sink.is_cuda or self.n_kernel_heads == self.n_local_heads:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +12/-4
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2686 - feat(dsv41): support model-wide QCP and KVP/DCP for PD serving

- Link: https://github.com/lightseekorg/tokenspeed/pull/2686
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` and 13 files; associated commits `2e06c60947ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +2735/-186, 4240 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79 (394 lines); hunks: -71,7 +71,7; -108,13 +108,14; symbols: _column, __init__, forward, touching `_column, __init__, forward`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19 (272 lines); hunks: -44,20 +44,17; -92,6 +89,7; symbols: V41RowPlan, V41DecoderView, V41PrefillQueryShard, V41PrefillRequestPlan, touching `V41RowPlan, V41DecoderView, V41PrefillQueryShard`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8 (47 lines); hunks: -29,7 +29,9; -71,7 +73,13; symbols: load_sharded, forward, touching `load_sharded, forward`; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -69,8 +69,8 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; -119,6 +119,34 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: generate, touching `generate`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79 (394 lines); hunks: -71,7 +71,7; -108,13 +108,14; symbols: _column, __init__, forward
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19 (272 lines); hunks: -44,20 +44,17; -92,6 +89,7; symbols: V41RowPlan, V41DecoderView, V41PrefillQueryShard, V41PrefillRequestPlan
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8 (47 lines); hunks: -29,7 +29,9; -71,7 +73,13; symbols: load_sharded, forward
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3 (34 lines); hunks: -69,8 +69,8 @@ def generate(cls, server_args, model_config, is_draft: bool) -...; -119,6 +119,34 @@ def generate(cls, server_args, model_config, is_draft: bool...; symbols: generate
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +13/-0 (13 lines); hunks: -102,6 +102,19 @@ def gather_decode_history(; symbols: gather_decode_history
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +315/-79; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +253/-19; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +39/-8; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +31/-3; `python/tokenspeed/runtime/layers/attention/deepseek_v41_kvp.py` modified +13/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +775/-14; `test/runtime/test_deepseek_v41_model.py` modified +324/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2986 - refactor(models): move DSV4.1, GLM-5.3-Flash, MiniMax-M3 and Inkling MLPs onto GatedMLP

- Link: https://github.com/lightseekorg/tokenspeed/pull/2986
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `17f57c78a666`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +197/-270, 828 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73 (96 lines); hunks: -34,11 +34,7; -71,62 +67,6 @@ def _deepseek_v4_mega_moe_max_num_tokens() -> int:; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward, touching `_deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10 (23 lines); hunks: -143,6 +143,7; -165,7 +166,7; symbols: __init__, _renormalize_routing_weights, touching `__init__, _renormalize_routing_weights`; `test/runtime/test_deepseek_v4_config.py` modified +35/-13 (48 lines); hunks: -56,7 +56,6; -583,7 +582,8 @@ def test_deepseek_v4_moe_keeps_finalize_for_unsupported_cons...; symbols: test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group, _make_fake_mega_deepseek_v4_moe, touching `test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group`; `test/runtime/test_deepseek_v41_model.py` modified +12/-10 (22 lines); hunks: -70,6 +70,7; -722,17 +723,18 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding, touching `test_scale_expansion_then_tp_and_merged_sharding`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73 (96 lines); hunks: -34,11 +34,7; -71,62 +67,6 @@ def _deepseek_v4_mega_moe_max_num_tokens() -> int:; symbols: _deepseek_v4_mega_moe_max_num_tokens, DeepseekV4MLP, __init__, forward
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10 (23 lines); hunks: -143,6 +143,7; -165,7 +166,7; symbols: __init__, _renormalize_routing_weights
  - `test/runtime/test_deepseek_v4_config.py` modified +35/-13 (48 lines); hunks: -56,7 +56,6; -583,7 +582,8 @@ def test_deepseek_v4_moe_keeps_finalize_for_unsupported_cons...; symbols: test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_shared_mlp_uses_dense_tp, test_deepseek_v4_shared_expert_tp_group, _make_fake_mega_deepseek_v4_moe
  - `test/runtime/test_deepseek_v41_model.py` modified +12/-10 (22 lines); hunks: -70,6 +70,7; -722,17 +723,18 @@ def test_scale_expansion_then_tp_and_merged_sharding():; symbols: test_scale_expansion_then_tp_and_merged_sharding
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-73; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +13/-10
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +35/-13; `test/runtime/test_deepseek_v41_model.py` modified +12/-10
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2964 - perf(dsv41): batch native BF16 indexer scoring

- Link: https://github.com/lightseekorg/tokenspeed/pull/2964
- Status/date: merged / 2026-11-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`; associated commits `81aeea0f43df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +456/-56, 843 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3 (10 lines); hunks: -1398,9 +1398,11 @@ def select_global(; -1585,6 +1587,8 @@ def select_global(; symbols: select_global, touching `select_global`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3 (10 lines); hunks: -1398,9 +1398,11 @@ def select_global(; -1585,6 +1587,8 @@ def select_global(; symbols: select_global
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1398,9 +1398,11 @@ def select_global(
-        Full scans device-visible history in fixed partitions; Reindex scans
-        shape-bounded candidates. TP gathers small Q/weight tiles once, not
-        scores per history tile. No full-history query/score matrix is materialized.
+        Full scans device-visible history; Reindex scans shape-bounded candidates.
+        Replicated-cache decode scores the caller's complete query batch;
+        owner-local history retains per-request windows. Prefill bounds query
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-3
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2858 - perf(dsv41): retile gfx1250 indexer scoring and mHC projection

- Link: https://github.com/lightseekorg/tokenspeed/pull/2858
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `e7e9a2d767cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1368/-326, 2352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -39,6 +39,8; -247,7 +249,11 @@ def local_base_logits(; symbols: local_base_logits, touching `local_base_logits`; `test/runtime/test_deepseek_v41_dspark.py` modified +39/-0 (39 lines); hunks: -1084,6 +1084,45 @@ def test_dspark_base_logits_read_the_shared_head_in_place...; symbols: test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden, assert_fp32_head_math, touching `test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1 (8 lines); hunks: -39,6 +39,8; -247,7 +249,11 @@ def local_base_logits(; symbols: local_base_logits
  - `test/runtime/test_deepseek_v41_dspark.py` modified +39/-0 (39 lines); hunks: -1084,6 +1084,45 @@ def test_dspark_base_logits_read_the_shared_head_in_place...; symbols: test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph, test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard, draw_hidden, assert_fp32_head_math
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -39,6 +39,8 @@
+from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
+from tokenspeed_kernel.platform import current_platform
@@ -247,7 +249,11 @@ def local_base_logits(
-        if flat.is_cuda:
+        if flat.is_cuda and current_platform().is_cdna5:
+            logits = dsv4_linear_fp32(flat, head, override=None, solution=None)
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1084,6 +1084,45 @@ def test_dspark_base_logits_read_the_shared_head_in_place_under_cuda_graph(self)
+    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
+    @pytest.mark.parametrize("batch", [1, 16])
+    def test_dspark_base_logits_accumulate_fp32_on_the_tp4_vocab_shard(self, batch):
+        # V4.1 Flash: 5120 hidden, a 129280 / 4 vocabulary shard, block 5.
+        model = object.__new__(DeepseekV41DSparkModel)
+        generator = torch.Generator(device="cuda").manual_seed(batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-1
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +39/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2996 - perf(dsv41): group paged queries and prepare native scores once

- Link: https://github.com/lightseekorg/tokenspeed/pull/2996
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `65a0c7f292ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +782/-77, 1159 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2 (28 lines); hunks: -1687,7 +1687,11 @@ def select_global(; -2563,13 +2567,33 @@ def _selection_geometry(; symbols: select_global, _selection_geometry, touching `select_global, _selection_geometry`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4 (24 lines); hunks: -331,12 +331,28 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `test/runtime/test_deepseek_v41_cache.py` modified +101/-0 (101 lines); hunks: -1077,6 +1077,48 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -2873,6 +2915,65 @@ def run():; symbols: test_packed_config_and_recipe_capacity, test_workspace_reserves_full_paged_decode_scores, test_workspace_reserves_windowless_paged_prefill_scores, workspace, touching `test_packed_config_and_recipe_capacity, test_workspace_reserves_full_paged_decode_scores, test_workspace_reserves_windowless_paged_prefill_scores`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2 (28 lines); hunks: -1687,7 +1687,11 @@ def select_global(; -2563,13 +2567,33 @@ def _selection_geometry(; symbols: select_global, _selection_geometry
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4 (24 lines); hunks: -331,12 +331,28 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `test/runtime/test_deepseek_v41_cache.py` modified +101/-0 (101 lines); hunks: -1077,6 +1077,48 @@ def test_packed_config_and_recipe_capacity(verify_width,...; -2873,6 +2915,65 @@ def run():; symbols: test_packed_config_and_recipe_capacity, test_workspace_reserves_full_paged_decode_scores, test_workspace_reserves_windowless_paged_prefill_scores, workspace
- Key code excerpts:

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
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1077,6 +1077,48 @@ def test_packed_config_and_recipe_capacity(verify_width, overlap_depth):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +20/-4
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +101/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3010 - perf(dsv41): speed up the decode attention projections

- Link: https://github.com/lightseekorg/tokenspeed/pull/3010
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `17d551f75cdb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1755/-76, 2224 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32 (256 lines); hunks: -25,7 +25,8; -81,13 +82,21; symbols: apply, apply_with_activation, _reads_swizzled_scales, _replicated, touching `apply, apply_with_activation, _reads_swizzled_scales`; `test/runtime/test_deepseek_v41_model.py` modified +269/-4 (273 lines); hunks: -49,7 +49,13; -2220,6 +2226,198 @@ def fresh_model(model_config, load_config):; symbols: fresh_model, _TinyFp8WoAModel, __init__, post_load_weights, touching `fresh_model, _TinyFp8WoAModel, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32 (256 lines); hunks: -25,7 +25,8; -81,13 +82,21; symbols: apply, apply_with_activation, _reads_swizzled_scales, _replicated
  - `test/runtime/test_deepseek_v41_model.py` modified +269/-4 (273 lines); hunks: -49,7 +49,13; -2220,6 +2226,198 @@ def fresh_model(model_config, load_config):; symbols: fresh_model, _TinyFp8WoAModel, __init__, post_load_weights
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -25,7 +25,8 @@
-Only grouped wo_a is dequantized to BF16, after selecting this TP rank's rows.
+Grouped wo_a keeps its FP8 codes where a grouped FP8 kernel serves them, and is
+dequantized to BF16 otherwise, after selecting this TP rank's rows.
@@ -81,13 +82,21 @@
+    rope_quantize_fp8_grouped,
+    fp8_projection,
diff -- test/runtime/test_deepseek_v41_model.py
@@ -49,7 +49,13 @@
-from tokenspeed_kernel.ops.gemm import mm
+from tokenspeed_kernel.ops.gemm import (
+    fp8_projection,
+    grouped_fp8_projection,
+    grouped_fp8_projection_quantize_fp8,
+    has_grouped_fp8_projection,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +224/-32
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +269/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3028 - perf(moe): run the DSV4.1 shared expert inside the MegaMoE launch

- Link: https://github.com/lightseekorg/tokenspeed/pull/3028
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `66d1789d5cd0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +668/-51, 1043 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0 (64 lines); hunks: -21,6 +21,7; -50,6 +51,8; symbols: _deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading, fuse_shared_expert, touching `_deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading`; `test/runtime/test_deepseek_v41_model.py` modified +58/-0 (58 lines); hunks: -29,6 +29,7; -4281,3 +4282,60 @@ def test_distributed_model_qcp_four_way(monkeypatch, tmp_...; symbols: test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse, touching `test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0 (64 lines); hunks: -21,6 +21,7; -50,6 +51,8; symbols: _deepseek_v4_mega_moe_max_num_tokens, __init__, process_weights_after_loading, fuse_shared_expert
  - `test/runtime/test_deepseek_v41_model.py` modified +58/-0 (58 lines); hunks: -29,6 +29,7; -4281,3 +4282,60 @@ def test_distributed_model_qcp_four_way(monkeypatch, tmp_...; symbols: test_distributed_model_qcp_four_way, test_mega_moe_takes_the_shared_expert_once, fuse
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +64/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +58/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3067 - perf(dsv41): gather Engram host rows straight into wkv's MXFP8 input

- Link: https://github.com/lightseekorg/tokenspeed/pull/3067
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`; associated commits `ca12a68ffe9b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +377/-43, 513 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41 (113 lines); hunks: -33,8 +33,10; -501,6 +503,12 @@ def __init__(; symbols: __init__, _register_host_for_gpu, _apply, load_sharded, touching `__init__, _register_host_for_gpu, _apply`; `test/runtime/test_deepseek_v41_engram.py` modified +61/-0 (61 lines); hunks: -606,6 +606,67 @@ def test_cuda_quantized_projection_forward():; symbols: test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup, touching `test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41 (113 lines); hunks: -33,8 +33,10; -501,6 +503,12 @@ def __init__(; symbols: __init__, _register_host_for_gpu, _apply, load_sharded
  - `test/runtime/test_deepseek_v41_engram.py` modified +61/-0 (61 lines); hunks: -606,6 +606,67 @@ def test_cuda_quantized_projection_forward():; symbols: test_cuda_quantized_projection_forward, test_cuda_host_table_feeds_wkv_its_mxfp8_rows, test_distributed_four_way_lookup
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +72/-41
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +61/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3094 - test(dsv41): give the mega-MoE stand-in a shared_expert_fused field

- Link: https://github.com/lightseekorg/tokenspeed/pull/3094
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v4_config.py`; associated commits `3febbfd68a3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines); hunks: -658,6 +658,7 @@ def routed_experts(**kwargs):; symbols: routed_experts, touching `routed_experts`.
- Code diff details:
  - `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines); hunks: -658,6 +658,7 @@ def routed_experts(**kwargs):; symbols: routed_experts
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v4_config.py
@@ -658,6 +658,7 @@ def routed_experts(**kwargs):
+            shared_expert_fused=False,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v4_config.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3102 - perf: fuse V4.1 decode attention with FP8 output

- Link: https://github.com/lightseekorg/tokenspeed/pull/3102
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py` and 7 files; associated commits `df2818e680bf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1549/-20, 1861 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18 (117 lines); hunks: -80,6 +80,7; -96,6 +97,7; symbols: __init__, warmup_output_projections, prepare_fused_decode, _kernel_attn_sink, touching `__init__, warmup_output_projections, prepare_fused_decode`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1 (51 lines); hunks: -2011,6 +2011,11 @@ def _decode_schedule(self, swa_lens, global_lens):; -2028,14 +2033,19 @@ def forward_v41(; symbols: _decode_schedule, supports_fused_attention, forward_v41, touching `_decode_schedule, supports_fused_attention, forward_v41`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0 (30 lines); hunks: -126,6 +126,10 @@ def __init__(; -171,16 +175,42 @@ def forward_v41(; symbols: __init__, query_metadata, supports_fused_attention, _workspace, touching `__init__, query_metadata, supports_fused_attention`; `test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: pdl_for_fp8_gemm, _supported_config, _attention, _random_codes, touching `pdl_for_fp8_gemm, _supported_config, _attention`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18 (117 lines); hunks: -80,6 +80,7; -96,6 +97,7; symbols: __init__, warmup_output_projections, prepare_fused_decode, _kernel_attn_sink
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1 (51 lines); hunks: -2011,6 +2011,11 @@ def _decode_schedule(self, swa_lens, global_lens):; -2028,14 +2033,19 @@ def forward_v41(; symbols: _decode_schedule, supports_fused_attention, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0 (30 lines); hunks: -126,6 +126,10 @@ def __init__(; -171,16 +175,42 @@ def forward_v41(; symbols: __init__, query_metadata, supports_fused_attention, _workspace
  - `test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0 (581 lines); hunks: -0,0 +1,581; symbols: pdl_for_fp8_gemm, _supported_config, _attention, _random_codes
  - `test/runtime/test_deepseek_v41_cache.py` modified +11/-0 (11 lines); hunks: -751,6 +751,7 @@ def _decode_compute(backend, inputs, bs):; -1663,6 +1664,7 @@ def test_gpu_quantized_joint_attention_and_reindex_reuse():; symbols: _decode_compute, test_gpu_quantized_joint_attention_and_reindex_reuse, run, test_deferred_swa_norm_without_rope_cache_is_refused
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +99/-18; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +50/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +30/-0
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` added +581/-0; `test/runtime/test_deepseek_v41_cache.py` modified +11/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +2/-0; `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3126 - perf(dsv41): batch prefill indexer requests into one call

- Link: https://github.com/lightseekorg/tokenspeed/pull/3126
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `daef4d906952`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +771/-94, 1278 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15 (173 lines); hunks: -1400,9 +1400,9 @@ def select_global(; -1583,24 +1583,31 @@ def select_global(; symbols: select_global, touching `select_global`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13 (63 lines); hunks: -298,6 +298,8 @@ def workspace_bytes(self) -> int:; -331,8 +333,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `test/runtime/test_deepseek_v41_cache.py` modified +119/-1 (120 lines); hunks: -28,6 +28,7; -1055,7 +1056,8 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk, test_one_request_full_window_splits_when_logits_exceed_budget, touching `test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15 (173 lines); hunks: -1400,9 +1400,9 @@ def select_global(; -1583,24 +1583,31 @@ def select_global(; symbols: select_global
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13 (63 lines); hunks: -298,6 +298,8 @@ def workspace_bytes(self) -> int:; -331,8 +333,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `test/runtime/test_deepseek_v41_cache.py` modified +119/-1 (120 lines); hunks: -28,6 +28,7; -1055,7 +1056,8 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_packed_config_and_recipe_capacity, scored, test_canonical_prefill_batches_full_requests_into_one_index_topk, test_one_request_full_window_splits_when_logits_exceed_budget
- Key code excerpts:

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
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -28,6 +28,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +158/-15; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +50/-13
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +119/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3135 - perf(dsv41): batch prefill attention requests into one call

- Link: https://github.com/lightseekorg/tokenspeed/pull/3135
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `0e39289ea04d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1634/-167, 2409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80 (543 lines); hunks: -71,8 +71,11; -251,6 +254,43 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout, V41IndexGeometry, touching `V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20 (88 lines); hunks: -47,6 +47,7; -298,6 +299,8 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0 (31 lines); hunks: -48,6 +48,8; -221,3 +223,32 @@ def v41_table_widths(context_len: int, reservation_tokens:...; symbols: v41_table_widths, v41_prefill_kv_workspace_rows, touching `v41_table_widths, v41_prefill_kv_workspace_rows`; `test/runtime/test_deepseek_v41_cache.py` modified +279/-2 (281 lines); hunks: -28,6 +28,7; -1051,11 +1052,13 @@ def test_packed_config_and_recipe_capacity(verify_width,...; symbols: test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches, counting, touching `test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80 (543 lines); hunks: -71,8 +71,11; -251,6 +254,43 @@ class V41SWAQueryPlan:; symbols: V41SWAQueryPlan, V41PrefillBatch, V41PrefillLayout, V41IndexGeometry
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20 (88 lines); hunks: -47,6 +47,7; -298,6 +299,8 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0 (31 lines); hunks: -48,6 +48,8; -221,3 +223,32 @@ def v41_table_widths(context_len: int, reservation_tokens:...; symbols: v41_table_widths, v41_prefill_kv_workspace_rows
  - `test/runtime/test_deepseek_v41_cache.py` modified +279/-2 (281 lines); hunks: -28,6 +28,7; -1051,11 +1052,13 @@ def test_packed_config_and_recipe_capacity(verify_width,...; symbols: test_packed_config_and_recipe_capacity, test_gpu_quantized_joint_attention_and_reindex_reuse, test_batched_prefill_attention_matches_per_request_batches, counting
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +463/-80; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +68/-20; `python/tokenspeed/runtime/layers/attention/deepseek_v41_geometry.py` modified +31/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +279/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3149 - fix(test): pass fused_decode_groups in the V4.1 batched-prefill tests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3149
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_cache.py`; associated commits `2724f0a4e4ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-0, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1799,6 +1799,7 @@ def run(rows_budget):; -1865,6 +1866,7 @@ def run(layer):; symbols: run, touching `run`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_cache.py` modified +2/-0 (2 lines); hunks: -1799,6 +1799,7 @@ def run(rows_budget):; -1865,6 +1866,7 @@ def run(layer):; symbols: run
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -1799,6 +1799,7 @@ def run(rows_budget):
+                    fused_decode_groups=None,
@@ -1865,6 +1866,7 @@ def run(layer):
+            fused_decode_groups=None,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3139 - perf(dsv41): fuse prefill attention FP8 output, DeepGEMM front GEMMs

- Link: https://github.com/lightseekorg/tokenspeed/pull/3139
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `a12c14de44aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +962/-103, 1657 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42 (260 lines); hunks: -98,6 +98,7; -109,6 +110,7; symbols: process_weights_after_loading, prepare_weight_scales, apply_into, apply, touching `process_weights_after_loading, prepare_weight_scales, apply_into`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8 (103 lines); hunks: -291,6 +291,26 @@ class V41PrefillLayout:; -2246,6 +2266,15 @@ def supports_fused_attention(self) -> bool:; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, supports_fused_attention, touching `V41PrefillLayout, zeroed_fused_output, V41IndexGeometry`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0 (7 lines); hunks: -130,6 +130,13 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_fused_prefill, _workspace, touching `query_metadata, supports_fused_attention, supports_fused_prefill`; `test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2 (150 lines); hunks: -20,7 +20,11; -37,7 +41,7; symbols: projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout, test_fused_prefill_support_follows_the_query_group, touching `projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42 (260 lines); hunks: -98,6 +98,7; -109,6 +110,7; symbols: process_weights_after_loading, prepare_weight_scales, apply_into, apply
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8 (103 lines); hunks: -291,6 +291,26 @@ class V41PrefillLayout:; -2246,6 +2266,15 @@ def supports_fused_attention(self) -> bool:; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, supports_fused_attention
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0 (7 lines); hunks: -130,6 +130,13 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_fused_prefill, _workspace
  - `test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2 (150 lines); hunks: -20,7 +20,11; -37,7 +41,7; symbols: projection_reference, test_tp_attention_is_not_prepared_for_fused_decode, test_zeroed_fused_output_has_the_kernels_layout, test_fused_prefill_support_follows_the_query_group
  - `test/runtime/test_deepseek_v41_model.py` modified +9/-4 (13 lines); hunks: -2374,15 +2374,16 @@ def prepare_global_selection(; -2405,9 +2406,13 @@ def run():; symbols: prepare_global_selection, recording, run
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +218/-42; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +95/-8; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +7/-0
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` modified +148/-2; `test/runtime/test_deepseek_v41_model.py` modified +9/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3178 - feat(model): mask DeepSeek V4.1 control tokens

- Link: https://github.com/lightseekorg/tokenspeed/pull/3178
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `ea7353dc3a68`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +184/-5, 313 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -154,6 +154,7; -2988,10 +2989,60 @@ def _image_mask_from_spans(; symbols: _image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__, _project_logits, touching `_image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -47,6 +47,7; -494,6 +495,10 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target, touching `forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target`; `test/runtime/test_deepseek_v41_model.py` modified +108/-4 (112 lines); hunks: -387,8 +387,11 @@ def begin_indexer_stage(self):; -410,8 +413,8 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; symbols: begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype, touching `begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0 (51 lines); hunks: -154,6 +154,7; -2988,10 +2989,60 @@ def _image_mask_from_spans(; symbols: _image_mask_from_spans, _DeepseekV41LogitsProcessor, __init__, _project_logits
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0 (5 lines); hunks: -47,6 +47,7; -494,6 +495,10 @@ def forward_backbone(; symbols: forward_backbone, DeepseekV41ForCausalLMDSpark, configure_target
  - `test/runtime/test_deepseek_v41_model.py` modified +108/-4 (112 lines); hunks: -387,8 +387,11 @@ def begin_indexer_stage(self):; -410,8 +413,8 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; symbols: begin_indexer_stage, test_lm_head_checkpoint_and_logits_follow_model_dtype
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +51/-0; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +5/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +108/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3348 - fix(qsa): report unavailable native top-k

- Link: https://github.com/lightseekorg/tokenspeed/pull/3348
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; associated commits `71b987f4ef6e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +221/-5, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +20/-5 (25 lines); hunks: -6,7 +6,6; -21,15 +20,31 @@ def _load_dsv4_attention_module():; symbols: _objs_dir, _load_dsv4_attention_module, has_persistent_topk, persistent_topk_unavailable_reason, touching `_objs_dir, _load_dsv4_attention_module, has_persistent_topk`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +20/-5 (25 lines); hunks: -6,7 +6,6; -21,15 +20,31 @@ def _load_dsv4_attention_module():; symbols: _objs_dir, _load_dsv4_attention_module, has_persistent_topk, persistent_topk_unavailable_reason
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py
@@ -6,7 +6,6 @@
-import tvm_ffi
@@ -21,15 +20,31 @@ def _load_dsv4_attention_module():
+    import tvm_ffi
-def has_persistent_topk() -> bool:
+@functools.cache
+def persistent_topk_unavailable_reason() -> str | None:
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py` modified +20/-5
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/dsv4_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3161 - perf(dsv41): gather each packed Engram host row once on the BF16 path

- Link: https://github.com/lightseekorg/tokenspeed/pull/3161
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`; associated commits `eeb4224d1d55`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +105/-9, 175 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4 (9 lines); hunks: -737,11 +737,12 @@ def forward(; symbols: forward, touching `forward`; `test/runtime/test_deepseek_v41_engram.py` modified +74/-0 (74 lines); hunks: -973,6 +973,47 @@ def reduce_local(tensor, group, backend, op):; -1091,6 +1132,39 @@ def test_cuda_host_table_gather_matches_device_shard():; symbols: reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather, test_host_sharded_meta_keeps_rank_rows, touching `reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4 (9 lines); hunks: -737,11 +737,12 @@ def forward(; symbols: forward
  - `test/runtime/test_deepseek_v41_engram.py` modified +74/-0 (74 lines); hunks: -973,6 +973,47 @@ def reduce_local(tensor, group, backend, op):; -1091,6 +1132,39 @@ def test_cuda_host_table_gather_matches_device_shard():; symbols: reduce_local, test_host_table_gathers_each_packed_row_once, counting_gather, test_host_sharded_meta_keeps_rank_rows
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +5/-4
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +74/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3165 - perf(dsv41): keep shared Engram host tables in 2 MiB-page host-NUMA memory

- Link: https://github.com/lightseekorg/tokenspeed/pull/3165
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `a439df467540`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +2005/-71, 2586 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25 (317 lines); hunks: -1,3 +1,7; -33,10 +37,13; symbols: resolve_engram_host_layout, EngramHostAlloc, __post_init__, resolve_engram_host_alloc, touching `resolve_engram_host_layout, EngramHostAlloc, __post_init__`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -179,7 +179,9; -2009,6 +2011,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location, touching `__init__, get_model_config_for_expert_location`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1 (4 lines); hunks: -327,7 +327,9 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__, touching `__init__`; `test/runtime/test_deepseek_v41_engram.py` modified +812/-20 (832 lines); hunks: -24,27 +24,38; -54,6 +65,7; symbols: _mapping, _weights, reduce_local, __getitem__, touching `_mapping, _weights, reduce_local`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25 (317 lines); hunks: -1,3 +1,7; -33,10 +37,13; symbols: resolve_engram_host_layout, EngramHostAlloc, __post_init__, resolve_engram_host_alloc
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1 (10 lines); hunks: -179,7 +179,9; -2009,6 +2011,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1 (4 lines); hunks: -327,7 +327,9 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__
  - `test/runtime/test_deepseek_v41_engram.py` modified +812/-20 (832 lines); hunks: -24,27 +24,38; -54,6 +65,7; symbols: _mapping, _weights, reduce_local, __getitem__
  - `test/runtime/test_deepseek_v41_model.py` modified +39/-9 (48 lines); hunks: -579,7 +579,17 @@ def test_empty_decoder_rows_complete_hc_and_preserve_ep_par...; -664,7 +674,9 @@ def test_idle_model_calls_every_ep_layer_with_completed_empt...; symbols: test_empty_decoder_rows_complete_hc_and_preserve_ep_participation, test_idle_model_calls_every_ep_layer_with_completed_empty_state, test_cache_only_narrowing_handoff_has_no_pending_hc, test_attention_reduction_precedes_hc_join_unless_fusible
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +292/-25; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-1
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +812/-20; `test/runtime/test_deepseek_v41_model.py` modified +39/-9
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3386 - fix(dsv41): reduce prefill indexer workspace on Hopper

- Link: https://github.com/lightseekorg/tokenspeed/pull/3386
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `9b4014e76d78`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +116/-16, 239 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3 (12 lines); hunks: -299,7 +299,10 @@ def workspace_bytes(self) -> int:; -310,6 +313,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0 (7 lines); hunks: -2946,6 +2946,13 @@ def _merge_index_windows(self, windows, ratio, reindex):; symbols: _merge_index_windows, touching `_merge_index_windows`; `test/runtime/test_deepseek_v41_cache.py` modified +67/-5 (72 lines); hunks: -985,7 +985,13 @@ def test_gpu_backend_decode_capture_replay_and_above_ladder...; -1059,7 +1065,7 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored, touching `test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3 (12 lines); hunks: -299,7 +299,10 @@ def workspace_bytes(self) -> int:; -310,6 +313,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0 (7 lines); hunks: -2946,6 +2946,13 @@ def _merge_index_windows(self, windows, ratio, reindex):; symbols: _merge_index_windows
  - `test/runtime/test_deepseek_v41_cache.py` modified +67/-5 (72 lines); hunks: -985,7 +985,13 @@ def test_gpu_backend_decode_capture_replay_and_above_ladder...; -1059,7 +1065,7 @@ def test_packed_config_and_recipe_capacity(verify_width, o...; symbols: test_gpu_backend_decode_capture_replay_and_above_ladder, test_packed_config_and_recipe_capacity, scored
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +9/-3; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +7/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +67/-5
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3216 - perf(dsv41): add adaptive DSpark verification

- Link: https://github.com/lightseekorg/tokenspeed/pull/3216
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py` and 9 files; associated commits `47daf2b3addb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +6041/-147, 7140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41 (141 lines); hunks: -129,6 +129,9; -2116,9 +2119,12 @@ def forward(; symbols: forward, _forward_ffn, _ced_decoder_start, _exchange_decoder_counts, touching `forward, _forward_ffn, _ced_decoder_start`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4 (55 lines); hunks: -442,13 +442,22 @@ def write_context_kv(self, captured_hidden_states, positio...; -489,9 +498,47 @@ def forward_backbone(; symbols: write_context_kv, forward_backbone, confidence_logits, DeepseekV41ForCausalLMDSpark, touching `write_context_kv, forward_backbone, confidence_logits`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12 (38 lines); hunks: -373,7 +373,7 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; -447,7 +447,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, _decode_view, touching `__init__, _publish_cache_pool, init_cuda_graph_state`; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6 (842 lines); hunks: -32,13 +32,36; -52,6 +75,7; symbols: _VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark, __init__, touching `_VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41 (141 lines); hunks: -129,6 +129,9; -2116,9 +2119,12 @@ def forward(; symbols: forward, _forward_ffn, _ced_decoder_start, _exchange_decoder_counts
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4 (55 lines); hunks: -442,13 +442,22 @@ def write_context_kv(self, captured_hidden_states, positio...; -489,9 +498,47 @@ def forward_backbone(; symbols: write_context_kv, forward_backbone, confidence_logits, DeepseekV41ForCausalLMDSpark
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12 (38 lines); hunks: -373,7 +373,7 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; -447,7 +447,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, _decode_view
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6 (842 lines); hunks: -32,13 +32,36; -52,6 +75,7; symbols: _VerifyBudgetBuffers, _PendingVerifyFeedback, DeepseekV41DSpark, __init__
  - `test/runtime/test_deepseek_v41_dspark.py` modified +730/-9 (739 lines); hunks: -45,6 +45,7; -150,6 +151,7 @@ def forward(; symbols: forward, test_draft_forward_graph_and_context_seeding, _assert_drafts_follow_their_rows
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +100/-41; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +51/-4; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +26/-12; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +836/-6
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +730/-9; `test/runtime/test_deepseek_v41_packed_attention.py` added +300/-0; `test/runtime/test_deepseek_v41_model.py` modified +152/-1; `test/runtime/test_deepseek_v41_dp_service.py` added +74/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_packed_attention.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dp_service.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3492 - fix(dsv41): guard ordinary DP/EP layouts and add collective CI coverage

- Link: https://github.com/lightseekorg/tokenspeed/pull/3492
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `8ae01e408188`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +879/-13, 994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3 (11 lines); hunks: -47,8 +47,9; -2501,6 +2502,10 @@ def __init__(; symbols: __init__, encoder_forward, decoder_collective_counts, touching `__init__, encoder_forward, decoder_collective_counts`; `test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _GlooCommTransport, __init__, token_all_gather, token_reduce_scatter, touching `_GlooCommTransport, __init__, token_all_gather`; `test/runtime/test_deepseek_v41_model.py` modified +286/-10 (296 lines); hunks: -256,6 +256,8 @@ def __init__(self, config, mapping, quant_config, layer_inde...; -573,14 +575,27 @@ def test_decoder_layer_requires_explicit_forward_mode():; symbols: __init__, forward, test_decoder_layer_requires_explicit_forward_mode, test_empty_decoder_rows_complete_hc_and_preserve_ep_participation, touching `__init__, forward, test_decoder_layer_requires_explicit_forward_mode`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3 (11 lines); hunks: -47,8 +47,9; -2501,6 +2502,10 @@ def __init__(; symbols: __init__, encoder_forward, decoder_collective_counts
  - `test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0 (564 lines); hunks: -0,0 +1,564; symbols: _GlooCommTransport, __init__, token_all_gather, token_reduce_scatter
  - `test/runtime/test_deepseek_v41_model.py` modified +286/-10 (296 lines); hunks: -256,6 +256,8 @@ def __init__(self, config, mapping, quant_config, layer_inde...; -573,14 +575,27 @@ def test_decoder_layer_requires_explicit_forward_mode():; symbols: __init__, forward, test_decoder_layer_requires_explicit_forward_mode, test_empty_decoder_rows_complete_hc_and_preserve_ep_participation
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +8/-3
  - tests: `test/runtime/test_deepseek_v41_dp_collectives.py` added +564/-0; `test/runtime/test_deepseek_v41_model.py` modified +286/-10
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3508 - fix(dsv41): keep the native indexer on every Blackwell part

- Link: https://github.com/lightseekorg/tokenspeed/pull/3508
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_cache.py`; associated commits `328277ea1cbe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +4/-8, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines); hunks: -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):; symbols: test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture, touching `test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5 (6 lines); hunks: -97,11 +97,7; symbols: is_native_indexer_available, touching `is_native_indexer_available`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1 (2 lines); hunks: -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets...; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1 (2 lines); hunks: -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int)...; symbols: prefill_indexer_batching_supported, touching `prefill_indexer_batching_supported`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_cache.py` modified +1/-1 (2 lines); hunks: -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):; symbols: test_prefill_indexer_batching_without_cuda, test_prefill_indexer_native_architecture
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5 (6 lines); hunks: -97,11 +97,7; symbols: is_native_indexer_available
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1 (2 lines); hunks: -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets...
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1 (2 lines); hunks: -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int)...; symbols: prefill_indexer_batching_supported
- Key code excerpts:

```diff
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4204,7 +4204,7 @@ def test_prefill_indexer_batching_without_cuda(monkeypatch):
-    [(9, 0, False), (10, 0, True), (10, 3, True), (10, 7, False), (12, 0, False)],
+    [(9, 0, False), (10, 0, True), (10, 3, True), (10, 7, True), (12, 0, False)],
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -97,11 +97,7 @@
-    return (
-        platform.is_blackwell
-        and platform.arch_version.minor <= 3
-        and has_optional_package("deep_gemm")
-    )
+    return platform.is_blackwell and has_optional_package("deep_gemm")
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md
@@ -47,7 +47,7 @@ Correctness checks therefore compare selected score multisets against the
-Prefill request-history batching is enabled only for the native SM100–SM103
+Prefill request-history batching is enabled only for the native Blackwell
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py
@@ -649,7 +649,7 @@ def prefill_indexer_batching_supported(index_row_bytes: int) -> bool:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +1/-1
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +1/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3504 - perf(dsv41): exact decode indexer fast paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/3504
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `377b78287924`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +3545/-207, 4316 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14 (251 lines); hunks: -387,6 +387,13 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -460,6 +467,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, refresh_decode_metadata, touching `__init__, _publish_cache_pool, init_cuda_graph_state`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0 (70 lines); hunks: -1691,6 +1691,26 @@ def forward(; -2662,6 +2682,17 @@ def forward(; symbols: forward, _index_geometry_branch, _run_layer, touching `forward, _index_geometry_branch, _run_layer`; `test/runtime/test_deepseek_v41_cache.py` modified +732/-3 (735 lines); hunks: -255,6 +255,174 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -713,7 +881,7 @@ def test_decoder_view_keeps_compute_rows_and_selects_only_va...; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write, scatter, touching `test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write`; `test/runtime/test_deepseek_v41_model.py` modified +158/-0 (158 lines); hunks: -282,6 +282,7 @@ def __init__(self, positions, requests, view=None):; -321,6 +322,12 @@ def write_global(; symbols: __init__, query_metadata, write_global, write_decode_swa, touching `__init__, query_metadata, write_global`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14 (251 lines); hunks: -387,6 +387,13 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Con...; -460,6 +467,7 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, refresh_decode_metadata
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0 (70 lines); hunks: -1691,6 +1691,26 @@ def forward(; -2662,6 +2682,17 @@ def forward(; symbols: forward, _index_geometry_branch, _run_layer
  - `test/runtime/test_deepseek_v41_cache.py` modified +732/-3 (735 lines); hunks: -255,6 +255,174 @@ def test_rebinding_cache_pool_drops_pool_derived_state():; -713,7 +881,7 @@ def test_decoder_view_keeps_compute_rows_and_selects_only_va...; symbols: test_rebinding_cache_pool_drops_pool_derived_state, _refresh_decode, test_decode_swa_written_early_is_the_attention_write, scatter
  - `test/runtime/test_deepseek_v41_model.py` modified +158/-0 (158 lines); hunks: -282,6 +282,7 @@ def __init__(self, positions, requests, view=None):; -321,6 +322,12 @@ def write_global(; symbols: __init__, query_metadata, write_global, write_decode_swa
  - `test/runtime/test_deepseek_v41_dp_collectives.py` modified +8/-0 (8 lines); hunks: -179,6 +179,14 @@ def end_indexer_forward(self):; symbols: end_indexer_forward, begin_indexer_stage, prepare_decode_index_geometry, prepare_reindex_index_geometry
- Key code excerpts:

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
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -255,6 +255,174 @@ def test_rebinding_cache_pool_drops_pool_derived_state():
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +237/-14; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +70/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +732/-3; `test/runtime/test_deepseek_v41_model.py` modified +158/-0; `test/runtime/test_deepseek_v41_dp_collectives.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3591 - perf(graph): reduce CUDA graph memory across DeepSeek V4.1 capture buckets

- Link: https://github.com/lightseekorg/tokenspeed/pull/3591
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `d28be1af931c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +191/-30, 368 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -138,6 +138,7; -2480,6 +2481,20 @@ def leading(self, rows: int) -> V41RowState:; symbols: leading, encoder_replay_view, land_into, touching `leading, encoder_replay_view, land_into`; `test/runtime/test_deepseek_v41_model.py` modified +1/-0 (1 lines); hunks: -3597,6 +3597,7 @@ def encoder(ctx):; symbols: encoder, touching `encoder`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0 (15 lines); hunks: -138,6 +138,7; -2480,6 +2481,20 @@ def leading(self, rows: int) -> V41RowState:; symbols: leading, encoder_replay_view, land_into
  - `test/runtime/test_deepseek_v41_model.py` modified +1/-0 (1 lines); hunks: -3597,6 +3597,7 @@ def encoder(ctx):; symbols: encoder
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3969 - perf(dsv41): add opt-in BF16 head reduction for the Blackwell MQA indexer

- Link: https://github.com/lightseekorg/tokenspeed/pull/3969
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `5a719ca502e3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +66/-23, 273 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2 (3 lines); hunks: -946,8 +946,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2 (3 lines); hunks: -946,8 +946,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -946,8 +946,7 @@ def forward(
-                # The scorer chooses BF16 sparse or FP32 Full weights, so it
-                # fuses their conversion with RoPE and Q packing in one launch.
+                # The scorer fuses the head-weight conversion with RoPE and Q packing.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3892 - feat(dsv41): read Engram shards directly over NVLink within and across engines

- Link: https://github.com/lightseekorg/tokenspeed/pull/3892
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_dp_collectives.py` and 7 files; associated commits `3e41a30c5733`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +906/-299, 2122 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102 (387 lines); hunks: -37,6 +37,8; -64,19 +66,29; symbols: _is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc, __post_init__, touching `_is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19 (47 lines); hunks: -186,11 +186,11; -2036,9 +2036,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3 (4 lines); hunks: -327,9 +327,7 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__, touching `__init__`; `test/runtime/test_deepseek_v41_engram.py` modified +71/-117 (188 lines); hunks: -181,7 +181,8 @@ def _mapping(rank, tp_size, world_size):; -334,7 +335,7 @@ def reduce_local(tensor, group, backend, op):; symbols: _mapping, _weights, reduce_local, __getitem__, touching `_mapping, _weights, reduce_local`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102 (387 lines); hunks: -37,6 +37,8; -64,19 +66,29; symbols: _is_host_table_writer, resolve_engram_host_layout, EngramHostAlloc, __post_init__
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19 (47 lines); hunks: -186,11 +186,11; -2036,9 +2036,7 @@ def __init__(; symbols: __init__
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3 (4 lines); hunks: -327,9 +327,7 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: __init__
  - `test/runtime/test_deepseek_v41_engram.py` modified +71/-117 (188 lines); hunks: -181,7 +181,8 @@ def _mapping(rank, tp_size, world_size):; -334,7 +335,7 @@ def reduce_local(tensor, group, backend, op):; symbols: _mapping, _weights, reduce_local, __getitem__
  - `test/runtime/test_deepseek_v41_model.py` modified +41/-36 (77 lines); hunks: -617,8 +617,6 @@ def test_empty_decoder_rows_complete_hc_and_preserve_ep_part...; -751,7 +749,7 @@ def scatter(x, group, scattered_num_tokens):; symbols: test_empty_decoder_rows_complete_hc_and_preserve_ep_participation, scatter, test_ordinary_dp_ep_rejects_tensor_parallel_layouts, test_model_constructor_accepts_supported_parallel_layouts
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +285/-102; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-19; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-3
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +71/-117; `test/runtime/test_deepseek_v41_model.py` modified +41/-36; `test/runtime/test_deepseek_v41_dp_collectives.py` modified +1/-1
  - docs: `docs/design/deepseek-v41-context-parallelism.md` modified +4/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3599 - perf(graph): enable DeepSeek V4.1 CED prefill graph replay under attention DP

- Link: https://github.com/lightseekorg/tokenspeed/pull/3599
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_inputs.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `5bb83ea374cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1073/-318, 2152 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5 (33 lines); hunks: -102,7 +102,7; -1758,7 +1758,9 @@ def forward(; symbols: forward, _v41_hc_post_pre, decoder_rows, dp_prefill_graph_live_counts, touching `forward, _v41_hc_post_pre, decoder_rows`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0 (10 lines); hunks: -44,6 +44,7; -3153,6 +3154,15 @@ def indexer_needs_scores(self, layer_id, positions, reque...; symbols: indexer_needs_scores, prefill_graph_scope, begin_indexer_forward, touching `indexer_needs_scores, prefill_graph_scope, begin_indexer_forward`; `test/runtime/test_deepseek_v41_model.py` modified +42/-4 (46 lines); hunks: -826,7 +826,18 @@ def test_model_constructor_accepts_supported_parallel_layouts(; -1597,10 +1608,13 @@ class Layer(SimpleNamespace):; symbols: test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer, shifted, touching `test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer`; `test/runtime/test_deepseek_v41_inputs.py` modified +26/-7 (33 lines); hunks: -908,7 +908,7 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -1125,7 +1125,8 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views, touching `forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5 (33 lines); hunks: -102,7 +102,7; -1758,7 +1758,9 @@ def forward(; symbols: forward, _v41_hc_post_pre, decoder_rows, dp_prefill_graph_live_counts
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0 (10 lines); hunks: -44,6 +44,7; -3153,6 +3154,15 @@ def indexer_needs_scores(self, layer_id, positions, reque...; symbols: indexer_needs_scores, prefill_graph_scope, begin_indexer_forward
  - `test/runtime/test_deepseek_v41_model.py` modified +42/-4 (46 lines); hunks: -826,7 +826,18 @@ def test_model_constructor_accepts_supported_parallel_layouts(; -1597,10 +1608,13 @@ class Layer(SimpleNamespace):; symbols: test_model_constructor_accepts_supported_parallel_layouts, test_model_constructor_preserves_fused_ep_layout_requirement, Layer, shifted
  - `test/runtime/test_deepseek_v41_inputs.py` modified +26/-7 (33 lines); hunks: -908,7 +908,7 @@ def forward(self, ctx, input_ids, positions, **kwargs):; -1125,7 +1125,8 @@ def fake_apply(plan, x, layer, router_logits, **kwargs):; symbols: forward, fake_apply, test_execute_idle_forward_passes_empty_engram_views
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +28/-5; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +42/-4; `test/runtime/test_deepseek_v41_inputs.py` modified +26/-7
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_inputs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3642 - perf(attention): keep DeepSeek V4.1 mixed-batch outputs in FP8

- Link: https://github.com/lightseekorg/tokenspeed/pull/3642
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_fused_decode.py` and 6 files; associated commits `74347655646d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +630/-128, 1179 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29 (135 lines); hunks: -80,6 +80,7; -137,6 +138,7; symbols: warmup_output_projections, prepare_fused_decode, _q_scale_layout, _uses_fused_attention, touching `warmup_output_projections, prepare_fused_decode, _q_scale_layout`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45 (98 lines); hunks: -290,26 +290,6 @@ class V41PrefillLayout:; -2531,18 +2511,20 @@ def forward_v41(; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, forward_v41, touching `V41PrefillLayout, zeroed_fused_output, V41IndexGeometry`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -186,11 +186,14 @@ def forward_v41(; -218,6 +221,7 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`; `test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24 (301 lines); hunks: -45,7 +45,13; -169,7 +175,7 @@ def _load_decode_projections(attn, *, seed):; symbols: _load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode, touching `_load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29 (135 lines); hunks: -80,6 +80,7; -137,6 +138,7; symbols: warmup_output_projections, prepare_fused_decode, _q_scale_layout, _uses_fused_attention
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45 (98 lines); hunks: -290,26 +290,6 @@ class V41PrefillLayout:; -2531,18 +2511,20 @@ def forward_v41(; symbols: V41PrefillLayout, zeroed_fused_output, V41IndexGeometry, forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -186,11 +186,14 @@ def forward_v41(; -218,6 +221,7 @@ def forward_v41(; symbols: forward_v41
  - `test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24 (301 lines); hunks: -45,7 +45,13; -169,7 +175,7 @@ def _load_decode_projections(attn, *, seed):; symbols: _load_decode_projections, _real_backend, test_tp_attention_is_not_prepared_for_fused_decode
  - `test/runtime/test_deepseek_v41_cache.py` modified +40/-17 (57 lines); hunks: -306,10 +306,10 @@ def scatter(values, cache, slots, positions):; -2399,44 +2399,56 @@ def test_gpu_swa_prefill_cross_chunk_matches_full_and_nu...; symbols: scatter, fused_attention, attention, test_gpu_swa_prefill_cross_chunk_matches_full_and_null_is_untouched
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +106/-29; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +53/-45; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0
  - tests: `test/runtime/test_deepseek_v41_fused_decode.py` modified +277/-24; `test/runtime/test_deepseek_v41_cache.py` modified +40/-17; `test/runtime/test_deepseek_v41_model.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_fused_decode.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3872 - perf(attention): capture DeepSeek V4.1 prefill projections and KV writes

- Link: https://github.com/lightseekorg/tokenspeed/pull/3872
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `832bc8b74b72`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +1785/-313, 3076 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48 (422 lines); hunks: -43,15 +43,22; -149,6 +156,105 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillStage, __init__, decoder_swa_current, touching `V41Metadata, V41PrefillStage, __init__`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78 (396 lines); hunks: -51,16 +51,12; -149,6 +145,9; symbols: forward, query_from_projections, _write_global_kv, touching `forward, query_from_projections, _write_global_kv`; `test/runtime/test_deepseek_v41_attention.py` modified +207/-1 (208 lines); hunks: -24,6 +24,17; -42,7 +53,12; symbols: prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv, staged, touching `prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv`; `test/runtime/test_deepseek_v41_model.py` modified +92/-1 (93 lines); hunks: -34,6 +34,7; -290,7 +291,10 @@ def query_metadata(self, mode):; symbols: query_metadata, decoder_view, compress, __call__, touching `query_metadata, decoder_view, compress`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48 (422 lines); hunks: -43,15 +43,22; -149,6 +156,105 @@ class V41Metadata:; symbols: V41Metadata, V41PrefillStage, __init__, decoder_swa_current
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78 (396 lines); hunks: -51,16 +51,12; -149,6 +145,9; symbols: forward, query_from_projections, _write_global_kv
  - `test/runtime/test_deepseek_v41_attention.py` modified +207/-1 (208 lines); hunks: -24,6 +24,17; -42,7 +53,12; symbols: prepare, _staged_kv_owner, test_ratio2_prefill_replay_preserves_prefix_kv, staged
  - `test/runtime/test_deepseek_v41_model.py` modified +92/-1 (93 lines); hunks: -34,6 +34,7; -290,7 +291,10 @@ def query_metadata(self, mode):; symbols: query_metadata, decoder_view, compress, __call__
  - `test/runtime/test_deepseek_v41_cache.py` modified +29/-2 (31 lines); hunks: -184,13 +184,13 @@ def _backend(device, max_bs):; -3524,6 +3524,33 @@ def run():; symbols: _backend, _pool, run, test_index_query_preparation_follows_layer_and_scorer
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +374/-48; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +318/-78
  - tests: `test/runtime/test_deepseek_v41_attention.py` modified +207/-1; `test/runtime/test_deepseek_v41_model.py` modified +92/-1; `test/runtime/test_deepseek_v41_cache.py` modified +29/-2
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3922 - perf(v41,cache): eliminate layerwise L2 transfer, compressor, and MegaMHC serving JITs

- Link: https://github.com/lightseekorg/tokenspeed/pull/3922
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `638da8bcb593`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +530/-6, 634 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0 (201 lines); hunks: -114,6 +114,7; -772,6 +773,183 @@ def _max_forward_tokens() -> int:; symbols: _max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts, _alloc_mega_mhc_warmup_inputs, touching `_max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts`; `test/runtime/test_deepseek_v41_model.py` modified +131/-0 (131 lines); hunks: -51,6 +51,7; -5115,3 +5116,133 @@ def fuse(plan, layer, *tensors):; symbols: fuse, _TinyCompressorAndLayerWarmupModel, __init__, post_load_weights, touching `fuse, _TinyCompressorAndLayerWarmupModel, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0 (201 lines); hunks: -114,6 +114,7; -772,6 +773,183 @@ def _max_forward_tokens() -> int:; symbols: _max_forward_tokens, _warmup_compressors, _mega_mhc_warmup_counts, _alloc_mega_mhc_warmup_inputs
  - `test/runtime/test_deepseek_v41_model.py` modified +131/-0 (131 lines); hunks: -51,6 +51,7; -5115,3 +5116,133 @@ def fuse(plan, layer, *tensors):; symbols: fuse, _TinyCompressorAndLayerWarmupModel, __init__, post_load_weights
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +201/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +131/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3891 - perf(dsv41): declare layer_accesses_wait_for_load on DeepseekV41CachePool

- Link: https://github.com/lightseekorg/tokenspeed/pull/3891
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `eeb2dbc8e180`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +706/-17, 770 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -21,6 +21,7; -46,6 +47,14 @@ class DeepseekV41CachePool(CachePool):; symbols: DeepseekV41CachePool, __init__, touching `DeepseekV41CachePool, __init__`; `test/runtime/test_deepseek_v41_cache.py` modified +689/-9 (698 lines); hunks: -20,8 +20,9; -1676,25 +1677,704 @@ def test_owner_topology_and_reject_invalid_recipes():; symbols: test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker, wait_for_layer, touching `test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0 (9 lines); hunks: -21,6 +21,7; -46,6 +47,14 @@ class DeepseekV41CachePool(CachePool):; symbols: DeepseekV41CachePool, __init__
  - `test/runtime/test_deepseek_v41_cache.py` modified +689/-9 (698 lines); hunks: -20,8 +20,9; -1676,25 +1677,704 @@ def test_owner_topology_and_reject_invalid_recipes():; symbols: test_owner_topology_and_reject_invalid_recipes, test_pool_strides_owner_fences_and_no_redundant_fields, _Tracker, wait_for_layer
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/deepseek_v41.py` modified +9/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +689/-9
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3912 - feat(moe): support online EPLB for DeepSeek V4.1 and DSpark

- Link: https://github.com/lightseekorg/tokenspeed/pull/3912
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_dspark.py` and 7 files; associated commits `9304cff1ca6a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +1824/-429, 4205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23 (82 lines); hunks: -25,7 +25,7; -38,14 +38,19; symbols: __init__, warmup, _routing_inputs, _forward_routed_experts, touching `__init__, warmup, _routing_inputs`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9 (57 lines); hunks: -197,7 +197,10; -3012,6 +3015,7 @@ def __init__(; symbols: __init__, _project_logits, DeepseekV41ForCausalLM, routed_experts_weights_of_layer, touching `__init__, _project_logits, DeepseekV41ForCausalLM`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -550,6 +550,8 @@ class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, T...; symbols: DeepseekV41ForCausalLMDSpark, configure_target, touching `DeepseekV41ForCausalLMDSpark, configure_target`; `test/runtime/test_deepseek_v41_model.py` modified +157/-4 (161 lines); hunks: -425,6 +425,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -4112,12 +4113,11 @@ def test_moe_intermediate_alignment(; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model, test_checkpoint_rejects_duplicate_alias_and_shapes, touching `test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23 (82 lines); hunks: -25,7 +25,7; -38,14 +38,19; symbols: __init__, warmup, _routing_inputs, _forward_routed_experts
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9 (57 lines); hunks: -197,7 +197,10; -3012,6 +3015,7 @@ def __init__(; symbols: __init__, _project_logits, DeepseekV41ForCausalLM, routed_experts_weights_of_layer
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0 (2 lines); hunks: -550,6 +550,8 @@ class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, T...; symbols: DeepseekV41ForCausalLMDSpark, configure_target
  - `test/runtime/test_deepseek_v41_model.py` modified +157/-4 (161 lines); hunks: -425,6 +425,7 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -4112,12 +4113,11 @@ def test_moe_intermediate_alignment(; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, test_moe_intermediate_alignment, _loader_model, test_checkpoint_rejects_duplicate_alias_and_shapes
  - `test/runtime/test_deepseek_v41_dspark.py` modified +42/-6 (48 lines); hunks: -76,6 +76,7; -1121,11 +1122,9 @@ def window_slots(group_id, start_pos, request_indices):; symbols: window_slots, test_checkpoint_model_config_and_no_draft_paged_attention, dspark_checkpoint_dir, test_online_eplb_draft_choice
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +59/-23; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-9; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +2/-0; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +16/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +157/-4; `test/runtime/test_deepseek_v41_dspark.py` modified +42/-6; `test/runtime/test_deepseek_v4_config.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v4_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4081 - perf(deepseek-v41): fuse decode mHC boundaries with packed CuTe

- Link: https://github.com/lightseekorg/tokenspeed/pull/4081
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `55dd6c77925a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1708/-9, 1911 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1 (66 lines); hunks: -107,6 +107,8; -116,6 +118,7; symbols: finish, _v41_hc_post_pre, DeepseekV41DecoderLayer, touching `finish, _v41_hc_post_pre, DeepseekV41DecoderLayer`; `test/runtime/test_deepseek_v41_model.py` modified +143/-2 (145 lines); hunks: -1178,12 +1178,12 @@ def test_scale_expansion_then_tp_and_merged_sharding():; -1589,6 +1589,8 @@ class Layer(SimpleNamespace):; symbols: test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer, record_scope, touching `test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer`; `test/runtime/test_deepseek_v41_dspark.py` modified +20/-5 (25 lines); hunks: -35,6 +35,7; -63,6 +64,7; symbols: _registered_here, test_draft_forward_graph_and_context_seeding, touching `_registered_here, test_draft_forward_graph_and_context_seeding`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1 (66 lines); hunks: -107,6 +107,8; -116,6 +118,7; symbols: finish, _v41_hc_post_pre, DeepseekV41DecoderLayer
  - `test/runtime/test_deepseek_v41_model.py` modified +143/-2 (145 lines); hunks: -1178,12 +1178,12 @@ def test_scale_expansion_then_tp_and_merged_sharding():; -1589,6 +1589,8 @@ class Layer(SimpleNamespace):; symbols: test_scale_expansion_then_tp_and_merged_sharding, _complete_layer, Layer, record_scope
  - `test/runtime/test_deepseek_v41_dspark.py` modified +20/-5 (25 lines); hunks: -35,6 +35,7; -63,6 +64,7; symbols: _registered_here, test_draft_forward_graph_and_context_seeding
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-1
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +143/-2; `test/runtime/test_deepseek_v41_dspark.py` modified +20/-5
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4211 - refactor(kernel): remove the legacy dsv4 attention package

- Link: https://github.com/lightseekorg/tokenspeed/pull/4211
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`; associated commits `072033ccad79`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +809/-954, 2832 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -50,7 +50,7.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1 (2 lines); hunks: -50,7 +50,7
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -50,7 +50,7 @@
-from tokenspeed_kernel.ops.attention.dsv4._triton.dcp import normalize_dcp_partials
+from tokenspeed_kernel.ops.attention.mla._triton.dcp import normalize_dcp_partials
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4224 - perf(dsv41): keep gfx950 decode collectives on Iris

- Link: https://github.com/lightseekorg/tokenspeed/pull/4224
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`; associated commits `f1caf1f420aa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +1109/-30, 1315 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7 (220 lines); hunks: -69,7 +69,7; -762,6 +762,24 @@ def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm:...; symbols: _v41_hc_input, _decode_all_reduce_rows, _decode_requests, _max_forward_tokens, touching `_v41_hc_input, _decode_all_reduce_rows, _decode_requests`; `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11 (42 lines); hunks: -18,9 +18,13; -60,9 +64,13 @@ def dspark_greedy_workspace(; symbols: dspark_greedy_workspace, sample_dspark_block_greedy, touching `dspark_greedy_workspace, sample_dspark_block_greedy`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7 (220 lines); hunks: -69,7 +69,7; -762,6 +762,24 @@ def _v41_hc_input(x: torch.Tensor, pre: torch.Tensor, norm:...; symbols: _v41_hc_input, _decode_all_reduce_rows, _decode_requests, _max_forward_tokens
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11 (42 lines); hunks: -18,9 +18,13; -60,9 +64,13 @@ def dspark_greedy_workspace(; symbols: dspark_greedy_workspace, sample_dspark_block_greedy
- Key code excerpts:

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
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +213/-7; `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +31/-11
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4226 - perf(dsv41): size gfx950 Gluon index logits tiles by TOKENSPEED_PREFILL_INDEX_LOGITS_MB

- Link: https://github.com/lightseekorg/tokenspeed/pull/4226
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `7369f915017d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +282/-31, 552 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1 (22 lines); hunks: -302,6 +302,8 @@ def workspace_bytes(self) -> int:; -398,6 +400,18 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `test/runtime/test_deepseek_v41_cache.py` modified +21/-0 (21 lines); hunks: -4056,6 +4056,27 @@ def test_index_scratch_charges_only_the_scorers_a_role_ru...; symbols: test_index_scratch_charges_only_the_scorers_a_role_runs, test_cdna4_index_scratch_reserves_one_tiled_logits_tile, workspace, test_index_scratch_charges_candidate_scoring_only_with_reindex_layers, touching `test_index_scratch_charges_only_the_scorers_a_role_runs, test_cdna4_index_scratch_reserves_one_tiled_logits_tile, workspace`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1 (22 lines); hunks: -302,6 +302,8 @@ def workspace_bytes(self) -> int:; -398,6 +400,18 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `test/runtime/test_deepseek_v41_cache.py` modified +21/-0 (21 lines); hunks: -4056,6 +4056,27 @@ def test_index_scratch_charges_only_the_scorers_a_role_ru...; symbols: test_index_scratch_charges_only_the_scorers_a_role_runs, test_cdna4_index_scratch_reserves_one_tiled_logits_tile, workspace, test_index_scratch_charges_candidate_scoring_only_with_reindex_layers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -302,6 +302,8 @@ def workspace_bytes(self) -> int:
+            tiled_index_logit_bytes,
+            tiled_index_logits_supported,
@@ -398,6 +400,18 @@ def workspace_bytes(self) -> int:
+        # CDNA4 scores MXFP4 rows on AMD Gluon: one FP32 logits tile
+        # (TOKENSPEED_PREFILL_INDEX_LOGITS_MB) plus its block maxima, over a
+        # prefill call's rows or the whole decode batch.
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4056,6 +4056,27 @@ def test_index_scratch_charges_only_the_scorers_a_role_runs(monkeypatch):
+def test_cdna4_index_scratch_reserves_one_tiled_logits_tile(monkeypatch):
+    # CDNA4 Gluon scores 65,536 prefill rows over 512 columns in FP32 tiles of
+    # TOKENSPEED_PREFILL_INDEX_LOGITS_MB, with 8-row block maxima beside them.
+    recipe = _index_scratch_recipe(max_query_tokens=65536)
+    recipe.server_args.disaggregation_mode = "prefill"
+    def workspace(budget_mb):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +21/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +21/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4164 - feat(dsv41): gfx950 decode monokernel for DeepSeek V4.1's FFN half

- Link: https://github.com/lightseekorg/tokenspeed/pull/4164
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/deepseek_v41_config.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `test/runtime/test_deepseek_v41_dspark.py` and 23 files; associated commits `41cb971d8730`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 34 files, +5646/-117, 6166 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92 (367 lines); hunks: -199,6 +199,7; -2168,16 +2169,6 @@ def _attention(; symbols: _attention, finish, V41HCJoined, touching `_attention, finish, V41HCJoined`; `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0 (292 lines); hunks: -0,0 +1,292; symbols: DeepseekV41Monokernel, __init__, pack, joins, touching `DeepseekV41Monokernel, __init__, pack`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0 (57 lines); hunks: -2409,6 +2409,63 @@ def write_decode_swa(; symbols: write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa, touching `write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa`; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -42,6 +42,8 @@ def __init__(self, **kwargs):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92 (367 lines); hunks: -199,6 +199,7; -2168,16 +2169,6 @@ def _attention(; symbols: _attention, finish, V41HCJoined
  - `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0 (292 lines); hunks: -0,0 +1,292; symbols: DeepseekV41Monokernel, __init__, pack, joins
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0 (57 lines); hunks: -2409,6 +2409,63 @@ def write_decode_swa(; symbols: write_decode_swa, write_decode_swa_with_query, _scatter_decode_swa
  - `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0 (2 lines); hunks: -42,6 +42,8 @@ def __init__(self, **kwargs):; symbols: __init__
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` added +794/-0 (794 lines); hunks: -0,0 +1,794; symbols: up_columns, up_n, up_blocks, chain_words
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +275/-92; `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` added +292/-0; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +57/-0; `python/tokenspeed/runtime/configs/deepseek_v41_config.py` modified +2/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` added +794/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/seam.py` added +481/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_ffn_gfx950.py` added +420/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_ffn_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3924 - perf(v41,dspark): enable fixed-width sampled Markov drafting on Sonic backend

- Link: https://github.com/lightseekorg/tokenspeed/pull/3924
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `d217c14d416a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1109/-43, 1314 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0 (377 lines); hunks: -2211,3 +2211,380 @@ def test_budget_allocation_graphs_are_prepared_and_reuse...; symbols: test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic, _drafter, touching `test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic`; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7 (29 lines); hunks: -265,15 +265,30 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend, touching `bind_sampling_backend`.
- Code diff details:
  - `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0 (377 lines); hunks: -2211,3 +2211,380 @@ def test_budget_allocation_graphs_are_prepared_and_reuse...; symbols: test_budget_allocation_graphs_are_prepared_and_reused, test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, test_bind_sampling_backend_contracts_for_sonic, _drafter
  - `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7 (29 lines); hunks: -265,15 +265,30 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend
- Key code excerpts:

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
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_deepseek_v41_dspark.py` modified +377/-0
  - runtime: `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +22/-7
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3923 - perf(dsv41): enable decode PDL, fuse final mHC norm, and scatter blacklist

- Link: https://github.com/lightseekorg/tokenspeed/pull/3923
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `2d464969ca0c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +699/-24, 1999 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10 (22 lines); hunks: -58,6 +58,7; -500,18 +501,19 @@ def forward_backbone(; symbols: forward_backbone, confidence_logits, touching `forward_backbone, confidence_logits`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2 (7 lines); hunks: -3830,7 +3830,7 @@ def decoder_forward(; -4031,7 +4031,10 @@ def _project_logits(; symbols: decoder_forward, finish_forward, _project_logits, touching `decoder_forward, finish_forward, _project_logits`; `test/runtime/test_deepseek_v41_model.py` modified +34/-0 (34 lines); hunks: -573,6 +573,40 @@ def test_generation_token_blacklist_uses_global_ids_on_voca...; symbols: test_generation_token_blacklist_uses_global_ids_on_vocab_shards, test_generation_token_blacklist_scatter_matches_index_fill_across_batches, test_hc_post_rejects_unfinished_reduction, touching `test_generation_token_blacklist_uses_global_ids_on_vocab_shards, test_generation_token_blacklist_scatter_matches_index_fill_across_batches, test_hc_post_rejects_unfinished_reduction`; `test/runtime/test_deepseek_v41_dspark.py` modified +5/-1 (6 lines); hunks: -728,7 +728,10 @@ def forward():; -738,6 +741,7 @@ def forward():; symbols: forward, touching `forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10 (22 lines); hunks: -58,6 +58,7; -500,18 +501,19 @@ def forward_backbone(; symbols: forward_backbone, confidence_logits
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2 (7 lines); hunks: -3830,7 +3830,7 @@ def decoder_forward(; -4031,7 +4031,10 @@ def _project_logits(; symbols: decoder_forward, finish_forward, _project_logits
  - `test/runtime/test_deepseek_v41_model.py` modified +34/-0 (34 lines); hunks: -573,6 +573,40 @@ def test_generation_token_blacklist_uses_global_ids_on_voca...; symbols: test_generation_token_blacklist_uses_global_ids_on_vocab_shards, test_generation_token_blacklist_scatter_matches_index_fill_across_batches, test_hc_post_rejects_unfinished_reduction
  - `test/runtime/test_deepseek_v41_dspark.py` modified +5/-1 (6 lines); hunks: -728,7 +728,10 @@ def forward():; -738,6 +741,7 @@ def forward():; symbols: forward
- Key code excerpts:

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
diff -- test/runtime/test_deepseek_v41_model.py
@@ -573,6 +573,40 @@ def test_generation_token_blacklist_uses_global_ids_on_vocab_shards(rank, monkey
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +12/-10; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-2
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +34/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +5/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4268 - perf(dsv41): keep gfx950 all-reduces on Iris

- Link: https://github.com/lightseekorg/tokenspeed/pull/4268
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`; associated commits `6d5025baa21f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +389/-61, 646 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39 (200 lines); hunks: -982,64 +982,174 @@ def _all_reduce_output(; -4199,22 +4309,34 @@ def initialize_engram(self, tokenizer) -> None:; symbols: _all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities, reserve_v41_all_reduce_heap, touching `_all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2 (13 lines); hunks: -1402,9 +1402,18 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39 (200 lines); hunks: -982,64 +982,174 @@ def _all_reduce_output(; -4199,22 +4309,34 @@ def initialize_engram(self, tokenizer) -> None:; symbols: _all_reduce_output, prepare_v41_all_reduce_buffers, _v41_all_reduce_capacities, reserve_v41_all_reduce_heap
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2 (13 lines); hunks: -1402,9 +1402,18 @@ def __init__(; symbols: __init__
- Key code excerpts:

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
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +161/-39; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +11/-2
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4329 - fix(npu): correct V4.1 QCP workspace sizing and backend integration

- Link: https://github.com/lightseekorg/tokenspeed/pull/4329
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `68c37cd63186`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +106/-24, 244 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +43/-18 (61 lines); hunks: -316,42 +316,59 @@ def workspace_bytes(self) -> int:; -369,7 +386,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes, touching `workspace_bytes`; `test/runtime/test_deepseek_v41_cache.py` modified +56/-0 (56 lines); hunks: -5524,6 +5524,62 @@ def test_model_qcp_prefill_config(kvp_size):; symbols: test_model_qcp_prefill_config, test_model_qcp_workspace_shards_per_query_buffers, test_v41_rejects_attention_head_tp, touching `test_model_qcp_prefill_config, test_model_qcp_workspace_shards_per_query_buffers, test_v41_rejects_attention_head_tp`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +43/-18 (61 lines); hunks: -316,42 +316,59 @@ def workspace_bytes(self) -> int:; -369,7 +386,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
  - `test/runtime/test_deepseek_v41_cache.py` modified +56/-0 (56 lines); hunks: -5524,6 +5524,62 @@ def test_model_qcp_prefill_config(kvp_size):; symbols: test_model_qcp_prefill_config, test_model_qcp_workspace_shards_per_query_buffers, test_v41_rejects_attention_head_tp
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py
@@ -316,42 +316,59 @@ def workspace_bytes(self) -> int:
-        queries = spec.max_query_tokens
+        qcp_size = self.attn_config.qcp_size
+        total_queries = spec.max_query_tokens
+        # Under model QCP each request is zigzag-sharded independently across
+        # qcp_size ranks, so any rank holds at most ceil(L_i / qcp_size) rows
+        # per request: sum_i ceil(L_i / qcp_size) <= (T + max_bs * (N - 1)) // N,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -5524,6 +5524,62 @@ def test_model_qcp_prefill_config(kvp_size):
+def test_model_qcp_workspace_shards_per_query_buffers():
+    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
+    recipe = _recipe("cpu")
+    recipe.server_args.disaggregation_mode = "prefill"
+    spec = recipe.attn_config.component(DeepseekV41Config)
+    # Full 64-head V4.1 QCP8 prefill shape (context=270k, chunk=32768).
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +43/-18
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +56/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4353 - perf(dsv41): batch prefill indexing and run native projections on Asc…

- Link: https://github.com/lightseekorg/tokenspeed/pull/4353
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_attention.py` and 6 files; associated commits `2b8ff8dd917c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +4025/-178, 5282 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +267/-46 (313 lines); hunks: -96,6 +96,7; -195,6 +196,7; symbols: prepare_weight_scales, _uses_int16_projection, _apply_int16_projection, apply_into, touching `prepare_weight_scales, _uses_int16_projection, _apply_int16_projection`; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +102/-19 (121 lines); hunks: -68,6 +68,7; -89,7 +90,11; symbols: _allocate_host_bytes, publish_loaded, _dequant_fp8_e8m0, PeerEngramGroup, touching `_allocate_host_bytes, publish_loaded, _dequant_fp8_e8m0`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-7 (17 lines); hunks: -1524,9 +1524,9 @@ def write_compressor_tail(; -1574,9 +1574,10 @@ def compress(; symbols: write_compressor_tail, compress, _local_decode_selection, _decode_schedule, touching `write_compressor_tail, compress, _local_decode_selection`; `test/runtime/test_deepseek_v41_attention.py` modified +94/-0 (94 lines); hunks: -890,3 +890,97 @@ def gather_swa(value, group, counts):; symbols: gather_swa, test_joint_query_matches_independent_projections_after_weight_reload, test_joint_compressor_matches_separate_bf16_projections, touching `gather_swa, test_joint_query_matches_independent_projections_after_weight_reload, test_joint_compressor_matches_separate_bf16_projections`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +267/-46 (313 lines); hunks: -96,6 +96,7; -195,6 +196,7; symbols: prepare_weight_scales, _uses_int16_projection, _apply_int16_projection, apply_into
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +102/-19 (121 lines); hunks: -68,6 +68,7; -89,7 +90,11; symbols: _allocate_host_bytes, publish_loaded, _dequant_fp8_e8m0, PeerEngramGroup
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-7 (17 lines); hunks: -1524,9 +1524,9 @@ def write_compressor_tail(; -1574,9 +1574,10 @@ def compress(; symbols: write_compressor_tail, compress, _local_decode_selection, _decode_schedule
  - `test/runtime/test_deepseek_v41_attention.py` modified +94/-0 (94 lines); hunks: -890,3 +890,97 @@ def gather_swa(value, group, counts):; symbols: gather_swa, test_joint_query_matches_independent_projections_after_weight_reload, test_joint_compressor_matches_separate_bf16_projections
  - `test/runtime/test_deepseek_v41_engram.py` modified +93/-0 (93 lines); hunks: -2171,3 +2171,96 @@ def test_aligned_row_boundaries():; symbols: test_aligned_row_boundaries, test_ascend_mapped_host_engram_rows, _ascend_shared_host_table_worker, test_ascend_two_ranks_read_one_host_engram
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -96,6 +96,7 @@
+    quantize_grouped_fp8_projection_input,
@@ -195,6 +196,7 @@
+    PeerEngramGroup,
@@ -398,7 +400,56 @@ def prepare_weight_scales(self, layer: nn.Module) -> None:
+    def _uses_int16_projection(self, x, block_scale, bias, output_dtype):
+        scales = self.projection_weight_scales
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -68,6 +68,7 @@
+import mmap
@@ -89,7 +90,11 @@
-from tokenspeed_kernel.ops.embedding import host_gather
+from tokenspeed_kernel.ops.embedding import (
+    PublishedEngramShard,
+    host_gather,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -1524,9 +1524,9 @@ def write_compressor_tail(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +267/-46; `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +102/-19; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +10/-7
  - tests: `test/runtime/test_deepseek_v41_attention.py` modified +94/-0; `test/runtime/test_deepseek_v41_engram.py` modified +93/-0
  - docs: `docs/recipes/deepseek-v4-1-flash.md` modified +13/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4339 - feat(dsv41): admit attention DP over MoE TP

- Link: https://github.com/lightseekorg/tokenspeed/pull/4339
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `3c57f006f282`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +86/-28, 177 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-12 (34 lines); hunks: -47,9 +47,10; -3375,22 +3376,31 @@ def __init__(; symbols: __init__, touching `__init__`; `test/runtime/test_deepseek_v41_model.py` modified +53/-10 (63 lines); hunks: -747,9 +747,14 @@ def ffn(x, mask, total, maximum, *, ctx, comm_manager, out=...; -758,8 +763,8 @@ def ordinary_dp_model(monkeypatch):; symbols: ffn, ordinary_dp_model, test_ordinary_dp_ep_rejects_tensor_parallel_layouts, touching `ffn, ordinary_dp_model, test_ordinary_dp_ep_rejects_tensor_parallel_layouts`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-12 (34 lines); hunks: -47,9 +47,10; -3375,22 +3376,31 @@ def __init__(; symbols: __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +53/-10 (63 lines); hunks: -747,9 +747,14 @@ def ffn(x, mask, total, maximum, *, ctx, comm_manager, out=...; -758,8 +763,8 @@ def ordinary_dp_model(monkeypatch):; symbols: ffn, ordinary_dp_model, test_ordinary_dp_ep_rejects_tensor_parallel_layouts
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -47,9 +47,10 @@
-Attention and MoE TPxEP widths match, or attention/dense/MoE use TP1.
-Fused EP keeps rows local and exchanges actual counts after CED narrowing.
-Ordinary attention DP/EP requires attention/dense/MoE TP1 and eager prefill.
+Two layouts: full TP (attention TP and the MoE TPxEP group span every GPU) or
+per-GPU attention DP (attention/dense TP1, MoE split by experts or over an MoE
+TPxEP group of every GPU). Fused EP keeps rows local and exchanges actual
diff -- test/runtime/test_deepseek_v41_model.py
@@ -747,9 +747,14 @@ def ffn(x, mask, total, maximum, *, ctx, comm_manager, out=None):
-@pytest.fixture
-def ordinary_dp_model(monkeypatch):
-    """Keep real model/communication code; emulate the missing peer and kernels."""
+@pytest.fixture(params=[(1, 2), (2, 1)], ids=["moe-ep2", "moe-tp2"])
+def ordinary_dp_model(monkeypatch, request):
+    """Keep real model/communication code; emulate the missing peer and kernels.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-12
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +53/-10
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4388 - feat(dsv41): let Engram groups meet over TCP and load with runai_streamer

- Link: https://github.com/lightseekorg/tokenspeed/pull/4388
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`; associated commits `a53874896c24`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +580/-47, 750 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +7/-23 (30 lines); hunks: -77,7 +77,6; -115,6 +114,7; symbols: EngramGroup, __init__, touching `EngramGroup, __init__`; `docs/recipes/deepseek-v4-1-flash.md` modified +62/-16 (78 lines); hunks: -176,28 +176,74 @@ through CUDA FABRIC handles. All workers need access to th...; `test/runtime/test_deepseek_v41_engram.py` modified +17/-0 (17 lines); hunks: -1166,6 +1166,23 @@ def test_engram_host_table_server_arg():; symbols: test_engram_host_table_server_arg, test_engram_group_server_args_take_tcp_stores_and_runai_streamer, test_resolve_engram_host_alloc_follows_the_cli, touching `test_engram_host_table_server_arg, test_engram_group_server_args_take_tcp_stores_and_runai_streamer, test_resolve_engram_host_alloc_follows_the_cli`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +7/-23 (30 lines); hunks: -77,7 +77,6; -115,6 +114,7; symbols: EngramGroup, __init__
  - `docs/recipes/deepseek-v4-1-flash.md` modified +62/-16 (78 lines); hunks: -176,28 +176,74 @@ through CUDA FABRIC handles. All workers need access to th...
  - `test/runtime/test_deepseek_v41_engram.py` modified +17/-0 (17 lines); hunks: -1166,6 +1166,23 @@ def test_engram_host_table_server_arg():; symbols: test_engram_host_table_server_arg, test_engram_group_server_args_take_tcp_stores_and_runai_streamer, test_resolve_engram_host_alloc_follows_the_cli
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -77,7 +77,6 @@
-from pathlib import Path
@@ -115,6 +114,7 @@
+from tokenspeed.runtime.models.engram_group_store import join_engram_group
@@ -717,7 +717,10 @@ class EngramGroup:
-        store_path: A fresh directory visible to every process in this deployment.
+        store: Startup store, fresh for each launch: ``tcp://HOST:PORT`` of a
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -176,28 +176,74 @@ through CUDA FABRIC handles. All workers need access to the same IMEX channel.
-To share the tables, follow these steps:
+Choose one of the following rendezvous methods. Both methods use the same
+[table placement options](#table-placement-and-lifecycle) at instance launch.
-1. Start every instance with the same checkpoint, revision, Engram table
+### Option 1: Share via a shared file system
+Use this option when all participating hosts share a file system.
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -1166,6 +1166,23 @@ def test_engram_host_table_server_arg():
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +7/-23
  - docs: `docs/recipes/deepseek-v4-1-flash.md` modified +62/-16
  - tests: `test/runtime/test_deepseek_v41_engram.py` modified +17/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_engram.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3894 - perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording

- Link: https://github.com/lightseekorg/tokenspeed/pull/3894
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; associated commits `a6e01eda441d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 87 files, +4525/-283, 6994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +341/-50 (391 lines); hunks: -101,7 +101,14; -846,12 +853,19 @@ def _decode_requests() -> int:; symbols: _decode_requests, _max_forward_tokens, _try_warmup_mega_mhc_step, _warmup_mega_mhc, touching `_decode_requests, _max_forward_tokens, _try_warmup_mega_mhc_step`; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +75/-2 (77 lines); hunks: -25,7 +25,7; -450,6 +450,16 @@ def _routing_inputs(; symbols: _routing_inputs, _renormalize_routing_weights, mega_moe_staging_buffers, _compute_topk_output, touching `_routing_inputs, _renormalize_routing_weights, mega_moe_staging_buffers`; `test/runtime/test_deepseek_v41_model.py` modified +533/-9 (542 lines); hunks: -59,8 +59,14; -248,6 +254,19 @@ def _initialize(module):; symbols: _initialize, _DenseFFNGate, __init__, weight, touching `_initialize, _DenseFFNGate, __init__`; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -399,6 +399,7 @@ def run() -> torch.Tensor:; symbols: run, reference, touching `run, reference`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +341/-50 (391 lines); hunks: -101,7 +101,14; -846,12 +853,19 @@ def _decode_requests() -> int:; symbols: _decode_requests, _max_forward_tokens, _try_warmup_mega_mhc_step, _warmup_mega_mhc
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +75/-2 (77 lines); hunks: -25,7 +25,7; -450,6 +450,16 @@ def _routing_inputs(; symbols: _routing_inputs, _renormalize_routing_weights, mega_moe_staging_buffers, _compute_topk_output
  - `test/runtime/test_deepseek_v41_model.py` modified +533/-9 (542 lines); hunks: -59,8 +59,14; -248,6 +254,19 @@ def _initialize(module):; symbols: _initialize, _DenseFFNGate, __init__, weight
  - `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0 (1 lines); hunks: -399,6 +399,7 @@ def run() -> torch.Tensor:; symbols: run, reference
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -101,7 +101,14 @@
-from tokenspeed_kernel.ops.moe import deep_gemm, moe_topk
+from tokenspeed_kernel.ops.moe import (
+    MEGA_GATE_MIN_TOKENS,
+    MegaMoEStagingBuffers,
+    deep_gemm,
+    mega_gate_warmup_token_counts,
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -25,7 +25,7 @@
-from tokenspeed_kernel.ops.moe import EplbDispatch, moe_topk
+from tokenspeed_kernel.ops.moe import EplbDispatch, MegaMoEStagingBuffers, moe_topk
@@ -450,6 +450,16 @@ def _routing_inputs(
+    def mega_moe_staging_buffers(self, num_tokens: int) -> MegaMoEStagingBuffers | None:
+        """MegaMoE's input views for a ``num_tokens``-row forward, or None.
+        The producer that writes the FP8 codes also writes the fused shared
diff -- test/runtime/test_deepseek_v41_model.py
@@ -59,8 +59,14 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +341/-50; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +75/-2
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +533/-9; `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/ops/moe/test_triton_dsv4_router.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3863 - perf(dsv41): vectorize prefill metadata/workspace dispatch and warm MXFP8 buckets

- Link: https://github.com/lightseekorg/tokenspeed/pull/3863
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `6a8e0dbc1295`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1666/-203, 2393 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +408/-162 (570 lines); hunks: -156,6 +156,18 @@ class V41Metadata:; -236,9 +248,7 @@ def refresh(; symbols: V41Metadata, _pinned_upload_allowed, V41PrefillStage, refresh, touching `V41Metadata, _pinned_upload_allowed, V41PrefillStage`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -223,6 +223,7 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`; `test/runtime/test_deepseek_v41_cache.py` modified +660/-1 (661 lines); hunks: -19,6 +19,7; -307,7 +308,9 @@ def scatter(values, cache, slots, positions):; symbols: scatter, fused_attention, test_v41_read_range_ignores_global_groups_outside_the_layer_view, _reference_swa_plan_sort, touching `scatter, fused_attention, test_v41_read_range_ignores_global_groups_outside_the_layer_view`; `test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -3353,15 +3353,17 @@ def _capture_prefill_stage_with_pinned_allocator(_rank):; -3380,7 +3382,7 @@ def batch(rows):; symbols: _capture_prefill_stage_with_pinned_allocator, batch, touching `_capture_prefill_stage_with_pinned_allocator, batch`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +408/-162 (570 lines); hunks: -156,6 +156,18 @@ class V41Metadata:; -236,9 +248,7 @@ def refresh(; symbols: V41Metadata, _pinned_upload_allowed, V41PrefillStage, refresh
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-0 (1 lines); hunks: -223,6 +223,7 @@ def forward_v41(; symbols: forward_v41
  - `test/runtime/test_deepseek_v41_cache.py` modified +660/-1 (661 lines); hunks: -19,6 +19,7; -307,7 +308,9 @@ def scatter(values, cache, slots, positions):; symbols: scatter, fused_attention, test_v41_read_range_ignores_global_groups_outside_the_layer_view, _reference_swa_plan_sort
  - `test/runtime/test_deepseek_v41_model.py` modified +7/-5 (12 lines); hunks: -3353,15 +3353,17 @@ def _capture_prefill_stage_with_pinned_allocator(_rank):; -3380,7 +3382,7 @@ def batch(rows):; symbols: _capture_prefill_stage_with_pinned_allocator, batch
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -156,6 +156,18 @@ class V41Metadata:
+def _pinned_upload_allowed() -> bool:
+    """Whether host metadata may reach the device through pinned staging.
+    Freeing a pinned source after its asynchronous copy leaves a CUDA event
+    that the pinned allocator's background thread queries. During a breakable
+    capture that query lands in the next graph segment and invalidates it, so
+    eager breaks then upload synchronously from pageable memory. Replays and
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -223,6 +223,7 @@ def forward_v41(
+                positions_nonnegative=False,
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -19,6 +19,7 @@
+import random
@@ -307,7 +308,9 @@ def scatter(values, cache, slots, positions):
-    def fused_attention(q, cache, *args, out=None):
+    def fused_attention(q, cache, *args, positions_nonnegative, out=None):
+        # Decode positions carry negative graph padding the kernel clamps.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +408/-162; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +1/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +660/-1; `test/runtime/test_deepseek_v41_model.py` modified +7/-5
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3914 - perf(dsv41): cap indexer query chunks at 8192

- Link: https://github.com/lightseekorg/tokenspeed/pull/3914
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `80212642a3c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +135/-2, 169 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -104,6 +104,13; -2272,7 +2279,7 @@ def select_global(; symbols: _indexer_query_chunk_size, V41CompressorPlan, select_global, _prepare_decode_index, touching `_indexer_query_chunk_size, V41CompressorPlan, select_global`; `test/runtime/test_deepseek_v41_cache.py` modified +126/-0 (126 lines); hunks: -37,6 +37,7; -6487,3 +6488,128 @@ def fused(q, *args, positions_nonnegative):; symbols: fused, test_select_global_and_prepare_decode_cap_indexer_query_chunk_at_8192, spy_topk, touching `fused, test_select_global_and_prepare_decode_cap_indexer_query_chunk_at_8192, spy_topk`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +9/-2 (11 lines); hunks: -104,6 +104,13; -2272,7 +2279,7 @@ def select_global(; symbols: _indexer_query_chunk_size, V41CompressorPlan, select_global, _prepare_decode_index
  - `test/runtime/test_deepseek_v41_cache.py` modified +126/-0 (126 lines); hunks: -37,6 +37,7; -6487,3 +6488,128 @@ def fused(q, *args, positions_nonnegative):; symbols: fused, test_select_global_and_prepare_decode_cap_indexer_query_chunk_at_8192, spy_topk
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -104,6 +104,13 @@
+# Bound per-launch MQA scoring / selection rows so >8K chunks stay below
+# tensor-core power/thermal downclocking thresholds and limit scratch.
+V41_INDEXER_MAX_QUERY_CHUNK = 8192
+def _indexer_query_chunk_size(rows: int) -> int:
+    return min(V41_INDEXER_MAX_QUERY_CHUNK, max(1, rows))
@@ -2272,7 +2279,7 @@ def select_global(
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -37,6 +37,7 @@
+    V41_INDEXER_MAX_QUERY_CHUNK,
@@ -6487,3 +6488,128 @@ def fused(q, *args, positions_nonnegative):
+def test_select_global_and_prepare_decode_cap_indexer_query_chunk_at_8192(
+    monkeypatch,
+):
+    """Caps indexer query chunks at 8192 in extend and decode."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +9/-2
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +126/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3902 - perf(v41,kernel): cut per-call dispatch, plan hot projections, and expand warmups

- Link: https://github.com/lightseekorg/tokenspeed/pull/3902
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py` and 10 files; associated commits `cc70067caed2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +2415/-220, 3916 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +329/-52 (381 lines); hunks: -94,6 +94,7; -110,6 +111,7; symbols: __init__, create_weights, prepare_weight_scales, _uses_int16_projection, touching `__init__, create_weights, prepare_weight_scales`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +122/-6 (128 lines); hunks: -415,6 +415,8 @@ class V41PrefillBatch:; -2870,6 +2872,7 @@ def _prefill_batch(self, entries) -> V41PrefillBatch:; symbols: V41PrefillBatch, _prefill_batch, forward_v41, touching `V41PrefillBatch, _prefill_batch, forward_v41`; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -51,6 +51,7 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -195,6 +196,7 @@ def generate(cls, server_args, model_config, is_draft: bool)...; symbols: DeepseekV41Config, generate, touching `DeepseekV41Config, generate`; `test/runtime/test_deepseek_v41_model.py` modified +219/-0 (219 lines); hunks: -6294,3 +6294,222 @@ def test_v41_fused_router_matches_the_unfused_router(mon...; symbols: test_v41_fused_router_matches_the_unfused_router, test_ratio1_wkv_weights_proj_in_place_refresh_and_parity, test_dsv41_prefill_aux_overlap_and_capture_match_eager, touching `test_v41_fused_router_matches_the_unfused_router, test_ratio1_wkv_weights_proj_in_place_refresh_and_parity, test_dsv41_prefill_aux_overlap_and_capture_match_eager`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +329/-52 (381 lines); hunks: -94,6 +94,7; -110,6 +111,7; symbols: __init__, create_weights, prepare_weight_scales, _uses_int16_projection
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +122/-6 (128 lines); hunks: -415,6 +415,8 @@ class V41PrefillBatch:; -2870,6 +2872,7 @@ def _prefill_batch(self, entries) -> V41PrefillBatch:; symbols: V41PrefillBatch, _prefill_batch, forward_v41
  - `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +2/-0 (2 lines); hunks: -51,6 +51,7 @@ class DeepseekV41Config(SoftmaxAttnConfig):; -195,6 +196,7 @@ def generate(cls, server_args, model_config, is_draft: bool)...; symbols: DeepseekV41Config, generate
  - `test/runtime/test_deepseek_v41_model.py` modified +219/-0 (219 lines); hunks: -6294,3 +6294,222 @@ def test_v41_fused_router_matches_the_unfused_router(mon...; symbols: test_v41_fused_router_matches_the_unfused_router, test_ratio1_wkv_weights_proj_in_place_refresh_and_parity, test_dsv41_prefill_aux_overlap_and_capture_match_eager
  - `test/runtime/test_deepseek_v41_cache.py` modified +208/-0 (208 lines); hunks: -108,6 +108,7 @@ def _config(device):; -159,6 +160,7 @@ def _recipe(device):; symbols: _config, _recipe, spy_topk, test_prefill_kernel_warmup_writes_no_cache_bytes
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -94,6 +94,7 @@
+    plan_fp8_projection,
@@ -110,6 +111,7 @@
+    plan_rmsnorm_quantize_fp8_group32,
@@ -123,7 +125,7 @@
-from tokenspeed_kernel.selection import NoKernelFoundError
+from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -415,6 +415,8 @@ class V41PrefillBatch:
+    # (slots, dst_start, dst_stop) per active request with prefix slots.
+    prefix_spans: tuple[tuple[torch.Tensor, int, int], ...]
@@ -2870,6 +2872,7 @@ def _prefill_batch(self, entries) -> V41PrefillBatch:
+        prefix_spans = []
@@ -2878,6 +2881,14 @@ def _prefill_batch(self, entries) -> V41PrefillBatch:
+                if prefix_count:
diff -- python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py
@@ -51,6 +51,7 @@ class DeepseekV41Config(SoftmaxAttnConfig):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +329/-52; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +122/-6; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +2/-0; `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +65/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +219/-0; `test/runtime/test_deepseek_v41_cache.py` modified +208/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +114/-0; `test/runtime/test_deepseek_v41_fused_decode.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_fused_decode.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4442 - fix(deepseek_v41): free eager HC residuals without waiting for the HC stream

- Link: https://github.com/lightseekorg/tokenspeed/pull/4442
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `9efba775f578`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +229/-4, 261 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-4 (26 lines); hunks: -3271,6 +3271,26 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:; -3681,8 +3701,7 @@ def forward(; symbols: finish, _share_hc_residual, _v41_hc_post_pre, forward, touching `finish, _share_hc_residual, _v41_hc_post_pre`; `test/runtime/test_deepseek_v41_model.py` modified +207/-0 (207 lines); hunks: -1982,6 +1982,213 @@ def test_unused_decode_mhc_weights_skip_packing(monkeypa...; symbols: test_unused_decode_mhc_weights_skip_packing, _old_share_hc_residual, test_hc_residual_waits_for_the_aux_stream_only_under_capture, share_and_free, touching `test_unused_decode_mhc_weights_skip_packing, _old_share_hc_residual, test_hc_residual_waits_for_the_aux_stream_only_under_capture`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-4 (26 lines); hunks: -3271,6 +3271,26 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:; -3681,8 +3701,7 @@ def forward(; symbols: finish, _share_hc_residual, _v41_hc_post_pre, forward
  - `test/runtime/test_deepseek_v41_model.py` modified +207/-0 (207 lines); hunks: -1982,6 +1982,213 @@ def test_unused_decode_mhc_weights_skip_packing(monkeypa...; symbols: test_unused_decode_mhc_weights_skip_packing, _old_share_hc_residual, test_hc_residual_waits_for_the_aux_stream_only_under_capture, share_and_free
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -3271,6 +3271,26 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:
+def _share_hc_residual(residual: torch.Tensor, fork: StreamFork, enabled: bool) -> None:
+    """Let ``fork``'s coefficient branch read ``residual`` on its aux stream.
+    Eager forwards need no ``record_stream``: the caller holds ``residual``
+    until the fork's scope has closed, and the scope's exit makes the main
+    stream wait for the branch. The residual was allocated on the main stream,
+    and the caching allocator hands a freed block only to later allocations
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1982,6 +1982,213 @@ def test_unused_decode_mhc_weights_skip_packing(monkeypatch, role, numerics, dty
+def _old_share_hc_residual(residual, fork, enabled):
+    """The record every HC fork made before eager forwards stopped making it."""
+    if enabled:
+        residual.record_stream(fork.aux_stream)
+@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
+@pytest.mark.parametrize("enabled", [False, True])
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +22/-4
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +207/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4449 - feat(dsv41): turn on prefill cuda graph for AMD

- Link: https://github.com/lightseekorg/tokenspeed/pull/4449
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`; associated commits `d8b396acd7fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-6, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -30,7 +30,6 @@ server:.
- Code diff details:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1 (1 lines); hunks: -30,7 +30,6 @@ server:
- Key code excerpts:

```diff
diff -- test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml
@@ -30,7 +30,6 @@ server:
-    --disable-prefill-graph
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +0/-1
- Risk and verification: The selected diff files include tests in `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4453 - perf(dsv41): capture prefill attention projections and the CED source under attention TP on AMD

- Link: https://github.com/lightseekorg/tokenspeed/pull/4453
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`; associated commits `f3f02dddcbc8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +271/-65, 391 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +271/-65 (336 lines); hunks: -159,6 +159,7; -2169,6 +2170,16 @@ def forward(; symbols: forward, _forward_with_prefill_stage, _splits_prefill_attention, split_prefill_supported, touching `forward, _forward_with_prefill_stage, _splits_prefill_attention`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +271/-65 (336 lines); hunks: -159,6 +159,7; -2169,6 +2170,16 @@ def forward(; symbols: forward, _forward_with_prefill_stage, _splits_prefill_attention, split_prefill_supported
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -159,6 +159,7 @@
+from tokenspeed.runtime.layers.attention.backends import base as attention_base
@@ -2169,6 +2170,16 @@ def forward(
+        if decoder_view is not None and backend.prefill_stage is None:
+            return self._forward_split_prefill(
+                positions,
+                hidden_states,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +271/-65
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4407 - perf(dsv41): fuse prefill attention and MoE input preparation on Asce…

- Link: https://github.com/lightseekorg/tokenspeed/pull/4407
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_attention.py` and 8 files; associated commits `5e408f7680e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +4831/-434, 7609 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +466/-151 (617 lines); hunks: -363,12 +363,25 @@ class V41PrefillRequestPlan:; -386,6 +399,8 @@ class V41SWAQueryPlan:; symbols: V41PrefillRequestPlan, V41SWAWorkspaceRows, V41SWAQueryPlan, V41PrefillBatch, touching `V41PrefillRequestPlan, V41SWAWorkspaceRows, V41SWAQueryPlan`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +286/-50 (336 lines); hunks: -78,6 +78,7; -232,7 +233,7; symbols: __init__, _apply, _prepare_cache, prepare_prefill_table, touching `__init__, _apply, _prepare_cache`; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +61/-14 (75 lines); hunks: -464,17 +464,25 @@ def _compute_topk_output(; -498,7 +506,7 @@ def _forward_routed_experts(; symbols: _compute_topk_output, _compute_staged_topk_output, _forward_routed_experts, forward_mega_moe, touching `_compute_topk_output, _compute_staged_topk_output, _forward_routed_experts`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0 (3 lines); hunks: -189,7 +189,10 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +466/-151 (617 lines); hunks: -363,12 +363,25 @@ class V41PrefillRequestPlan:; -386,6 +399,8 @@ class V41SWAQueryPlan:; symbols: V41PrefillRequestPlan, V41SWAWorkspaceRows, V41SWAQueryPlan, V41PrefillBatch
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +286/-50 (336 lines); hunks: -78,6 +78,7; -232,7 +233,7; symbols: __init__, _apply, _prepare_cache, prepare_prefill_table
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +61/-14 (75 lines); hunks: -464,17 +464,25 @@ def _compute_topk_output(; -498,7 +506,7 @@ def _forward_routed_experts(; symbols: _compute_topk_output, _compute_staged_topk_output, _forward_routed_experts, forward_mega_moe
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0 (3 lines); hunks: -189,7 +189,10 @@ def forward_v41(; symbols: forward_v41
  - `test/runtime/test_deepseek_v41_cache.py` modified +324/-5 (329 lines); hunks: -196,6 +196,7 @@ def _pool(recipe, device, *, enable_memory_saver=False):; -694,6 +695,201 @@ def test_replay_span_truncates_swa_prefix_and_validates_le...; symbols: _pool, test_replay_span_truncates_swa_prefix_and_validates_lengths, test_batched_prefill_swa_indices_respect_each_requests_visible_prefix, test_prefill_swa_workspace_rows_survive_weight_release
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -363,12 +363,25 @@ class V41PrefillRequestPlan:
-    swa_indices: torch.Tensor
+    # Sharded and free query windows need a request-local map. Unsharded
+    # scheduler spans build their map directly in batch workspace coordinates.
+    swa_indices: torch.Tensor | None
+class V41SWAWorkspaceRows(NamedTuple):
+    """SWA-segment-relative addresses shared by layers with the same request group."""
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -78,6 +78,7 @@
+    has_canonical_fused_prefill,
@@ -232,7 +233,7 @@
-from tokenspeed.runtime.utils.env import global_server_args_dict
+from tokenspeed.runtime.utils.env import envs, global_server_args_dict
@@ -701,11 +702,13 @@ def __init__(self, config, compress_ratio: int):
+        self.register_buffer("prefill_cos_sin_cache", None, persistent=False)
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -464,17 +464,25 @@ def _compute_topk_output(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +466/-151; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +286/-50; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +61/-14; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +324/-5; `test/runtime/test_deepseek_v41_attention.py` modified +12/-0; `test/runtime/test_deepseek_v41_model.py` modified +5/-0; `test/runtime/test_deepseek_v41_dspark.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v41_dspark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4467 - perf(dsv41): fuse prefill metadata and planar SWA writes on Ascend 950

- Link: https://github.com/lightseekorg/tokenspeed/pull/4467
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_cache.py` and 6 files; associated commits `61706c25de7f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +3461/-417, 5149 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +166/-84 (250 lines); hunks: -380,6 +380,8 @@ class V41SWAWorkspaceRows(NamedTuple):; -437,6 +439,8 @@ class V41PrefillBatch:; symbols: V41SWAWorkspaceRows, V41PrefillBatch, copy_swa_rows, _upload_int64, touching `V41SWAWorkspaceRows, V41PrefillBatch, copy_swa_rows`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +126/-39 (165 lines); hunks: -315,6 +315,7 @@ def __init__(self, quant_config: Mxfp8Config):; -412,9 +413,19 @@ def prepare_weight_scales(self, layer: nn.Module) -> None:; symbols: __init__, prepare_weight_scales, prepare_joint_query, touching `__init__, prepare_weight_scales, prepare_joint_query`; `test/runtime/test_deepseek_v41_cache.py` modified +79/-47 (126 lines); hunks: -21,14 +21,17; -860,6 +863,8 @@ def _check_cuda_workspace_release():; symbols: _check_cuda_workspace_release, _assert_global_page_contents, _wait_for_host_release, _hold_load_stream, touching `_check_cuda_workspace_release, _assert_global_page_contents, _wait_for_host_release`; `test/runtime/test_deepseek_v41_attention.py` modified +48/-0 (48 lines); hunks: -892,6 +892,46 @@ def gather_swa(value, group, counts):; -922,9 +962,12 @@ def test_joint_query_matches_independent_projections_after_...; symbols: gather_swa, test_standalone_query_refreshes_scales_without_a_joint_projection, test_joint_query_matches_independent_projections_after_weight_reload, touching `gather_swa, test_standalone_query_refreshes_scales_without_a_joint_projection, test_joint_query_matches_independent_projections_after_weight_reload`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +166/-84 (250 lines); hunks: -380,6 +380,8 @@ class V41SWAWorkspaceRows(NamedTuple):; -437,6 +439,8 @@ class V41PrefillBatch:; symbols: V41SWAWorkspaceRows, V41PrefillBatch, copy_swa_rows, _upload_int64
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +126/-39 (165 lines); hunks: -315,6 +315,7 @@ def __init__(self, quant_config: Mxfp8Config):; -412,9 +413,19 @@ def prepare_weight_scales(self, layer: nn.Module) -> None:; symbols: __init__, prepare_weight_scales, prepare_joint_query
  - `test/runtime/test_deepseek_v41_cache.py` modified +79/-47 (126 lines); hunks: -21,14 +21,17; -860,6 +863,8 @@ def _check_cuda_workspace_release():; symbols: _check_cuda_workspace_release, _assert_global_page_contents, _wait_for_host_release, _hold_load_stream
  - `test/runtime/test_deepseek_v41_attention.py` modified +48/-0 (48 lines); hunks: -892,6 +892,46 @@ def gather_swa(value, group, counts):; -922,9 +962,12 @@ def test_joint_query_matches_independent_projections_after_...; symbols: gather_swa, test_standalone_query_refreshes_scales_without_a_joint_projection, test_joint_query_matches_independent_projections_after_weight_reload
  - `test/runtime/test_deepseek_v41_model.py` modified +39/-1 (40 lines); hunks: -510,6 +510,44 @@ def test_lm_head_checkpoint_and_logits_follow_model_dtype(; -2067,8 +2105,8 @@ def __call__(; symbols: test_lm_head_checkpoint_and_logits_follow_model_dtype, test_ascend_lm_head_retains_fp32_logit_difference, test_generation_token_blacklist_precedes_argmax, __call__
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -380,6 +380,8 @@ class V41SWAWorkspaceRows(NamedTuple):
+    rope_positions: torch.Tensor | None
+    history_spans: dict[int, torch.Tensor]
@@ -437,6 +439,8 @@ class V41PrefillBatch:
+    rope_positions: torch.Tensor | None = None
@@ -928,11 +932,14 @@ def _upload_int64(self, values: list[int]) -> torch.Tensor:
-        if torch.device(self.device).type != "cuda" or not _pinned_upload_allowed():
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -315,6 +315,7 @@ def __init__(self, quant_config: Mxfp8Config):
+        self.mn_major_query_scales = False
@@ -412,9 +413,19 @@ def prepare_weight_scales(self, layer: nn.Module) -> None:
+            if (
+                self.mn_major_query_scales
+                and prepared is not None
+                and prepared.dtype == torch.int16
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -21,14 +21,17 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +166/-84; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +126/-39
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +79/-47; `test/runtime/test_deepseek_v41_attention.py` modified +48/-0; `test/runtime/test_deepseek_v41_model.py` modified +39/-1
  - docs: `docs/recipes/deepseek-v4-1-flash.md` modified +6/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_attention.py`, `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4455 - perf(dsv41): run the gfx950 MXFP8 decode GEMM on the scaled FP8 MFMA

- Link: https://github.com/lightseekorg/tokenspeed/pull/4455
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py`; associated commits `d7e58061b61b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +285/-251, 902 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +96/-78 (174 lines); hunks: -20,9 +20,9; -33,7 +33,7; symbols: SharedOps, _mfma_layout, _exp2, _dot, touching `SharedOps, _mfma_layout, _exp2`.
- Code diff details:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +96/-78 (174 lines); hunks: -20,9 +20,9; -33,7 +33,7; symbols: SharedOps, _mfma_layout, _exp2, _dot
- Key code excerpts:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py
@@ -20,9 +20,9 @@
-decode GEMM ``gluon_mm_mxfp8_decode_gfx950``: each 32-value group is one
-BF16 MFMA of the exactly widened E4M3 codes from zero, its two power-of-two
-scales multiply the partial exactly, and the partials add in K order.
+decode GEMM ``gluon_mm_mxfp8_decode_gfx950``: each 128-value K chunk is one
+scaled FP8 MFMA (``16 x 16 x 128``, its E8M0 scales applied in hardware),
+chained from zero in K order; values past K are zero codes at scale 1.
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +96/-78
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4275 - perf(dsv41): gfx950 full decode monokernel

- Link: https://github.com/lightseekorg/tokenspeed/pull/4275
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` and 28 files; associated commits `bcf59f839192`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +8813/-483, 11073 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +409/-15 (424 lines); hunks: -22,7 +22,7; -41,9 +41,13; symbols: __init__, pack, enters, fronts, touching `__init__, pack, enters`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +303/-36 (339 lines); hunks: -2267,6 +2267,17 @@ def _q_scale_layout(; -3646,6 +3657,10 @@ class V41HCJoined:; symbols: _q_scale_layout, indexer_reads_fp8, _uses_fused_attention, V41HCJoined, touching `_q_scale_layout, indexer_reads_fp8, _uses_fused_attention`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +233/-0 (233 lines); hunks: -51,6 +51,10; -2482,6 +2486,165 @@ def prepare_global_selection(; symbols: prepare_global_selection, fused_index_selection, fused_compressor_write, _candidate_blocks, touching `prepare_global_selection, fused_index_selection, fused_compressor_write`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/gluon.py` modified +965/-9 (974 lines); hunks: -34,6 +34,8; -43,9 +45,21; symbols: _Weights, _IndexSelectionShape, _require, _pack, touching `_Weights, _IndexSelectionShape, _require`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +409/-15 (424 lines); hunks: -22,7 +22,7; -41,9 +41,13; symbols: __init__, pack, enters, fronts
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +303/-36 (339 lines); hunks: -2267,6 +2267,17 @@ def _q_scale_layout(; -3646,6 +3657,10 @@ class V41HCJoined:; symbols: _q_scale_layout, indexer_reads_fp8, _uses_fused_attention, V41HCJoined
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +233/-0 (233 lines); hunks: -51,6 +51,10; -2482,6 +2486,165 @@ def prepare_global_selection(; symbols: prepare_global_selection, fused_index_selection, fused_compressor_write, _candidate_blocks
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/gluon.py` modified +965/-9 (974 lines); hunks: -34,6 +34,8; -43,9 +45,21; symbols: _Weights, _IndexSelectionShape, _require, _pack
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py` added +947/-0 (947 lines); hunks: -0,0 +1,947; symbols: splits, chunks, regions, stages
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_monokernel.py
@@ -22,7 +22,7 @@
-12 token rows runs its FFN half as one persistent launch a TP rank
+24 token rows runs its FFN half as one persistent launch a TP rank
@@ -41,9 +41,13 @@
+    CompressorWrite,
+    IndexSelection,
+    deepseek_v41_front_compile,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2267,6 +2267,17 @@ def _q_scale_layout(
+    @property
+    def indexer_reads_fp8(self) -> bool:
+        """Whether the indexer projects its query from the q latent's codes.
+        Whether the indexer, if any, projects its query from the q
+        latent's group-32 E4M3 codes.
+        """
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -51,6 +51,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +409/-15; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +303/-36; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +233/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/gluon.py` modified +965/-9; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py` added +947/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` modified +706/-34
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py` added +759/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4474 - perf(dsv41): split the long-context prefill indexer over TP ranks on AMD

- Link: https://github.com/lightseekorg/tokenspeed/pull/4474
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/design/deepseek-v41-context-parallelism.md`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `2f6a7a863702`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +50/-23, 157 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-3 (8 lines); hunks: -101,8 +101,8; -1811,6 +1811,8 @@ def plan_indexer_queries(; symbols: plan_indexer_queries, touching `plan_indexer_queries`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-1 (1 lines); hunks: -2417,7 +2417,6 @@ def split_prefill_supported(self, backend: attention_base....; symbols: split_prefill_supported, touching `split_prefill_supported`; `test/runtime/test_deepseek_v41_cache.py` modified +24/-15 (39 lines); hunks: -4894,23 +4894,26 @@ def forward(early):; -4919,11 +4922,17 @@ def test_indexer_projection_plan_preserves_execution_bou...; symbols: forward, test_indexer_projection_plan_preserves_execution_boundaries, touching `forward, test_indexer_projection_plan_preserves_execution_boundaries`; `docs/design/deepseek-v41-context-parallelism.md` modified +5/-4 (9 lines); hunks: -103,10 +103,11 @@ For TP8, enable either or both operator-level QCP paths with:.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-3 (8 lines); hunks: -101,8 +101,8; -1811,6 +1811,8 @@ def plan_indexer_queries(; symbols: plan_indexer_queries
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-1 (1 lines); hunks: -2417,7 +2417,6 @@ def split_prefill_supported(self, backend: attention_base....; symbols: split_prefill_supported
  - `test/runtime/test_deepseek_v41_cache.py` modified +24/-15 (39 lines); hunks: -4894,23 +4894,26 @@ def forward(early):; -4919,11 +4922,17 @@ def test_indexer_projection_plan_preserves_execution_bou...; symbols: forward, test_indexer_projection_plan_preserves_execution_boundaries
  - `docs/design/deepseek-v41-context-parallelism.md` modified +5/-4 (9 lines); hunks: -103,10 +103,11 @@ For TP8, enable either or both operator-level QCP paths with:
  - `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +1/-0 (1 lines); hunks: -29,6 +29,7 @@ server:
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -101,8 +101,8 @@
-# Initial long-prefill thresholds; tune with query count and visible history.
-_INDEXER_PARTITION_MIN_QUERIES = 4096
+# Initial long-prefill history threshold; the query-row minimum comes from
+# dsv41.index_query_split_min_rows.
@@ -1811,6 +1811,8 @@ def plan_indexer_queries(
+        from tokenspeed_kernel.ops.attention import dsv41
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2417,7 +2417,6 @@ def split_prefill_supported(self, backend: attention_base.AttentionBackend) -> b
-            and len(backend.spec.indexer_query_group) == 1
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4894,23 +4894,26 @@ def forward(early):
-    "mode,layer,total,history,head_group,expected",
+    "mode,layer,total,history,head_group,cdna4,expected",
-        (ForwardMode.EXTEND, 2, 8192, 65536, None, True),
-        (ForwardMode.EXTEND, 8, 8192, 65536, None, True),
-        (ForwardMode.EXTEND, 14, 8192, 65536, None, True),
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +5/-3; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +0/-1
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +24/-15; `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml` modified +1/-0
  - docs: `docs/design/deepseek-v41-context-parallelism.md` modified +5/-4
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/ci/eval/deepseek-v4.1-flash-dspark-evalscope-gsm8k-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4528 - perf(dsv41): fuse Ascend decode and reuse selected KV across queries

- Link: https://github.com/lightseekorg/tokenspeed/pull/4528
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` and 14 files; associated commits `5a66f81a290e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +4598/-615, 7642 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +165/-113 (278 lines); hunks: -96,6 +96,7; -216,7 +217,7; symbols: __init__, prepare_weight_scales, _refresh_output_projection_scales, touching `__init__, prepare_weight_scales, _refresh_output_projection_scales`; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +70/-34 (104 lines); hunks: -22,10 +22,17; -85,6 +92,27 @@ def _random_expert_ids(; symbols: _random_expert_ids, V41GateRows, routing, DeepseekV4MoEGate, touching `_random_expert_ids, V41GateRows, routing`; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +76/-26 (102 lines); hunks: -86,7 +86,6; -165,6 +164,7 @@ class V41Metadata:; symbols: V41Metadata, _pinned_upload_allowed, __init__, _publish_cache_pool, touching `V41Metadata, _pinned_upload_allowed, __init__`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +35/-14 (49 lines); hunks: -59,6 +59,7; -133,6 +134,11 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_canonical_fused_decode, supports_fused_prefill, touching `query_metadata, supports_fused_attention, supports_canonical_fused_decode`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +165/-113 (278 lines); hunks: -96,6 +96,7; -216,7 +217,7; symbols: __init__, prepare_weight_scales, _refresh_output_projection_scales
  - `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +70/-34 (104 lines); hunks: -22,10 +22,17; -85,6 +92,27 @@ def _random_expert_ids(; symbols: _random_expert_ids, V41GateRows, routing, DeepseekV4MoEGate
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +76/-26 (102 lines); hunks: -86,7 +86,6; -165,6 +164,7 @@ class V41Metadata:; symbols: V41Metadata, _pinned_upload_allowed, __init__, _publish_cache_pool
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +35/-14 (49 lines); hunks: -59,6 +59,7; -133,6 +134,11 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_canonical_fused_decode, supports_fused_prefill
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-8 (23 lines); hunks: -47,7 +47,6; -301,6 +300,7 @@ def workspace_bytes(self) -> int:; symbols: workspace_bytes
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -96,6 +96,7 @@
+    plan_grouped_fp8_output_projection,
@@ -216,7 +217,7 @@
-from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE
+from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE, V41GateRows
@@ -315,7 +316,6 @@ def __init__(self, quant_config: Mxfp8Config):
-        self.mn_major_query_scales = False
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -22,10 +22,17 @@
+from dataclasses import dataclass
-from tokenspeed_kernel.ops.moe import EplbDispatch, MegaMoEStagingBuffers, moe_topk
+from tokenspeed_kernel.ops.moe import (
+    EplbDispatch,
+    ExpertDispatch,
+    MaskedGateRouting,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -86,7 +86,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +165/-113; `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +70/-34; `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +76/-26; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +35/-14; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/deepseek_v41.py` modified +15/-8; `python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py` modified +11/-0
  - tests: `test/runtime/test_deepseek_v41_cache.py` modified +209/-17; `test/runtime/test_deepseek_v41_attention.py` modified +82/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4521 - perf(dsv41): fuse the gfx950 prefill mHC boundary into one pass over the residual

- Link: https://github.com/lightseekorg/tokenspeed/pull/4521
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `55e6e23317ab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +1583/-12, 1782 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-5 (70 lines); hunks: -120,6 +120,7; -3804,6 +3805,20 @@ def _v41_hc_post_pre(; symbols: _v41_hc_post_pre, _refresh, DeepseekV41DecoderLayer, __init__, touching `_v41_hc_post_pre, _refresh, DeepseekV41DecoderLayer`; `test/runtime/test_deepseek_v41_model.py` modified +4/-0 (4 lines); hunks: -1768,6 +1768,8 @@ class Layer(SimpleNamespace):; -2140,6 +2142,8 @@ class Layer(SimpleNamespace):; symbols: Layer, touching `Layer`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-5 (70 lines); hunks: -120,6 +120,7; -3804,6 +3805,20 @@ def _v41_hc_post_pre(; symbols: _v41_hc_post_pre, _refresh, DeepseekV41DecoderLayer, __init__
  - `test/runtime/test_deepseek_v41_model.py` modified +4/-0 (4 lines); hunks: -1768,6 +1768,8 @@ class Layer(SimpleNamespace):; -2140,6 +2142,8 @@ class Layer(SimpleNamespace):; symbols: Layer
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -120,6 +120,7 @@
+    prepare_mhc_shifted_weight,
@@ -3804,6 +3805,20 @@ def _v41_hc_post_pre(
+def _refresh(
+    current: torch.Tensor | None, prepared: torch.Tensor | None
+) -> torch.Tensor | None:
+    """Refresh a prepared mixer buffer, or return the first one.
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1768,6 +1768,8 @@ class Layer(SimpleNamespace):
+        hc_attn_shifted_weight=None,
+        hc_ffn_shifted_weight=None,
@@ -2140,6 +2142,8 @@ class Layer(SimpleNamespace):
+            hc_attn_shifted_weight=None,
+            hc_ffn_shifted_weight=None,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41.py` modified +65/-5
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4530 - perf(dsv41): run C5-C8 decode steps through the gfx950 monokernel

- Link: https://github.com/lightseekorg/tokenspeed/pull/4530
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` and 10 files; associated commits `54720f2f25f9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +527/-177, 1129 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +23/-13 (36 lines); hunks: -22,7 +22,7; -101,14 +101,16 @@ def __init__(self, model, mapping, tokens_per_request: int...; symbols: __init__, front_mixes, engram_joins, joins, touching `__init__, front_mixes, engram_joins`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -4266,7 +4266,7 @@ def entry():; -5158,7 +5158,7 @@ def _run_layer(; symbols: entry, _run_layer, touching `entry, _run_layer`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` modified +386/-81 (467 lines); hunks: -32,13 +32,23; -77,6 +87,17; symbols: up_columns, up_blocks, expert_down, chain_words, touching `up_columns, up_blocks, expert_down`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +43/-35 (78 lines); hunks: -400,13 +400,15 @@ def sha_stage(mb, task, INTER: gl.constexpr, STAGE: gl.con...; -415,40 +417,46 @@ def sha_stage(mb, task, INTER: gl.constexpr, STAGE: gl.con...; symbols: sha_stage, touching `sha_stage`.
- Code diff details:
  - `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +23/-13 (36 lines); hunks: -22,7 +22,7; -101,14 +101,16 @@ def __init__(self, model, mapping, tokens_per_request: int...; symbols: __init__, front_mixes, engram_joins, joins
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-2 (4 lines); hunks: -4266,7 +4266,7 @@ def entry():; -5158,7 +5158,7 @@ def _run_layer(; symbols: entry, _run_layer
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` modified +386/-81 (467 lines); hunks: -32,13 +32,23; -77,6 +87,17; symbols: up_columns, up_blocks, expert_down, chain_words
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +43/-35 (78 lines); hunks: -400,13 +400,15 @@ def sha_stage(mb, task, INTER: gl.constexpr, STAGE: gl.con...; -415,40 +417,46 @@ def sha_stage(mb, task, INTER: gl.constexpr, STAGE: gl.con...; symbols: sha_stage
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` modified +40/-23 (63 lines); hunks: -71,6 +71,8; -93,6 +95,7; symbols: ffn_plan, bases, gluon_deepseek_v41_ffn_gfx950, front_plan
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_monokernel.py
@@ -22,7 +22,7 @@
-24 token rows runs its FFN half as one persistent launch a TP rank
+48 token rows (32 at TP2) runs its FFN half as one persistent launch a TP rank
@@ -101,14 +101,16 @@ def __init__(self, model, mapping, tokens_per_request: int) -> None:
-        # Up to 4 requests' DSpark verify blocks: past 24 rows the launch's
-        # down projection (a weight stream a row's pick) falls behind the
-        # regular path's sorted MoE, which streams each expert once.
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -4266,7 +4266,7 @@ def entry():
-            if self.monokernel.engram_joins(self.layer_id):
+            if self.monokernel.engram_joins(self.layer_id, x2.shape[0]):
@@ -5158,7 +5158,7 @@ def _run_layer(
-            and self.monokernel.engram_joins(layer.layer_id)
+            and self.monokernel.engram_joins(layer.layer_id, hidden.shape[0])
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py
@@ -32,13 +32,23 @@
-* down, ``rows x (H / N)`` tasks: ``N`` output columns of row ``r``
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +23/-13; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +2/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py` modified +386/-81; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/shared.py` modified +43/-35; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` modified +40/-23; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/deepseek_v41/monokernel/__init__.py` modified +10/-5
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/experts.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4535 - perf(dsv41): optimize gfx950 decode selected attention

- Link: https://github.com/lightseekorg/tokenspeed/pull/4535
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py`; associated commits `bca876bc4f71`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +811/-612, 1805 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` modified +134/-16 (150 lines); hunks: -38,10 +38,9; -138,6 +137,129 @@ def _mfma(num_warps):; symbols: _mfma, _tile_slots, _load_swa_rows, _dequant_swa_rows, touching `_mfma, _tile_slots, _load_swa_rows`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py` modified +3/-3 (6 lines); hunks: -164,6 +164,6 @@ def test_attention_core_matches_regular_kernels(rows, world,...; symbols: test_attention_core_matches_regular_kernels, touching `test_attention_core_matches_regular_kernels`.
- Code diff details:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` modified +134/-16 (150 lines); hunks: -38,10 +38,9; -138,6 +137,129 @@ def _mfma(num_warps):; symbols: _mfma, _tile_slots, _load_swa_rows, _dequant_swa_rows
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py` modified +3/-3 (6 lines); hunks: -164,6 +164,6 @@ def test_attention_core_matches_regular_kernels(rows, world,...; symbols: test_attention_core_matches_regular_kernels
- Key code excerpts:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py
@@ -38,10 +38,9 @@
-splits. Where the regular kernel also splits a row into one tile a split
-(up to 24 rows), the output is bit for bit the regular one; past that it
-matches within the selected attention test's tolerance (the splits and the
-sums' order differ).
+splits. The output matches the regular one within the selected attention
+test's tolerance (the regular kernel stores BF16 split partials, and the
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py
@@ -164,6 +164,6 @@ def test_attention_core_matches_regular_kernels(rows, world, glb_w):
-    # The tiles' states merge in another order than the regular splits past
-    # one tile a split.
-    torch.testing.assert_close(got.float(), want.float(), rtol=0.008, atol=0.004)
+    # The tiles' states merge in another order than the regular splits, and
+    # the regular splits' partials are BF16.
+    torch.testing.assert_close(got.float(), want.float(), rtol=0.008, atol=0.008)
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` modified +134/-16
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4538 - perf(dsv41): rotate the query and output inside the gfx950 prefill attention

- Link: https://github.com/lightseekorg/tokenspeed/pull/4538
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `b6000c3b2aea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +444/-9, 701 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-5 (43 lines); hunks: -3676,11 +3676,15 @@ def forward_v41(; -3710,11 +3714,21 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +17/-1 (18 lines); hunks: -2696,6 +2696,7 @@ def _out_rope_cache(self, q):; -3193,6 +3194,15 @@ def _attention(; symbols: _out_rope_cache, _attention, touching `_out_rope_cache, _attention`; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -190,9 +190,13 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`; `test/runtime/test_deepseek_v41_model.py` modified +5/-0 (5 lines); hunks: -51,6 +51,7; -389,10 +390,14 @@ def forward_v41(; symbols: forward_v41, touching `forward_v41`.
- Code diff details:
  - `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-5 (43 lines); hunks: -3676,11 +3676,15 @@ def forward_v41(; -3710,11 +3714,21 @@ def forward_v41(; symbols: forward_v41
  - `python/tokenspeed/runtime/models/deepseek_v41.py` modified +17/-1 (18 lines); hunks: -2696,6 +2696,7 @@ def _out_rope_cache(self, q):; -3193,6 +3194,15 @@ def _attention(; symbols: _out_rope_cache, _attention
  - `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -190,9 +190,13 @@ def forward_v41(; symbols: forward_v41
  - `test/runtime/test_deepseek_v41_model.py` modified +5/-0 (5 lines); hunks: -51,6 +51,7; -389,10 +390,14 @@ def forward_v41(; symbols: forward_v41
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -3676,11 +3676,15 @@ def forward_v41(
+        query_rope_cache: torch.Tensor | None = None,
+        With query_rope_cache (pure prefill without a model query shard), q is
+        not yet rotated: its RoPE tail is rotated with that table, inside the
+        attention kernel where one serves it and otherwise in place.
@@ -3710,11 +3714,21 @@ def forward_v41(
+        if query_rope_cache is not None and (
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2696,6 +2696,7 @@ def _out_rope_cache(self, q):
+            self.rotary_emb._prepare_cache(q.device)
@@ -3193,6 +3194,15 @@ def _attention(
+            # Where the attention rotates its output back, pure prefill also
+            # hands it the query unrotated: the kernel rotates both.
+            defer_query_rope = (
+                not fused_output
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -190,9 +190,13 @@ def forward_v41(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +38/-5; `python/tokenspeed/runtime/models/deepseek_v41.py` modified +17/-1; `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0
  - tests: `test/runtime/test_deepseek_v41_model.py` modified +5/-0
- Risk and verification: The selected diff files include tests in `test/runtime/test_deepseek_v41_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4590 - test(dsv41): deflake the Engram graph captures and the HC-fork control

- Link: https://github.com/lightseekorg/tokenspeed/pull/4590
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `7b1f26a8c4ce`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +32/-15, 167 patch lines available.

- `test/runtime/test_deepseek_v41_model.py` modified +16/-9 (25 lines); hunks: -41,7 +41,11; -1852,7 +1856,7 @@ def record_scope(*, enable, overlap):; symbols: record_scope, share_and_free, run, assert_rows
- `test/runtime/test_deepseek_v41_engram.py` modified +16/-6 (22 lines); hunks: -185,6 +185,16 @@ def _mapping(rank, tp_size, world_size):; -555,7 +565,7 @@ def test_cuda_lookup_hash_and_graph_replay():; symbols: _mapping, _graph_capture, _weights, test_cuda_lookup_hash_and_graph_replay

```diff
diff -- test/runtime/test_deepseek_v41_model.py
@@ -41,7 +41,11 @@
-from test.runtime.test_deepseek_v41_engram import _mapping, _Tokenizer
+from test.runtime.test_deepseek_v41_engram import (
+    _graph_capture,
+    _mapping,
+    _Tokenizer,
+)
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -185,6 +185,16 @@ def _mapping(rank, tp_size, world_size):
+@contextlib.contextmanager
+def _graph_capture(
+    graph: torch.cuda.CUDAGraph, stream: torch.cuda.Stream | None = None
+):
+    """Collect first, so no finalizer (cudaHostUnregister) runs mid-capture."""
+    gc.collect()
```

### PR #4534 - perf(dsv41): optimize gfx950 decode indexer scoring and selection

- Link: https://github.com/lightseekorg/tokenspeed/pull/4534
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_attention.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py`; associated commits `5b7a5fae8582`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +1442/-88, 2038 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +24/-3 (27 lines); hunks: -1482,6 +1482,7 @@ def forward(; -1497,6 +1498,9 @@ def forward(; symbols: forward, query_from_projections
- `test/runtime/test_deepseek_v41_attention.py` modified +9/-3 (12 lines); hunks: -209,7 +209,9 @@ def test_indexer_fused_forward_and_key(monkeypatch, tokens,...; -231,7 +233,9 @@ def test_indexer_fused_graph_refreshes_inputs_and_positions(...; symbols: test_indexer_fused_forward_and_key, test_indexer_fused_graph_refreshes_inputs_and_positions, run, test_indexer_cpu_and_small_geometry_keep_portable_path
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py` modified +1/-1 (2 lines); hunks: -347,7 +347,7 @@ def _check_index_query(f, x, weights, out, scale):; symbols: _check_index_query

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1482,6 +1482,7 @@ def forward(
+        defer_rope: bool,
@@ -1497,6 +1498,9 @@ def forward(
+            defer_rope: Whether the query's consumer takes a deferred
+                ``IndexQueryInput`` on CDNA4, as the decode selection does;
+                the prefill paths read rotated queries.
@@ -1513,10 +1517,10 @@ def forward(
diff -- test/runtime/test_deepseek_v41_attention.py
@@ -209,7 +209,9 @@ def test_indexer_fused_forward_and_key(monkeypatch, tokens, compress_ratio):
-    q, weights = indexer(x, qr, None, positions, rotary, precomputed_weights=None)
+    q, weights = indexer(
+        x, qr, None, positions, rotary, precomputed_weights=None, defer_rope=True
+    )
@@ -231,7 +233,9 @@ def test_indexer_fused_graph_refreshes_inputs_and_positions(monkeypatch):
-        q, weights = indexer(x, qr, None, positions, rotary, precomputed_weights=None)
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_front_gfx950.py
@@ -347,7 +347,7 @@ def _check_index_query(f, x, weights, out, scale):
```

### PR #4554 - perf(dsv41): optimize gfx950 decode selected attention with RoPE

- Link: https://github.com/lightseekorg/tokenspeed/pull/4554
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py`; associated commits `b9cd29facd74`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +353/-127, 745 patch lines available.

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py` modified +2/-1 (3 lines); hunks: -486,8 +486,9 @@ def atc_stage(mb, task, ops, STAGE: gl.constexpr):; symbols: atc_stage

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/core.py
@@ -486,8 +486,9 @@ def atc_stage(mb, task, ops, STAGE: gl.constexpr):
+        cosine, sine = selected._rope_tables(rope_row, dims, ROPE_DIM)
-            result, dims, out_heads, rope_row, db * DIM_BLOCK, ROPE_DIM
+            result, dims, out_heads, cosine, sine, db * DIM_BLOCK, ROPE_DIM
```

### PR #4573 - perf(dsv41): fuse the gfx950 decode all-reduces with the mHC post through an Iris Lamport two-shot

- Link: https://github.com/lightseekorg/tokenspeed/pull/4573
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `b02a6bb37f7d`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +1146/-29, 1539 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +97/-8 (105 lines); hunks: -140,8 +140,11; -1254,6 +1257,11 @@ def reserve_v41_all_reduce_heap(; symbols: reserve_v41_all_reduce_heap, prepare_v41_all_reduce_buffers, V41HCPost, finish
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +49/-6 (55 lines); hunks: -706,12 +706,55 @@ def forward_normal(; -741,10 +784,10 @@ def forward_normal(; symbols: forward_normal, forward_normal_split, _forward_normal, forward
- `test/runtime/test_deepseek_v41_model.py` modified +87/-5 (92 lines); hunks: -300,6 +300,11 @@ def forward(; -685,13 +690,70 @@ def test_generation_token_blacklist_scatter_matches_index_...; symbols: forward, forward_normal_split, mega_moe_staging_buffers, test_generation_token_blacklist_scatter_matches_index_fill_across_batches
- `test/runtime/test_deepseek_v4_config.py` modified +29/-0 (29 lines); hunks: -274,6 +274,8 @@ def _bind_deepseek_v4_moe_methods(self, moe):; -586,6 +588,33 @@ def test_deepseek_v4_moe_keeps_finalize_for_unsupported_con...; symbols: _bind_deepseek_v4_moe_methods, test_deepseek_v4_moe_keeps_finalize_for_unsupported_consumer, test_deepseek_v4_moe_split_returns_unsummed_outputs, test_deepseek_v4_shared_expert_tp_group

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -140,8 +140,11 @@
+    all_reduce_mhc_post,
+    defers_all_reduce_to_mhc_post,
+    supports_all_reduce_mhc_post,
@@ -1254,6 +1257,11 @@ def reserve_v41_all_reduce_heap(
+        + (
+            IrisAllReduce.lamport_two_shot_heap_bytes(producer_direct_numel, len(group))
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -706,12 +706,55 @@ def forward_normal(
+        output, _ = self._forward_normal(
+            hidden_states,
+            input_ids,
+            num_global_tokens,
+            max_num_tokens_per_gpu,
+            False,
diff -- test/runtime/test_deepseek_v41_model.py
@@ -300,6 +300,11 @@ def forward(
```

### PR #4581 - perf(dsv41): accelerate Ascend 950DT decode indexing, RoPE scatter an…

- Link: https://github.com/lightseekorg/tokenspeed/pull/4581
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `4d5b926b9c99`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +1895/-115, 2563 patch lines available.

- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +28/-3 (31 lines); hunks: -554,6 +554,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Conf...; -661,6 +663,8 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, _decode_view
- `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +22/-0 (22 lines); hunks: -28,6 +28,8; -105,6 +107,8 @@ def sample_dspark_block_greedy(; symbols: sample_dspark_block_greedy
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +16/-5 (21 lines); hunks: -105,11 +105,22 @@ def routing(; symbols: routing
- `test/runtime/test_deepseek_v41_cache.py` modified +71/-0 (71 lines); hunks: -7373,3 +7373,74 @@ def ordinary_segments():; symbols: ordinary_segments, test_refresh_decode_metadata_dirty_block_table_tracking, make_tables, check_tables
- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +25/-2 (27 lines); hunks: -45,6 +45,9; -1630,10 +1633,29 @@ def _draft_decode_rows(; symbols: _draft_decode_rows

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -554,6 +554,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
+        self._block_table_dirty_cols: dict[str, int] = {}
+        self._block_table_dirty_rows: dict[str, int] = {}
@@ -661,6 +663,8 @@ def _publish_cache_pool(self, cache_pool: CachePool) -> None:
+        self._block_table_dirty_cols.clear()
+        self._block_table_dirty_rows.clear()
@@ -730,6 +734,12 @@ def init_cuda_graph_state(
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
@@ -28,6 +28,8 @@
+    dspark_block_greedy_ascend,
+    dspark_block_greedy_ascend_supported,
@@ -105,6 +107,8 @@ def sample_dspark_block_greedy(
+    *,
+    mutate_logits: bool = False,
@@ -146,6 +150,24 @@ def sample_dspark_block_greedy(
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -105,11 +105,22 @@ def routing(
```

### PR #4227 - perf(dsv41): fused RoPE cache writes on gfx950 and unpadded DSpark draft attention on AMD

- Link: https://github.com/lightseekorg/tokenspeed/pull/4227
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `5c0e92a44eb4`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +515/-59, 748 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +9/-5 (14 lines); hunks: -1499,8 +1499,9 @@ def forward(; -1583,7 +1584,7 @@ def key(; symbols: forward, key, _write_global_kv, _forward_with_prefill_stage
- `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +11/-1 (12 lines); hunks: -139,6 +139,15 @@ def supports_canonical_fused_decode(self) -> bool:; -251,7 +260,8 @@ def _kernel_forward(self, q, kv, attn_sink, softmax_scale):; symbols: supports_canonical_fused_decode, pads_decode_query_heads, supports_fused_prefill, _kernel_forward
- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +6/-0 (6 lines); hunks: -3688,6 +3688,12 @@ def supports_fused_prefill(self) -> bool:; symbols: supports_fused_prefill, pads_decode_query_heads, forward_v41
- `test/runtime/test_deepseek_v41_dspark.py` modified +22/-0 (22 lines); hunks: -573,6 +573,28 @@ def test_window_attention_kernel_matches_reference():; symbols: test_window_attention_kernel_matches_reference

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1499,8 +1499,9 @@ def forward(
-                ``IndexQueryInput`` on CDNA4, as the decode selection does;
-                the prefill paths read rotated queries.
+                ``IndexQueryInput`` on CDNA4, as the decode selection and
+                ``prepare_index_query`` do; the other prefill paths read
+                rotated queries.
@@ -1583,7 +1584,7 @@ def key(
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -139,6 +139,15 @@ def supports_canonical_fused_decode(self) -> bool:
+    @property
+    def pads_decode_query_heads(self) -> bool:
+        # AMD's workspace kernels take any head count: the gfx950 and gfx1250
+        # Gluon dsv41_dense_prefill mask query heads in 16-head groups, and the
+        # portable Triton kernel runs one program per head. There the draft's
+        # local heads (16 at TP4) skip padding to 64 heads of which 3/4 are
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -3688,6 +3688,12 @@ def supports_fused_prefill(self) -> bool:
```

### PR #4566 - perf(dsv41): fold the gfx950 decode query RoPE and SWA write into existing launches

- Link: https://github.com/lightseekorg/tokenspeed/pull/4566
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_model.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py`; associated commits `392c56afb966`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +756/-99, 1228 patch lines available.

- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +108/-6 (114 lines); hunks: -2881,6 +2881,101 @@ def write_decode_swa_with_query(; -3717,9 +3812,9 @@ def forward_v41(; symbols: write_decode_swa_with_query, write_decode_swa_with_q_norm, decode_swa_slots, forward_v41
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +48/-14 (62 lines); hunks: -2972,17 +2972,49 @@ def _attention(; -3236,9 +3268,10 @@ def _attention(; symbols: _attention
- `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +8/-0 (8 lines); hunks: -146,6 +146,14 @@ def supports_fused_prefill(self) -> bool:; symbols: supports_fused_prefill, write_decode_swa_with_q_norm, _workspace
- `test/runtime/test_deepseek_v41_model.py` modified +6/-0 (6 lines); hunks: -372,6 +372,12 @@ def write_decode_swa(self, *args, **kwargs):; symbols: write_decode_swa, write_decode_swa_with_q_norm, forward_v41
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_deepseek_v41_core_gfx950.py` modified +1/-0 (1 lines); hunks: -115,6 +115,7 @@ def test_attention_core_matches_regular_kernels(rows, world,...; symbols: test_attention_core_matches_regular_kernels

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2881,6 +2881,101 @@ def write_decode_swa_with_query(
+    def write_decode_swa_with_q_norm(
+        self,
+        layer_id: int,
+        swa_kv: torch.Tensor,
+        q_latent: torch.Tensor,
+        q_norm_weight: torch.Tensor,
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2972,17 +2972,49 @@ def _attention(
-            qr, q_input, q_scale = rmsnorm_quantize_fp8_group32(
-                qr,
-                self.q_norm.weight,
-                self.q_norm.variance_epsilon,
-                scale_layout=scale_layout,
-                return_normalized=need_normalized,
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -146,6 +146,14 @@ def supports_fused_prefill(self) -> bool:
```

### PR #4578 - perf(dsv41): fuse the gfx950 decode MoE preparation, shared expert and wo_a launches

- Link: https://github.com/lightseekorg/tokenspeed/pull/4578
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `384479fb427f`
- Generated inventory (not a manual audit): GitHub files API, 19 files, +1171/-43, 1934 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +90/-6 (96 lines); hunks: -25,7 +25,7; -42,6 +42,8; symbols: forward, _is_group32_fp8_projection, _deepseek_v4_routed_expert_quant_config, _forward_shared_experts
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +52/-2 (54 lines); hunks: -1342,6 +1342,20 @@ def prepare_v41_all_reduce_buffers(; -4279,6 +4293,12 @@ def forward(; symbols: prepare_v41_all_reduce_buffers, _v41_shared_takes_fp8, _v41_hc_input_fp8, forward
- `test/runtime/test_deepseek_v41_model.py` modified +2/-0 (2 lines); hunks: -1805,6 +1805,7 @@ class FFN:; -2183,6 +2184,7 @@ class FFN:; symbols: FFN, __init__, mega_moe_staging_buffers

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -25,7 +25,7 @@
-from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
+from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32, mm_mxfp8_swiglu_quantize_fp8
@@ -42,6 +42,8 @@
+from tokenspeed.runtime.layers.activation import SiluAndMul
+from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
@@ -204,6 +206,24 @@ def forward(
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -1342,6 +1342,20 @@ def prepare_v41_all_reduce_buffers(
+def _v41_shared_takes_fp8(ffn: DeepseekV4MoE) -> bool:
+    """Whether the FFN's shared expert reads producer-quantized FP8 rows.
+    The producer writes the group-32 codes (``_v41_hc_input_fp8``) on CDNA4.
+    """
+    shared = ffn.shared_experts
+    return (
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1805,6 +1805,7 @@ class FFN:
```

### PR #4594 - perf(dsv41): add gluon mega_mhc for gfx950 decode

- Link: https://github.com/lightseekorg/tokenspeed/pull/4594
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `9cca9a7caf45`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +1269/-64, 1655 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +19/-7 (26 lines); hunks: -237,7 +237,7; -3818,16 +3818,21 @@ def _share_hc_residual(residual: torch.Tensor, fork: Str...; symbols: _share_hc_residual, _v41_supports_reduce_fusion, prepare_shifted_mhc_weights, forward
- `test/runtime/test_deepseek_v41_model.py` modified +11/-3 (14 lines); hunks: -2400,12 +2400,15 @@ def test_single_pass_two_layer_chain_and_comb_orientatio...; -2432,6 +2435,10 @@ def test_cross_layer_reduction_uses_consumer_norm(monkeyp...; symbols: test_single_pass_two_layer_chain_and_comb_orientation, test_cross_layer_reduction_uses_consumer_norm, run

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -237,7 +237,7 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork
+from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
@@ -3818,16 +3818,21 @@ def _share_hc_residual(residual: torch.Tensor, fork: StreamFork, enabled: bool)
-    x: torch.Tensor, norm_weight: torch.Tensor, group: Group
+    x: torch.Tensor,
+    norm_weight: torch.Tensor,
diff -- test/runtime/test_deepseek_v41_model.py
@@ -2400,12 +2400,15 @@ def test_single_pass_two_layer_chain_and_comb_orientation(monkeypatch):
+@pytest.mark.parametrize("prepared", [False, True])
-def test_cross_layer_reduction_uses_consumer_norm(monkeypatch, fusion, mode, post_only):
+def test_cross_layer_reduction_uses_consumer_norm(
+    monkeypatch, fusion, mode, post_only, prepared
+):
@@ -2432,6 +2435,10 @@ def test_cross_layer_reduction_uses_consumer_norm(monkeypatch, fusion, mode, pos
```

### PR #4634 - perf(dsv41): size the gfx950 decode indexer by the rows' visible keys

- Link: https://github.com/lightseekorg/tokenspeed/pull/4634
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py`; associated commits `525001daaa57`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +2010/-444, 3385 patch lines available.

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py` modified +8/-0 (8 lines); hunks: -670,6 +670,8 @@ def isl_stage(mb, task, ops, STAGE: gl.constexpr):; -764,6 +766,8 @@ def _merge_select(mb, row, ops, STAGE: gl.constexpr):; symbols: isl_stage, _merge_select, _cand_select, ibs_stage

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/index.py
@@ -670,6 +670,8 @@ def isl_stage(mb, task, ops, STAGE: gl.constexpr):
+        ops.logits,
+        False,
@@ -764,6 +766,8 @@ def _merge_select(mb, row, ops, STAGE: gl.constexpr):
+        ops.logits,
+        False,
@@ -807,6 +811,8 @@ def _cand_select(mb, row, ops, STAGE: gl.constexpr):
```

### PR #4676 - perf(dsv41): overlap the MoE shared expert with routing under HIP graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/4676
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `bb3cf34aa8e4`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +105/-52, 506 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +18/-5 (23 lines); hunks: -61,7 +61,7; -746,7 +746,9 @@ def forward_mega_moe(; symbols: forward_mega_moe, _forward_normal
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +15/-5 (20 lines); hunks: -2553,7 +2553,9 @@ def _forward_with_prefill_stage(self, positions, hidden, c...; -3100,7 +3102,9 @@ def _attention(; symbols: _forward_with_prefill_stage, _attention, forward, _attention_sublayer
- `test/runtime/test_deepseek_v41_model.py` modified +8/-6 (14 lines); hunks: -1581,8 +1581,8 @@ def test_attention_reduction_precedes_hc_join_unless_fusible(; -1895,9 +1895,9 @@ def shifted(*args):; symbols: test_attention_reduction_precedes_hc_join_unless_fusible, record_scope, shifted

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -61,7 +61,7 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork
+from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
@@ -746,7 +746,9 @@ def forward_mega_moe(
-        with self.stream_fork.scope(enable=get_is_capture_mode()) as fork:
+        with self.stream_fork.scope(
+            enable=get_is_capture_mode(), hip_graph=False
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2553,7 +2553,9 @@ def _forward_with_prefill_stage(self, positions, hidden, ctx, codes, scales):
-        with self.stream_fork.scope(enable=overlap, overlap=True) as fork:
+        with self.stream_fork.scope(
+            enable=overlap, overlap=True, hip_graph=False
+        ) as fork:
@@ -3100,7 +3102,9 @@ def _attention(
-        with self.stream_fork.scope(enable=overlap, overlap=True) as fork:
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1581,8 +1581,8 @@ def test_attention_reduction_precedes_hc_join_unless_fusible(
```

### PR #4706 - Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs"

- Link: https://github.com/lightseekorg/tokenspeed/pull/4706
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `28f7fd59add6`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +52/-105, 506 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +5/-18 (23 lines); hunks: -61,7 +61,7; -746,9 +746,7 @@ def forward_mega_moe(; symbols: forward_mega_moe, _forward_normal
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +5/-15 (20 lines); hunks: -2553,9 +2553,7 @@ def _forward_with_prefill_stage(self, positions, hidden, c...; -3102,9 +3100,7 @@ def _attention(; symbols: _forward_with_prefill_stage, _attention, forward, _attention_sublayer
- `test/runtime/test_deepseek_v41_model.py` modified +6/-8 (14 lines); hunks: -1581,8 +1581,8 @@ def test_attention_reduction_precedes_hc_join_unless_fusible(; -1895,9 +1895,9 @@ def shifted(*args):; symbols: test_attention_reduction_precedes_hc_join_unless_fusible, record_scope, shifted

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -61,7 +61,7 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
+from tokenspeed.runtime.utils.cuda_stream import StreamFork
@@ -746,9 +746,7 @@ def forward_mega_moe(
-        with self.stream_fork.scope(
-            enable=get_is_capture_mode(), hip_graph=False
-        ) as fork:
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -2553,9 +2553,7 @@ def _forward_with_prefill_stage(self, positions, hidden, ctx, codes, scales):
-        with self.stream_fork.scope(
-            enable=overlap, overlap=True, hip_graph=False
-        ) as fork:
+        with self.stream_fork.scope(enable=overlap, overlap=True) as fork:
@@ -3102,9 +3100,7 @@ def _attention(
-        with self.stream_fork.scope(
diff -- test/runtime/test_deepseek_v41_model.py
@@ -1581,8 +1581,8 @@ def test_attention_reduction_precedes_hc_join_unless_fusible(
```

### PR #4704 - feat(dspark): block verification for V4.1 DSpark with DP-local graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/4704
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `ca7156588c4b`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +961/-147, 1359 patch lines available.

- `test/runtime/test_deepseek_v41_dspark.py` modified +322/-97 (419 lines); hunks: -27,6 +27,7; -2352,6 +2353,91 @@ def test_sonic_dspark_server_args_allow_fixed_width_sampl...; symbols: test_sonic_dspark_server_args_allow_fixed_width_sampled_verification, _dp_local_sampled_dspark_cli, test_dp_local_graphs_accept_flashinfer_block_verification, test_dp_local_graphs_refuse_other_flashinfer_and_triton_verifiers
- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +6/-3 (9 lines); hunks: -416,9 +416,12 @@ def bind_sampling_backend(self, sampling_backend) -> None:; -431,7 +434,7 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -27,6 +27,7 @@
+from dataclasses import dataclass
@@ -2352,6 +2353,91 @@ def test_sonic_dspark_server_args_allow_fixed_width_sampled_verification():
+def _dp_local_sampled_dspark_cli(*extra: str) -> list[str]:
+    """A DEP16 sampled DSpark decode launch with DP-local CUDA graphs."""
+    return [
+        "--model",
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -416,9 +416,12 @@ def bind_sampling_backend(self, sampling_backend) -> None:
-            if self.adaptive_verify is None:
+            # flashinfer verifies these drafts adaptively (the packed
+            # token-wise rule) or at fixed width by block verification.
+            if self.adaptive_verify is None and not sampling_backend.block_verify:
-                    "flashinfer sampled V4.1 DSpark requires adaptive verification"
+                    "flashinfer sampled V4.1 DSpark requires adaptive or block "
```

### PR #4399 - perf(dsv4): run the Gluon Petit shared expert on the aux stream

- Link: https://github.com/lightseekorg/tokenspeed/pull/4399
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/distributed/test_deepseek_v41_petit_shared_stream.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py`, `test/runtime/test_deepseek_v4_config.py`; associated commits `d89c3691aa86`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +866/-27, 1023 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +23/-8 (31 lines); hunks: -281,9 +281,7 @@ def __init__(; -837,7 +835,23 @@ def _forward_normal(; symbols: __init__, _forward_normal
- `test/runtime/distributed/test_deepseek_v41_petit_shared_stream.py` added +540/-0 (540 lines); hunks: -0,0 +1,540; symbols: _mapping, _config, _quant, _load_weights
- `test/runtime/test_deepseek_v41_moe_shared_stream.py` added +207/-0 (207 lines); hunks: -0,0 +1,207; symbols: _Trace, log, stream_of, order
- `test/runtime/test_deepseek_v4_config.py` modified +2/-0 (2 lines); hunks: -307,6 +307,8 @@ def routed_experts(**kwargs):; symbols: routed_experts, shared_experts

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -281,9 +281,7 @@ def __init__(
-        # Petit's VMM-backed collective and auxiliary-stream shared experts do
-        # not replay safely together. Keep both branches on the main stream.
-        self.stream_fork = StreamFork(None if self.use_gluon_petit else aux_stream)
+        self.stream_fork = StreamFork(aux_stream)
@@ -837,7 +835,23 @@ def _forward_normal(
-        with self.stream_fork.scope(enable=get_is_capture_mode()) as fork:
diff -- test/runtime/distributed/test_deepseek_v41_petit_shared_stream.py
@@ -0,0 +1,540 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/test_deepseek_v41_moe_shared_stream.py
@@ -0,0 +1,207 @@
```

### PR #4731 - feat(dspark): allow FlashInfer synthetic verification for V4.1 DSpark with DP-local graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/4731
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `1c5ec4988008`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +250/-57, 548 patch lines available.

- `test/runtime/test_deepseek_v41_dspark.py` modified +100/-15 (115 lines); hunks: -2401,11 +2401,48 @@ def test_dp_local_graphs_accept_flashinfer_block_verific...; -2414,7 +2451,7 @@ def test_dp_local_graphs_accept_flashinfer_block_verificat...; symbols: test_dp_local_graphs_accept_flashinfer_block_verification, test_dp_local_graphs_accept_flashinfer_synthetic_verification, test_dp_local_graphs_refuse_other_flashinfer_and_triton_verifiers
- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +11/-6 (17 lines); hunks: -417,11 +417,16 @@ def bind_sampling_backend(self, sampling_backend) -> None:; -434,8 +439,8 @@ def bind_sampling_backend(self, sampling_backend) -> None:; symbols: bind_sampling_backend

```diff
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -2401,11 +2401,48 @@ def test_dp_local_graphs_accept_flashinfer_block_verification(extra):
+@pytest.mark.parametrize(
+    "extra",
+    [
+        ["--synthetic-acceptance-length", "3.51"],
+        [
+            "--speculative-rejection-sample-method",
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -417,11 +417,16 @@ def bind_sampling_backend(self, sampling_backend) -> None:
-            # token-wise rule) or at fixed width by block verification.
-            if self.adaptive_verify is None and not sampling_backend.block_verify:
+            # token-wise rule) or at fixed width by block or synthetic
+            # verification.
+            if (
+                self.adaptive_verify is None
```

### PR #4720 - perf(dsv41): overlap the MoE shared expert with routing

- Link: https://github.com/lightseekorg/tokenspeed/pull/4720
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py`; associated commits `eacc35ba30c6`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +23/-9, 74 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +19/-4 (23 lines); hunks: -61,7 +61,7; -826,8 +826,20 @@ def _forward_normal(; symbols: _forward_normal
- `test/runtime/test_deepseek_v41_moe_shared_stream.py` modified +4/-5 (9 lines); hunks: -23,8 +23,8; -190,15 +190,14 @@ def test_petit_issues_the_shared_expert_on_aux_before_peti...; symbols: test_petit_issues_the_shared_expert_on_aux_before_petit, test_other_backends_fork_after_the_routed_experts_under_cuda_capture, test_other_backends_fork_after_the_routed_experts_under_capture

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -61,7 +61,7 @@
-from tokenspeed.runtime.utils.cuda_stream import StreamFork
+from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
@@ -826,8 +826,20 @@ def _forward_normal(
-        with nvtx_range("moe_select_experts"):
-            topk_output = self._compute_topk_output(hidden_states, input_ids)
+        # In a ROCm CUDA graph, a kernel that does not overlap shared experts
diff -- test/runtime/test_deepseek_v41_moe_shared_stream.py
@@ -23,8 +23,8 @@
-capture, after the routed experts, and a HIP capture keeps that branch on the
-capturing stream.
+capture and issue the shared expert after the routed experts; in a ROCm capture
+their fork opens before the router.
@@ -190,15 +190,14 @@ def test_petit_issues_the_shared_expert_on_aux_before_petit(monkeypatch, capture
-def test_other_backends_fork_after_the_routed_experts_under_cuda_capture(
```

### PR #4691 - test(agentx): add DeepSeek-V4.1-Flash FP4 GB300 PD benchmark recipe

- Link: https://github.com/lightseekorg/tokenspeed/pull/4691
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/README.md`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/agentx_client.sh`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/bench_agentx.sh`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/decode.sh`, `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/deployments.sh` and 9 files; associated commits `1bb19b105589`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +1351/-0, 1360 patch lines available.

- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/decode.sh` added +141/-0 (141 lines); hunks: -0,0 +1,141
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/deployments.sh` added +132/-0 (132 lines); hunks: -0,0 +1,132
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/prefill.sh` added +121/-0 (121 lines); hunks: -0,0 +1,121
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/gateway.sh` added +77/-0 (77 lines); hunks: -0,0 +1,77
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/engine_control.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: http_json, check_healthy_workers, check_idle_ranks, wait_ready
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/serve_pd.sh` added +228/-0 (228 lines); hunks: -0,0 +1,228
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/README.md` added +154/-0 (154 lines); hunks: -0,0 +1,154
- `test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/agentx_client.sh` added +98/-0 (98 lines); hunks: -0,0 +1,98

```diff
diff -- test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/decode.sh
@@ -0,0 +1,141 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/deployments.sh
@@ -0,0 +1,132 @@
+#!/usr/bin/env bash
+# MIT License
+#
+# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
diff -- test/agentic_benchmark/deepseek_v4.1_flash/tokenspeed_agentx/configs/prefill.sh
@@ -0,0 +1,121 @@
```

### PR #4689 - perf(dsv41): optimize MoE routing, tiles and shared-expert on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/4689
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_moe_shared_stream.py`; associated commits `4fb5e4653155`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +512/-49, 1020 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +115/-17 (132 lines); hunks: -22,6 +22,7; -34,6 +35,7; symbols: forward, _takes_shared_rows, _byte_span, _is_group32_fp8_projection
- `test/runtime/test_deepseek_v41_moe_shared_stream.py` modified +76/-5 (81 lines); hunks: -32,6 +32,7; -77,9 +78,17 @@ def order(self) -> list[str]:; symbols: order, _moe, Gate, __init__

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -22,6 +22,7 @@
+from collections.abc import Callable
@@ -34,6 +35,7 @@
+from tokenspeed_kernel.ops.quantization import quantize_fp8
@@ -217,6 +219,35 @@ def forward(
+def _takes_shared_rows(out: torch.Tensor | None, *inputs: torch.Tensor) -> bool:
+    """Whether the shared expert can write its rows into out first.
diff -- test/runtime/test_deepseek_v41_moe_shared_stream.py
@@ -32,6 +32,7 @@
+import contextlib
@@ -77,9 +78,17 @@ def order(self) -> list[str]:
-    monkeypatch, backend: MoeBackend, trace: _Trace, aux: torch.cuda.Stream
+    monkeypatch,
+    backend: MoeBackend,
+    trace: _Trace,
```

### PR #4830 - docs(recipes): use DeepSeek V4.1-Flash-1214, drop GLM5/5.2, share one Kimi K2 config

- Link: https://github.com/lightseekorg/tokenspeed/pull/4830
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`; associated commits `735f6ec6065f`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +57/-148, 317 patch lines available.

- `docs/recipes/deepseek-v4-1-flash.md` modified +6/-7 (13 lines); hunks: -6,19 +6,18 @@ decoding, and Engram table configuration for your deployment.

```diff
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -6,19 +6,18 @@ decoding, and Engram table configuration for your deployment.
-  get access to the `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint.
+  get access to the `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint.
-- To reproduce the validated CI configuration, use
-  `deepseek-ai/DeepSeek-V4.1-Flash-1017`. The B200 and AMD GSM8K CI jobs, the
-  GB300 Slurm 1P1D GSM8K job, and the manual 1P1D smoke test use this
-  checkpoint. The 1P1D CI tasks set `MODEL` explicitly so both serving roles
```

### PR #4815 - perf(dsv41): optimize gfx950 TP4 decode GEMMs and routed-MoE path selection

- Link: https://github.com/lightseekorg/tokenspeed/pull/4815
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`; associated commits `b29d3363223e`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +1126/-63, 1752 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +91/-7 (98 lines); hunks: -93,16 +93,20; -1832,6 +1836,11 @@ def __init__(; symbols: __init__, prepare_output_projections, _prepare_wo_a_decode_weight, warmup_output_projections
- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +17/-1 (18 lines); hunks: -3811,6 +3811,12 @@ def supports_fused_attention(self) -> bool:; -3858,6 +3864,7 @@ def forward_v41(; symbols: supports_fused_attention, supports_mxfp8_output, supports_canonical_fused_decode, forward_v41
- `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +4/-0 (4 lines); hunks: -134,6 +134,10 @@ def query_metadata(self, mode):; symbols: query_metadata, supports_fused_attention, supports_mxfp8_output, supports_canonical_fused_decode
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +1/-0 (1 lines); hunks: -708,6 +708,7 @@ def _forward_shared_experts_fp8(; symbols: _forward_shared_experts_fp8

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -93,16 +93,20 @@
+    grouped_mxfp8_projection_quantize_fp8,
+    has_grouped_mxfp8_projection,
+    prepare_grouped_mxfp8_projection,
+    warmup_grouped_mxfp8_projection,
@@ -1832,6 +1836,11 @@ def __init__(
+        # CDNA4 decode: an E4M3 copy of the BF16 wo_a (exact for an FP8
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -3811,6 +3811,12 @@ def supports_fused_attention(self) -> bool:
+    @property
+    def supports_mxfp8_output(self) -> bool:
+        # forward_v41(mxfp8_out=True) may return paged decode output as
+        # group-32 MXFP8 codes and scales.
+        return True
@@ -3858,6 +3864,7 @@ def forward_v41(
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -134,6 +134,10 @@ def query_metadata(self, mode):
```

### PR #4940 - feat(dspark): generate the first DeepSeek V4.1 draft block during prefill

- Link: https://github.com/lightseekorg/tokenspeed/pull/4940
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dp_collectives.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `30bd81066393`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +408/-197, 1049 patch lines available.

- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +163/-94 (257 lines); hunks: -27,17 +27,17; -48,6 +48,7; symbols: DeepseekV41DSpark, __init__, idle_forward_global_num_tokens, _draft_token_counts
- `test/runtime/test_deepseek_v41_dspark.py` modified +149/-58 (207 lines); hunks: -50,7 +50,7; -1074,11 +1074,16 @@ def draft():; symbols: draft, _assert_drafter_run_writes_rows_and_drafts, window_slots, test_tp1_ep2_draft_checkpoint_and_idle_schedule
- `test/runtime/test_deepseek_v41_dp_collectives.py` modified +20/-0 (20 lines); hunks: -53,6 +53,7; -489,6 +490,25 @@ def test_dp_ep_collectives_keep_real_two_rank_data_flow(mon...; symbols: test_dp_ep_collectives_keep_real_two_rank_data_flow
- `docs/recipes/deepseek-v4-1-flash.md` modified +10/-5 (15 lines); hunks: -146,7 +146,11 @@ EP8 rank of an H20 with CUDA graph replay:; -260,10 +264,11 @@ Markov distributions. For the adaptive FlashInfer sampler,...

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -27,17 +27,17 @@
-transfer and L2 therefore carry the draft context with the KV. Sampled proposal
-laws belong to RuntimeStates slot storage; a PD destination seeds local
-proposals after its first target draw.
+transfer and L2 therefore carry the draft context with the KV. Completing
+prompts and decode requests propose together. PD sends the first block and
+its recorded distributions with the prompt's final chunk.
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -50,7 +50,7 @@
-from tokenspeed.runtime.execution.drafter import get_drafter_impl
+from tokenspeed.runtime.execution.drafter import get_drafter_impl, needs_pd_draft_probs
@@ -1074,11 +1074,16 @@ def draft():
-    """Drive run() through a fake V4.1 backend: extend rows seed, decode rows draft."""
-    from tokenspeed.runtime.execution.input_buffer import InputBuffers
+    """Draft the last prompt row and the accepted decode row in one batch."""
diff -- test/runtime/test_deepseek_v41_dp_collectives.py
@@ -53,6 +53,7 @@
```

### PR #4968 - docs(dsv41): add the MI355X TP4 agentic command

- Link: https://github.com/lightseekorg/tokenspeed/pull/4968
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`; associated commits `5e9820f8e92e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +58/-1, 87 patch lines available.

- `docs/recipes/deepseek-v4-1-flash.md` modified +26/-0 (26 lines); hunks: -15,6 +15,9 @@ speculative decoding, and Engram table settings.; -87,6 +90,29 @@ table:

```diff
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -15,6 +15,9 @@ speculative decoding, and Engram table settings.
+  - MI355X: four GPUs for the
+    [agentic configuration](#serve-agentic-traffic-on-mi355x) and access to
+    `deepseek-ai/DeepSeek-V4.1-Flash`.
@@ -87,6 +90,29 @@ table:
+## Serve agentic traffic on MI355X
+The **DSpark, decode monokernel** configuration serves one TP4 engine on four
```

### PR #4973 - perf(dsv41): cap the TP4 decode monokernel at two requests

- Link: https://github.com/lightseekorg/tokenspeed/pull/4973
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md`; associated commits `0f72491f628e`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +13/-10, 65 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_monokernel.py` modified +4/-3 (7 lines); hunks: -22,7 +22,7; -103,8 +103,9 @@ def __init__(self, model, mapping, tokens_per_request: int)...; symbols: __init__
- `docs/recipes/deepseek-v4-1-flash.md` modified +4/-3 (7 lines); hunks: -98,9 +98,10 @@ concurrent sessions:
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` modified +4/-3 (7 lines); hunks: -65,7 +65,7 @@ their launchers (`launch_gluon_deepseek_v41_ffn_gfx950`,; -87,8 +87,9 @@ sublayer with the regular code, leaving its output unreduced,...

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_monokernel.py
@@ -22,7 +22,7 @@
-48 token rows (32 at TP2) runs its FFN half as one persistent launch a TP rank
+48 token rows (32 at TP2, 12 at TP4) runs its FFN half as one persistent launch a TP rank
@@ -103,8 +103,9 @@ def __init__(self, model, mapping, tokens_per_request: int) -> None:
-        # 32 rows.
-        max_rows = 32 if self.world == 2 else 48
+        # 32 rows. At TP4 the regular decode path is faster from 3 requests'
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -98,9 +98,10 @@ concurrent sessions:
-- `--decode-monokernel` runs the FFN half of each decoder layer as one
-  persistent kernel on gfx950 in decode steps of up to 48 token rows (8
-  requests of 6 DSpark verify rows). Larger steps take the regular path.
+- `--decode-monokernel` runs each decoder layer as persistent kernels on
+  gfx950 in decode steps of up to 12 token rows (2 requests of 6 DSpark verify
+  rows). Larger steps take the regular path, which is faster from 3 requests
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md
@@ -65,7 +65,7 @@ their launchers (`launch_gluon_deepseek_v41_ffn_gfx950`,
```

### PR #4939 - feat(dspark): support sampled V4.1 drafts with attention TP > 1

- Link: https://github.com/lightseekorg/tokenspeed/pull/4939
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `ee9423959440`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +653/-546, 1608 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py` modified +22/-15 (37 lines); hunks: -20,13 +20,7; -62,11 +56,24; symbols: uses_sampled_dspark_proposals, DSparkVanillaMarkov, __init__, dspark_sampled_workspace
- `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +15/-6 (21 lines); hunks: -65,9 +65,14; -396,8 +401,7 @@ def __init__(self, config, mapping, quant_config, prefix):; symbols: _quantized_kv, __init__
- `test/runtime/test_deepseek_v41_dspark.py` modified +156/-218 (374 lines); hunks: -273,6 +273,59 @@ def _draft_checkpoint(model):; -792,6 +845,58 @@ def forward():; symbols: _draft_checkpoint, dspark_backend_aliases, test_tp_markov_projection_loading, test_draft_checkpoint_strict_shards
- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +47/-51 (98 lines); hunks: -50,6 +50,7; -93,6 +94,7; symbols: __init__, configure_decode_graph_scope, bind_sampling_backend, _propose
- `docs/recipes/deepseek-v4-1-flash.md` modified +17/-23 (40 lines); hunks: -171,19 +171,18 @@ EP8 rank of an H20 with CUDA graph replay:; -283,19 +282,14 @@ verification. There is no online exploration or per-step t...

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark_heads.py
@@ -20,13 +20,7 @@
-"""Tensor-parallel DSpark Markov head and greedy block sampler.
-The Markov head keeps the checkpoint's BF16 dtypes: its bigram table is
-replicated on every rank so a lookup is a plain gather, and its rank-``R``
-projection is sharded over the vocabulary exactly like the LM head, so the
-bias of a shard column lands on the rank that owns that column's base logit.
-"""
diff -- python/tokenspeed/runtime/models/deepseek_v41_dspark.py
@@ -65,9 +65,14 @@
-from tokenspeed.runtime.models.deepseek_v41_dspark_heads import DSparkVanillaMarkov
+from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
+    DSparkVanillaMarkov,
+    uses_sampled_dspark_proposals,
+)
+from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -273,6 +273,59 @@ def _draft_checkpoint(model):
```

### PR #4996 - fix(dsv41): stop image encoding from waiting for the device

- Link: https://github.com/lightseekorg/tokenspeed/pull/4996
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_vision.py`, `test/runtime/test_deepseek_v41_vision.py`; associated commits `f7bd49dea330`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +70/-15, 144 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_vision.py` modified +31/-15 (46 lines); hunks: -38,6 +38,7; -53,7 +54,16 @@ def get_vision_cos_sin(; symbols: get_vision_cos_sin, image_token_types, apply_vision_rotary, forward_packed
- `test/runtime/test_deepseek_v41_vision.py` modified +39/-0 (39 lines); hunks: -190,6 +190,45 @@ def test_packed_matches_independent_images_and_isolation(ba...; symbols: test_packed_matches_independent_images_and_isolation, test_new_image_sizes_do_not_wait_for_the_device, test_token_types_may_live_on_the_device, test_cudnn_uses_singleton_batches

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_vision.py
@@ -38,6 +38,7 @@
+from tokenspeed.runtime.utils.host_sync import host_to_device
@@ -53,7 +54,16 @@ def get_vision_cos_sin(
-    return freqs.cos().unsqueeze(1).to(device), freqs.sin().unsqueeze(1).to(device)
+    return (
+        host_to_device(freqs.cos().unsqueeze(1), dtype=torch.float32, device=device),
+        host_to_device(freqs.sin().unsqueeze(1), dtype=torch.float32, device=device),
diff -- test/runtime/test_deepseek_v41_vision.py
@@ -190,6 +190,45 @@ def test_packed_matches_independent_images_and_isolation(backend, num_images):
+@pytest.mark.skipif(
+    not (torch.cuda.is_available() and current_platform().is_nvidia),
+    reason="torch reports synchronizing operations only on CUDA",
+)
+@pytest.mark.parametrize("backend", ["triton_attn", "flashinfer_cudnn"])
+@pytest.mark.parametrize("pixels", ["device", "pinned"])
```

### PR #4941 - perf(dsv41): reduce small-batch decode latency on NVIDIA Blackwell

- Link: https://github.com/lightseekorg/tokenspeed/pull/4941
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_dspark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_fused_decode.py` and 7 files; associated commits `bddcb8eb5d2b`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +3437/-568, 5160 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +154/-75 (229 lines); hunks: -86,6 +86,7; -117,6 +118,7; symbols: forward
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +63/-13 (76 lines); hunks: -26,6 +26,7; -880,19 +881,18 @@ def forward_normal_split(; symbols: forward_normal_split, _forward_normal, _normal_expert_rows, shared_addend
- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +55/-0 (55 lines); hunks: -118,6 +118,14 @@ def _indexer_query_chunk_size(rows: int) -> int:; -3840,6 +3848,25 @@ def pads_decode_query_heads(self) -> bool:; symbols: _indexer_query_chunk_size, V41GroupedDecode, V41CompressorPlan, pads_decode_query_heads
- `python/tokenspeed/runtime/models/deepseek_v41_dspark.py` modified +3/-0 (3 lines); hunks: -223,7 +223,10 @@ def forward_v41(; symbols: forward_v41
- `test/runtime/test_deepseek_v41_model.py` modified +198/-11 (209 lines); hunks: -56,6 +56,7; -70,6 +71,7; symbols: weight, _DenseFFN, __init__, forward_v41
- `test/runtime/test_deepseek_v41_fused_decode.py` modified +66/-3 (69 lines); hunks: -41,6 +41,7; -176,12 +177,16 @@ def _load_decode_projections(attn, *, seed):; symbols: _load_decode_projections, _real_backend, _decode, test_grouped_decode_uses_compact_heads_and_swizzled_input
- `test/runtime/test_deepseek_v4_config.py` modified +1/-0 (1 lines); hunks: -292,6 +292,7 @@ def _bind_deepseek_v4_moe_methods(self, moe):; symbols: _bind_deepseek_v4_moe_methods

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -86,6 +86,7 @@
+from tokenspeed_kernel.ops.communication import DeferredExpertRows
@@ -117,6 +118,7 @@
+    MXFP8Rows,
@@ -225,7 +227,10 @@
-from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE, V41GateRows
+from tokenspeed.runtime.models.deepseek_v41_moe import (
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -26,6 +26,7 @@
+from tokenspeed_kernel.ops.communication import DeferredExpertRows
@@ -880,19 +881,18 @@ def forward_normal_split(
-    def _forward_normal(
+    def _normal_expert_rows(
+        *,
+        deferred_finalize: bool,
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -118,6 +118,14 @@ def _indexer_query_chunk_size(rows: int) -> int:
```

### PR #4977 - perf(dsv41): enable fused q-norm and SWA scatter with PDL on Blackwell

- Link: https://github.com/lightseekorg/tokenspeed/pull/4977
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`, `test/runtime/test_deepseek_v41_fused_decode.py`; associated commits `f1c591d60017`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +397/-31, 603 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +24/-17 (41 lines); hunks: -3038,6 +3038,13 @@ def _attention(; -3069,16 +3076,19 @@ def _attention(; symbols: _attention
- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +8/-6 (14 lines); hunks: -2943,8 +2943,10 @@ def write_decode_swa_with_q_norm(; -2972,10 +2974,10 @@ def write_decode_swa_with_q_norm(; symbols: write_decode_swa_with_q_norm
- `test/runtime/test_deepseek_v41_cache.py` modified +127/-0 (127 lines); hunks: -34,6 +34,7; -454,6 +455,132 @@ def forward(early):; symbols: forward, test_write_decode_swa_with_q_norm_matches_separate_fused_decode, _tables
- `test/runtime/test_deepseek_v41_fused_decode.py` modified +68/-0 (68 lines); hunks: -291,6 +291,74 @@ def _require_fused_cuda():; symbols: _require_fused_cuda, test_fused_decode_swa_write_preserves_index_overlap, decode, test_kvp_keeps_canonical_weights_without_unused_fused_copies

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -3038,6 +3038,13 @@ def _attention(
+        can_overlap_index = (
+            self.is_index_source
+            and hidden_states.is_cuda
+            and hidden_states.numel() > 0
+            and self.stream_fork.aux_stream is not None
+            and self.stream_fork.aux_stream.device == hidden_states.device
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2943,8 +2943,10 @@ def write_decode_swa_with_q_norm(
-        """:meth:`write_decode_swa` (with the deferred norm) and the q latent's
-        ``rmsnorm_quantize_fp8_group32`` in one launch (see
+        """Write decode SWA rows together with q-latent norm and FP8 quant.
+        Runs :meth:`write_decode_swa` (with the deferred norm) and the q
+        latent's ``rmsnorm_quantize_fp8_group32`` in one launch (see
@@ -2972,10 +2974,10 @@ def write_decode_swa_with_q_norm(
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -34,6 +34,7 @@
```

### PR #4785 - perf(dsv41): use MegaMHC FP8 on decode attention and direct FFN staging

- Link: https://github.com/lightseekorg/tokenspeed/pull/4785
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `b9cc578b208d`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +404/-89, 588 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +30/-12 (42 lines); hunks: -3977,6 +3977,9 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:; -4454,17 +4457,23 @@ def forward(; symbols: finish, forward, _attention_sublayer
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +4/-0 (4 lines); hunks: -744,9 +744,13 @@ def forward_mega_moe(; symbols: forward_mega_moe
- `test/runtime/test_deepseek_v41_model.py` modified +24/-0 (24 lines); hunks: -7221,3 +7221,27 @@ def test_dsv41_prefill_aux_overlap_and_capture_match_eage...; symbols: test_dsv41_prefill_aux_overlap_and_capture_match_eager, test_forward_mega_moe_defers_direct_routing_during_cuda_graph_capture

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -3977,6 +3977,9 @@ def finish(self, residual: torch.Tensor) -> torch.Tensor:
+# SM103 decode crossover where MegaMHC FP8 + DeepGEMM wq_a_wkv beats the
+# overlapped Triton mHC + FlashInfer projection path.
+_MHC_ATTN_MEGA_MIN_ROWS = 385
@@ -4454,17 +4457,23 @@ def forward(
-        # the warmups on the captured kernels.
-        prefer_ffn_overlap = decode_hc and can_overlap and graph_branches_overlap()
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -744,9 +744,13 @@ def forward_mega_moe(
+        # Padded CUDA-graph replays must stage routing through the kernel so
+        # filler rows are masked via mega_moe_live_requests.
+        capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
+            and not capturing
diff -- test/runtime/test_deepseek_v41_model.py
@@ -7221,3 +7221,27 @@ def test_dsv41_prefill_aux_overlap_and_capture_match_eager(monkeypatch):
+def test_forward_mega_moe_defers_direct_routing_during_cuda_graph_capture(
+    monkeypatch,
```

### PR #4850 - feat(moe): add NemoChonk latent MoE, ClampedRelu2 experts and MXFP8/MXFP4 quantization

- Link: https://github.com/lightseekorg/tokenspeed/pull/4850
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py`; associated commits `736ca75afdb8`
- Generated inventory (not a manual audit): GitHub files API, 70 files, +4387/-121, 5886 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +2/-0 (2 lines); hunks: -185,6 +185,8 @@ def __init__(; symbols: __init__
- `tokenspeed-kernel/test/ops/test_dsv4_router_validation.py` modified +1/-0 (1 lines); hunks: -158,6 +158,7 @@ def test_unified_router_preserves_override_and_output_dtypes(; symbols: test_unified_router_preserves_override_and_output_dtypes

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_moe.py
@@ -185,6 +185,8 @@ def __init__(
+            # The correction bias is added to the sqrt-softplus scores.
+            router_bias_space="score",
diff -- tokenspeed-kernel/test/ops/test_dsv4_router_validation.py
@@ -158,6 +158,7 @@ def test_unified_router_preserves_override_and_output_dtypes(
+        bias_space="score" if score_function == "sigmoid" else None,
```

### PR #4946 - perf(dspark): store greedy proposals as token IDs for DeepSeek V4.1

- Link: https://github.com/lightseekorg/tokenspeed/pull/4946
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py`, `test/runtime/test_deepseek_v41_dspark.py`; associated commits `b7b14d7b78b9`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +136/-33, 320 patch lines available.

- `python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py` modified +35/-14 (49 lines); hunks: -404,26 +404,43 @@ def configure_decode_graph_scope(self, *, local: bool) ->...; -1703,10 +1720,6 @@ def _propose(; symbols: configure_decode_graph_scope, supports_point_proposals, _clamp_output_ids, bind_sampling_backend
- `test/runtime/test_deepseek_v41_dspark.py` modified +24/-5 (29 lines); hunks: -1178,10 +1178,12 @@ def window_slots(group_id, start_pos, request_indices):; -2505,6 +2507,7 @@ def test_bind_sampling_backend_contracts_for_sonic():; symbols: window_slots, test_bind_sampling_backend_contracts_for_sonic, _drafter, test_dspark_warmup_extend_compiles_anchors_and_rows

```diff
diff -- python/tokenspeed/runtime/execution/drafter/deepseek_v41_dspark.py
@@ -404,26 +404,43 @@ def configure_decode_graph_scope(self, *, local: bool) -> None:
+    def supports_point_proposals(self) -> bool:
+        # The Markov argmax is a deterministic target-vocabulary ID.
+        return True
+    def _clamp_output_ids(self, tokens: torch.Tensor) -> None:
+        # Clamping point proposals before publication would hide invalid draw IDs.
+        if self.runtime_states is not None and self.runtime_states.point_proposals:
diff -- test/runtime/test_deepseek_v41_dspark.py
@@ -1178,10 +1178,12 @@ def window_slots(group_id, start_pos, request_indices):
+    assert states.draft_probs is None
+    assert states.point_proposals
+    write_slots = torch.tensor([7, 5], device="cuda:0")
+    states.publish_draft_window(write_slots, next_tokens[[0, 2]], proposed=True)
-    assert not states.invalid_draft_rows(
-        torch.tensor([7, 5], device="cuda:0"), next_tokens[[0, 2], 1:]
```

### PR #4966 - perf(v41): update replayable decode block tables directly from compact windows

- Link: https://github.com/lightseekorg/tokenspeed/pull/4966
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `51c040e9f861`
- Generated inventory (not a manual audit): GitHub files API, 15 files, +1132/-42, 1620 patch lines available.

- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +121/-1 (122 lines); hunks: -58,6 +58,7; -66,6 +67,9; symbols: __init__, _publish_cache_pool, init_cuda_graph_state, compact_decode_block_table_groups
- `test/runtime/test_deepseek_v41_cache.py` modified +196/-0 (196 lines); hunks: -7579,6 +7579,202 @@ def check_tables(bs, actual_bs, tables):; symbols: check_tables, test_refresh_decode_metadata_compact_windowed_tracking, make_compact, check_compact

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -58,6 +58,7 @@
+from tokenspeed.runtime.engine.scheduler_utils import CompactWindowTable
@@ -66,6 +67,9 @@
+from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
+    BatchBlockTables,
+)
@@ -569,6 +573,8 @@ def __init__(self, config: AttnConfig, spec: DeepseekV41Config) -> None:
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -7579,6 +7579,202 @@ def check_tables(bs, actual_bs, tables):
+def test_refresh_decode_metadata_compact_windowed_tracking():
+    """Compact windowed decode refresh matches dense copies across transitions.
+    Covers window slides, batch shrinks and grows, dense/idle transitions,
+    self-alias refreshes, and cache-pool rebinds.
+    """
+    from tokenspeed.runtime.engine.scheduler_utils import CompactWindowTable
```

### PR #5049 - perf(dsv41): lift the 10.3 arch cap on DeepSeek-V4.1 kernels and add a one-tray recipe

- Link: https://github.com/lightseekorg/tokenspeed/pull/5049
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`; associated commits `f33b7bb5bc0c`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +149/-37, 452 patch lines available.

- `docs/recipes/deepseek-v4-1-flash.md` modified +29/-0 (29 lines); hunks: -15,6 +15,9 @@ speculative decoding, and Engram table settings.; -90,6 +93,32 @@ table:
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deepgemm.py` modified +11/-6 (17 lines); hunks: -259,9 +259,10 @@ def prepare_deepgemm_fp8_weight(; -316,7 +317,7 @@ def prepare_deepgemm_fp8_weight(; symbols: prepare_deepgemm_fp8_weight, deepgemm_mm_fp8_blockscale
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md` modified +5/-5 (10 lines); hunks: -433,18 +433,18 @@ keeps a row's result independent of the batch, and its PDL...; -462,7 +462,7 @@ canonical `[groups * N, K / 32]` weight scales out once for...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +6/-1 (7 lines); hunks: -103,6 +103,11 @@ selected score multisets against the same BF16 input, while...; -315,7 +320,7 @@ E2M1 pairs to FP16 in hardware before scaling and packing th...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/README.md` modified +3/-3 (6 lines); hunks: -94,7 +94,7 @@ MN-major scales, and the FP8 MoE always does.; -105,7 +105,7 @@ PDL and CUDA Graph replay use the same implementation.
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/flash_mla.py` modified +2/-2 (4 lines); hunks: -64,7 +64,7; -540,7 +540,7 @@ def flashmla_selected_attention_fp8(; symbols: flashmla_selected_attention_fp8
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/flashinfer.py` modified +2/-2 (4 lines); hunks: -2456,7 +2456,7 @@ def _call_mxfp4_routed_moe(; -2482,7 +2482,7 @@ def _call_mxfp4_routed_moe(; symbols: _call_mxfp4_routed_moe
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/cute_dsl.py` modified +2/-2 (4 lines); hunks: -33,7 +33,7; -107,7 +107,7 @@ def cute_dsl_quantize_fp8_group128_packed(; symbols: cute_dsl_quantize_fp8_group128_packed

```diff
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -15,6 +15,9 @@ speculative decoding, and Engram table settings.
+  - Vera Rubin: one tray for the
+    [agentic configuration](#serve-agentic-traffic-on-vera-rubin) and access
+    to `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
@@ -90,6 +93,32 @@ table:
+## Serve agentic traffic on Vera Rubin
+The **DSpark, Engram tables in HBM** configuration serves one TP4 engine on a
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/deepgemm.py
@@ -259,9 +259,10 @@ def prepare_deepgemm_fp8_weight(
-        or platform.arch_version in (ArchVersion(10, 0), ArchVersion(10, 3))
+        or platform.arch_version
+        in (ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7))
-        raise ValueError("DeepGEMM dense FP8 requires SM90, SM100 or SM103")
+        raise ValueError("DeepGEMM dense FP8 requires SM90, SM100, SM103 or SM107")
@@ -316,7 +317,7 @@ def prepare_deepgemm_fp8_weight(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md
@@ -433,18 +433,18 @@ keeps a row's result independent of the batch, and its PDL order.
```

### PR #5043 - perf(dsv41): optimize Full indexer scheduling and metadata reuse during prefill

- Link: https://github.com/lightseekorg/tokenspeed/pull/5043
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py`, `test/runtime/test_deepseek_v41_cache.py`; associated commits `f2081d3db5b3`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +351/-41, 625 patch lines available.

- `python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py` modified +22/-5 (27 lines); hunks: -2169,8 +2169,8 @@ def select_global(; -2357,7 +2357,7 @@ def select_global(; symbols: select_global, _split_index_windows
- `test/runtime/test_deepseek_v41_cache.py` modified +57/-7 (64 lines); hunks: -4500,16 +4500,66 @@ def scored(; symbols: scored, test_one_request_full_window_splits_when_logits_exceed_budget, test_full_prefill_packs_one_history_for_multiple_logits_tiles, test_full_prefill_tiles_one_history_without_changing_a_mixed_tail

```diff
diff -- python/tokenspeed/runtime/layers/attention/backends/specific/deepseek_v41.py
@@ -2169,8 +2169,8 @@ def select_global(
-        prefill batches request windows into one index_topk call within the
-        index_logit_rows budget. TP gathers Q/weight once per call.
+        prefill bounds each logits tile by index_logit_rows. A long request
+        can reuse one packed history across tiles. TP gathers Q/weight once per call.
@@ -2357,7 +2357,7 @@ def select_global(
-        # index_topk call covers the index_logit_rows budget. KVP windows stay
diff -- test/runtime/test_deepseek_v41_cache.py
@@ -4500,16 +4500,66 @@ def scored(
-def test_one_request_full_window_splits_when_logits_exceed_budget(monkeypatch):
+def test_full_prefill_packs_one_history_for_multiple_logits_tiles(monkeypatch):
-    # 12000 rows over ~1M history columns is ~24GB of BF16 logits.
-    limit = dsv41.index_logit_rows(backend._index_columns(span, 2))
-    windows = backend._merge_index_windows([(0, 12_000, span)], ratio=2, reindex=False)
-    assert [w[1] - w[0] for w in windows] == [limit, limit, 12_000 - 2 * limit]
```

### PR #5111 - fix(dsv41): size the RoPE table for speculation past the context limit

- Link: https://github.com/lightseekorg/tokenspeed/pull/5111
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `1865188829f7`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +94/-1, 137 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +29/-1 (30 lines); hunks: -247,6 +247,7; -712,7 +713,20 @@ def __init__(self, config, compress_ratio: int):; symbols: __init__, DeepseekV41ForCausalLM, rope_positions, routed_experts_weights_of_layer
- `test/runtime/test_deepseek_v41_model.py` modified +59/-0 (59 lines); hunks: -3685,6 +3685,40 @@ def test_upstream_rope_and_hc_methods():; -5113,6 +5147,31 @@ def _loader_model(monkeypatch, config, rank, device, *, m...; symbols: test_upstream_rope_and_hc_methods, test_rope_tables_cover_speculation_at_the_context_limit, test_cuda_exact_fp8_linear_and_engram_method, _loader_model

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -247,6 +247,7 @@
+from tokenspeed.runtime.utils.server_args import spec_rope_positions
@@ -712,7 +713,20 @@ def __init__(self, config, compress_ratio: int):
-        self.max_positions = config.max_position_embeddings
+        # The kernels index the table by raw position, so it covers the longer of
+        # the checkpoint's context and --max-model-len, plus the positions
+        # speculative decoding writes past it. The frequencies do not depend on
diff -- test/runtime/test_deepseek_v41_model.py
@@ -3685,6 +3685,40 @@ def test_upstream_rope_and_hc_methods():
+@pytest.mark.parametrize("ratio", [0, 1, 2])
+@pytest.mark.parametrize(
+    ("max_model_len", "algorithm", "rows"),
+    [
+        (None, None, 64),
+        (64, "DSPARK", 64 + 4 * 6),
```

### PR #5087 - build(dsv41): pin tokenspeed-deepselect 1.1.0.post20261223 and lift the remaining 10.3 arch caps

- Link: https://github.com/lightseekorg/tokenspeed/pull/5087
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`; associated commits `5dc046792f8b`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +8/-20, 89 patch lines available.

- `docs/recipes/deepseek-v4-1-flash.md` modified +0/-5 (5 lines); hunks: -100,11 +100,6 @@ Vera Rubin tray with up to 16 running requests, mixed prefi...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md` modified +0/-5 (5 lines); hunks: -112,11 +112,6 @@ selected score multisets against the same BF16 input, while...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py` modified +2/-2 (4 lines); hunks: -684,7 +684,7 @@ def _dense_scores(; -924,7 +924,7 @@ def _finish_tile(; symbols: _dense_scores, _finish_tile
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_select.py` modified +2/-2 (4 lines); hunks: -150,7 +150,7 @@ def _candidate_picks(logits, valid_lengths, topk_blocks, blo...; -209,7 +209,7 @@ def _topk_picks(logits, valid_lengths, candidate_blocks, top...; symbols: _candidate_picks, _topk_picks
- `tokenspeed-kernel/python/requirements/cuda-thirdparty.txt` modified +1/-1 (2 lines); hunks: -1,7 +1,7

```diff
diff -- docs/recipes/deepseek-v4-1-flash.md
@@ -100,11 +100,6 @@ Vera Rubin tray with up to 16 running requests, mixed prefill and decode
-These settings and the comparisons below were measured with a
-`tokenspeed-deepselect` build that supports Vera Rubin. The pinned release
-doesn't, so index selection runs on a slower portable kernel, throughput is
-lower, and the best settings may differ.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/README.md
@@ -112,11 +112,6 @@ selected score multisets against the same BF16 input, while model-quality
-The native DeepGEMM indexer and the DeepSelect selectors stay on SM100 and
-SM103: the pinned `tokenspeed-deepselect` wheel has no SM107 cubins, so raising
-their caps makes serving fail at startup. SM107 scores and selects with the
-portable Triton kernels until a wheel with that target is pinned.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/deep_gemm.py
@@ -684,7 +684,7 @@ def _dense_scores(
-        max_arch_version=ArchVersion(10, 3),
+        max_arch_version=ArchVersion(10, 7),
@@ -924,7 +924,7 @@ def _finish_tile(
-        max_arch_version=ArchVersion(10, 3),
```

### PR #5164 - perf(dsv41): canonicalize Engram group shards at load time

- Link: https://github.com/lightseekorg/tokenspeed/pull/5164
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_model.py`; associated commits `0f115dbcb40e`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +127/-30, 291 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +48/-18 (66 lines); hunks: -39,6 +39,8; -79,6 +81,7; symbols: allocate, publish_loaded, load_sharded
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +11/-1 (12 lines); hunks: -5456,7 +5456,17 @@ def initialize_engram(self, tokenizer) -> None:; symbols: initialize_engram, forward
- `test/runtime/test_deepseek_v41_model.py` modified +20/-4 (24 lines); hunks: -5172,20 +5172,36 @@ def test_rope_capacity_warning_uses_the_speculative_tabl...; symbols: test_rope_capacity_warning_uses_the_speculative_table, test_engram_publication_follows_final_dummy_fill, publish
- `docs/recipes/deepseek-v4-1-flash.md` modified +6/-0 (6 lines); hunks: -539,6 +539,12 @@ loads only its own rows from the checkpoint. With

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -39,6 +39,8 @@
+  When every reader uses MXFP8, each owner canonicalizes its rows in place
+  before the group publishes the table.
@@ -79,6 +81,7 @@
+from collections.abc import Iterable
@@ -827,10 +830,25 @@ def allocate(
-    def publish_loaded(self) -> None:
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -5456,7 +5456,17 @@ def initialize_engram(self, tokenizer) -> None:
-        if self.engram_group is not None:
+        if isinstance(self.engram_group, EngramGroup):
+            # Some loaders fill parameters again after post_load_weights.
+            # Only convert immutable shards once those writes are final.
+            self.engram_group.publish_loaded(
+                mxfp8_tables=(
diff -- test/runtime/test_deepseek_v41_model.py
@@ -5172,20 +5172,36 @@ def test_rope_capacity_warning_uses_the_speculative_table(monkeypatch, caplog):
```

### PR #5199 - perf(dsv41): optimize MXFP8 lookups for CUDA Engram groups

- Link: https://github.com/lightseekorg/tokenspeed/pull/5199
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/deepseek_v41_engram.py`; associated commits `ad8e3cefe4a8`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +439/-15, 576 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +7/-0 (7 lines); hunks: -1318,6 +1318,13 @@ def mxfp8_rows(; symbols: mxfp8_rows

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -1318,6 +1318,13 @@ def mxfp8_rows(
+            if self.group is not None:
+                return host_gather.group_mxfp8_row_gather(
+                    self.packed,
+                    indices,
+                    host=self.group.host,
+                    scale_layout=scale_layout,
```

### PR #4978 - feat(dsv41): support sub-engine Engram shard groups via namespaced stores

- Link: https://github.com/lightseekorg/tokenspeed/pull/4978
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/deepseek-v4-1-flash.md`, `python/tokenspeed/runtime/models/deepseek_v41.py`, `python/tokenspeed/runtime/models/deepseek_v41_engram.py`, `test/runtime/test_deepseek_v41_engram.py`; associated commits `c984679737b6`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +115/-6, 223 patch lines available.

- `python/tokenspeed/runtime/models/deepseek_v41_engram.py` modified +10/-2 (12 lines); hunks: -731,6 +731,8 @@ class EngramGroup:; -741,6 +743,7 @@ def __init__(; symbols: EngramGroup, __init__, allocate
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +10/-1 (11 lines); hunks: -5271,8 +5271,17 @@ def __init__(; symbols: __init__
- `test/runtime/test_deepseek_v41_engram.py` modified +23/-0 (23 lines); hunks: -1384,6 +1384,29 @@ def test_engram_group_server_args_take_tcp_stores_and_run...; symbols: test_engram_group_server_args_take_tcp_stores_and_runai_streamer, test_engram_group_server_args_allow_world_size_divisors, test_resolve_engram_host_alloc_follows_the_cli
- `docs/recipes/deepseek-v4-1-flash.md` modified +10/-0 (10 lines); hunks: -524,6 +524,16 @@ or `s3://` checkpoint.

```diff
diff -- python/tokenspeed/runtime/models/deepseek_v41_engram.py
@@ -731,6 +731,8 @@ class EngramGroup:
+        namespace: Optional key prefix isolating disjoint subgroups sharing one
+            store. ``None`` uses the store's root namespace.
@@ -741,6 +743,7 @@ def __init__(
+        namespace: str | None = None,
@@ -751,11 +754,14 @@ def __init__(
+        self.namespace = namespace
diff -- python/tokenspeed/runtime/models/deepseek_v41.py
@@ -5271,8 +5271,17 @@ def __init__(
+                namespace = (
+                    f"group-{mapping.rank // group_size}"
+                    if group_size < mapping.world_size
+                    else None
+                )
-                    group_size, store_path, device, host=host_table
diff -- test/runtime/test_deepseek_v41_engram.py
@@ -1384,6 +1384,29 @@ def test_engram_group_server_args_take_tcp_stores_and_runai_streamer():
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
