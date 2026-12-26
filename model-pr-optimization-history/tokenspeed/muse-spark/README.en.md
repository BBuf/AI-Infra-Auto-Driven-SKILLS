# TokenSpeed Muse Spark Model PR Optimization History

## Reviewed logits layout, 2026-12-07

With attention DP and `--lm-head-tp-size > 1`, a Muse Spark rank owns only a vocabulary shard. The old logits processor used the attention group and sampled from that shard. [TokenSpeed #4209](https://github.com/lightseekorg/tokenspeed/pull/4209) aligns the logits collective with the group that owns the head. Merged 2026-12-04 17:36 UTC, two files, +94/−6. Reviewed the full 126-line diff in `python/tokenspeed/runtime/models/muse_spark.py` and `test/runtime/models/test_muse_spark.py`.

```python
dp_lm_head_tp = mapping.attn.has_dp and mapping.lm_head.has_tp
head = mapping.lm_head if dp_lm_head_tp else mapping.attn
```

`resolve_logits_processor` now takes TP rank, size and process group from `head`, passes the independent attention TP size and selects the DP/LM-head exchange through `dp_lm_head_tp`. With a replicated head the attention-group behavior stays in place.

The upstream CPU test uses Gloo with two DP ranks, attention TP 1, LM-head TP 2 and unequal row counts of 3 and 2. Each rank's full-vocabulary logits must equal its local hidden states times the full weight table and output multiplier. The test disables GPU softcapping. The PR also identifies DFlash2's inherited candidate layout as affected; that path needs its own sampling check. [Pinned logits processor](https://github.com/lightseekorg/tokenspeed/blob/43493ad44cd7ae7246d04e2bff9548f9c23250df/python/tokenspeed/runtime/models/muse_spark.py)

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/recipes/muse-spark-open.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298), [#4794](https://github.com/lightseekorg/tokenspeed/pull/4794), [#4807](https://github.com/lightseekorg/tokenspeed/pull/4807), [#4825](https://github.com/lightseekorg/tokenspeed/pull/4825), [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829), [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846), [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) |
| `python/tokenspeed/runtime/configs/muse_spark_config.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `python/tokenspeed/runtime/models/muse_spark.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2487](https://github.com/lightseekorg/tokenspeed/pull/2487), [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561), [#2562](https://github.com/lightseekorg/tokenspeed/pull/2562), [#2567](https://github.com/lightseekorg/tokenspeed/pull/2567), [#2570](https://github.com/lightseekorg/tokenspeed/pull/2570), [#2572](https://github.com/lightseekorg/tokenspeed/pull/2572), [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633), [#2634](https://github.com/lightseekorg/tokenspeed/pull/2634), [#2635](https://github.com/lightseekorg/tokenspeed/pull/2635), [#2637](https://github.com/lightseekorg/tokenspeed/pull/2637), ... (61 total) |
| `python/tokenspeed/runtime/models/muse_spark_audio.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388) |
| `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280) |
| `python/tokenspeed/runtime/models/muse_spark_monokernel.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3712](https://github.com/lightseekorg/tokenspeed/pull/3712), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `python/tokenspeed/runtime/models/muse_spark_vision.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388) |
| `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#3704](https://github.com/lightseekorg/tokenspeed/pull/3704), [#4685](https://github.com/lightseekorg/tokenspeed/pull/4685) |
| `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` | [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561), [#2685](https://github.com/lightseekorg/tokenspeed/pull/2685), [#2959](https://github.com/lightseekorg/tokenspeed/pull/2959), [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209), [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3704](https://github.com/lightseekorg/tokenspeed/pull/3704), [#4556](https://github.com/lightseekorg/tokenspeed/pull/4556), [#4595](https://github.com/lightseekorg/tokenspeed/pull/4595), [#4685](https://github.com/lightseekorg/tokenspeed/pull/4685) |
| `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` | [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#3704](https://github.com/lightseekorg/tokenspeed/pull/3704), [#4556](https://github.com/lightseekorg/tokenspeed/pull/4556), [#4595](https://github.com/lightseekorg/tokenspeed/pull/4595), [#4685](https://github.com/lightseekorg/tokenspeed/pull/4685) |
| `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3704](https://github.com/lightseekorg/tokenspeed/pull/3704), [#3940](https://github.com/lightseekorg/tokenspeed/pull/3940), [#4264](https://github.com/lightseekorg/tokenspeed/pull/4264), [#4507](https://github.com/lightseekorg/tokenspeed/pull/4507), [#4556](https://github.com/lightseekorg/tokenspeed/pull/4556), [#4687](https://github.com/lightseekorg/tokenspeed/pull/4687) |
| `test/runtime/distributed/test_muse_owned_projections.py` | [#3651](https://github.com/lightseekorg/tokenspeed/pull/3651), [#3694](https://github.com/lightseekorg/tokenspeed/pull/3694), [#3751](https://github.com/lightseekorg/tokenspeed/pull/3751), [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334), [#4450](https://github.com/lightseekorg/tokenspeed/pull/4450) |
| `test/runtime/models/test_muse_spark.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2419](https://github.com/lightseekorg/tokenspeed/pull/2419), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2487](https://github.com/lightseekorg/tokenspeed/pull/2487), [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561), [#2562](https://github.com/lightseekorg/tokenspeed/pull/2562), [#2567](https://github.com/lightseekorg/tokenspeed/pull/2567), [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633), [#2891](https://github.com/lightseekorg/tokenspeed/pull/2891), [#2897](https://github.com/lightseekorg/tokenspeed/pull/2897), [#2900](https://github.com/lightseekorg/tokenspeed/pull/2900), [#2902](https://github.com/lightseekorg/tokenspeed/pull/2902), ... (37 total) |
| `test/runtime/models/test_muse_spark_attention_dp.py` | [#3404](https://github.com/lightseekorg/tokenspeed/pull/3404), [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334), [#4974](https://github.com/lightseekorg/tokenspeed/pull/4974) |
| `test/runtime/models/test_muse_spark_audio.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `test/runtime/models/test_muse_spark_checkpoint.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#3085](https://github.com/lightseekorg/tokenspeed/pull/3085) |
| `test/runtime/models/test_muse_spark_iris.py` | [#3193](https://github.com/lightseekorg/tokenspeed/pull/3193), [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3278](https://github.com/lightseekorg/tokenspeed/pull/3278), [#3286](https://github.com/lightseekorg/tokenspeed/pull/3286), [#3338](https://github.com/lightseekorg/tokenspeed/pull/3338), [#3371](https://github.com/lightseekorg/tokenspeed/pull/3371), [#3644](https://github.com/lightseekorg/tokenspeed/pull/3644), [#3651](https://github.com/lightseekorg/tokenspeed/pull/3651), [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675), [#3683](https://github.com/lightseekorg/tokenspeed/pull/3683), [#3685](https://github.com/lightseekorg/tokenspeed/pull/3685), [#3686](https://github.com/lightseekorg/tokenspeed/pull/3686), ... (18 total) |
| `test/runtime/test_muse_spark_dflash2_monokernel_seam.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3362](https://github.com/lightseekorg/tokenspeed/pull/3362) |
| `test/runtime/test_muse_spark_monokernel_seam.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3712](https://github.com/lightseekorg/tokenspeed/pull/3712) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/README.md` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#4931](https://github.com/lightseekorg/tokenspeed/pull/4931), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/__init__.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986), [#4539](https://github.com/lightseekorg/tokenspeed/pull/4539), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attn_tail.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/dims.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_attn.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_context.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_head.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_layer.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_mlp.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#4539](https://github.com/lightseekorg/tokenspeed/pull/4539), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_pool.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_route.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_tail.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/puts.py` | [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/qkvg.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/stuck_report.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/weights.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/README.md` | [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933), [#4924](https://github.com/lightseekorg/tokenspeed/pull/4924) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696), [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696), [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/layernorm.json` | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696), [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696), [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/monokernel/README.md` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#4924](https://github.com/lightseekorg/tokenspeed/pull/4924) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/monokernel/draft_head_bench.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/monokernel/draft_layer_bench.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/monokernel/layer_bench.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696), [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) |
| `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/muse_spark_monokernel.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/muse_spark_monokernel_gluon.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561), [#2562](https://github.com/lightseekorg/tokenspeed/pull/2562), [#2564](https://github.com/lightseekorg/tokenspeed/pull/2564), [#2565](https://github.com/lightseekorg/tokenspeed/pull/2565), [#2566](https://github.com/lightseekorg/tokenspeed/pull/2566), [#2570](https://github.com/lightseekorg/tokenspeed/pull/2570), [#2571](https://github.com/lightseekorg/tokenspeed/pull/2571), [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633), [#2637](https://github.com/lightseekorg/tokenspeed/pull/2637), [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732), ... (31 total) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732), [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120), [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268), [#4597](https://github.com/lightseekorg/tokenspeed/pull/4597), [#4735](https://github.com/lightseekorg/tokenspeed/pull/4735) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732), [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268), [#3685](https://github.com/lightseekorg/tokenspeed/pull/3685), [#3693](https://github.com/lightseekorg/tokenspeed/pull/3693), [#4122](https://github.com/lightseekorg/tokenspeed/pull/4122), [#4597](https://github.com/lightseekorg/tokenspeed/pull/4597) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2566](https://github.com/lightseekorg/tokenspeed/pull/2566), [#2569](https://github.com/lightseekorg/tokenspeed/pull/2569), [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732), [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120), [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268), [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675), [#3772](https://github.com/lightseekorg/tokenspeed/pull/3772), [#3800](https://github.com/lightseekorg/tokenspeed/pull/3800), [#4736](https://github.com/lightseekorg/tokenspeed/pull/4736) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` | [#2902](https://github.com/lightseekorg/tokenspeed/pull/2902), [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` | [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633), [#2637](https://github.com/lightseekorg/tokenspeed/pull/2637), [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388), [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449), [#2564](https://github.com/lightseekorg/tokenspeed/pull/2564), [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732), [#2901](https://github.com/lightseekorg/tokenspeed/pull/2901), [#2903](https://github.com/lightseekorg/tokenspeed/pull/2903), [#2957](https://github.com/lightseekorg/tokenspeed/pull/2957), [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268), [#3685](https://github.com/lightseekorg/tokenspeed/pull/3685), [#4816](https://github.com/lightseekorg/tokenspeed/pull/4816) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/__init__.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/README.md` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#4924](https://github.com/lightseekorg/tokenspeed/pull/4924) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986) |
| `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/gluon.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#3947](https://github.com/lightseekorg/tokenspeed/pull/3947) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py` | [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attn_tail_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_comb_ss3.py` | [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_context_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_head_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_mlp_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_experts_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_lane_slot.py` | [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_launch_metadata.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#3459](https://github.com/lightseekorg/tokenspeed/pull/3459), [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908), [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986), [#4896](https://github.com/lightseekorg/tokenspeed/pull/4896), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_pool_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_qkvg_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280), [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_route_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366), [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) |
| `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_slots_gfx950.py` | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233), [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908), [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) |
| ... | 4 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 129
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 129
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-16 | [#2388](https://github.com/lightseekorg/tokenspeed/pull/2388) | merged | feat(models): add Muse Spark Open support | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_vision.py` |
| 2026-10-16 | [#2449](https://github.com/lightseekorg/tokenspeed/pull/2449) | merged | feat(amd): Enable Muse Spark TP8/EP8 optimizations | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-17 | [#2419](https://github.com/lightseekorg/tokenspeed/pull/2419) | merged | serve: Muse Spark through the gateway's Symphony parser, xgrammar by default | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/configs/model_config.py`, `python/tokenspeed/cli/serve_smg.py` |
| 2026-10-18 | [#2487](https://github.com/lightseekorg/tokenspeed/pull/2487) | merged | perf(models): publish Muse multi-token projection blocks without a strided copy | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-10-24 | [#2561](https://github.com/lightseekorg/tokenspeed/pull/2561) | merged | feat(amd): enable Muse Spark TP8 with EP1 using Iris collectives | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-24 | [#2562](https://github.com/lightseekorg/tokenspeed/pull/2562) | merged | perf(amd): let experts directly write to iris reduce scatter buffer in muse spark tp8/ep1 | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-24 | [#2564](https://github.com/lightseekorg/tokenspeed/pull/2564) | merged | perf(amd): optimize iris lamport fused post-expert normalization + all reduce for skinny shapes | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-10-25 | [#2565](https://github.com/lightseekorg/tokenspeed/pull/2565) | merged | perf(amd): implement iris lamport all gather + rmsnorm + mxfp4 quantize | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-10-25 | [#2566](https://github.com/lightseekorg/tokenspeed/pull/2566) | merged | perf(amd): optimize muse spark fused iris lamport + attntail AR for skinny shapes | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-10-25 | [#2567](https://github.com/lightseekorg/tokenspeed/pull/2567) | merged | perf(amd): serve Muse Spark TP8 decode GEMMs with Gluon kernels on gfx950 | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-10-25 | [#2685](https://github.com/lightseekorg/tokenspeed/pull/2685) | merged | ci: run the amd muse spark eval per-commit | `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` |
| 2026-10-25 | [#2569](https://github.com/lightseekorg/tokenspeed/pull/2569) | merged | perf(amd): optimize iris lamport polling globally | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` |
| 2026-10-25 | [#2570](https://github.com/lightseekorg/tokenspeed/pull/2570) | merged | perf(amd): drop staging copies from MXFP4 scales, BF16 routes and the router | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-25 | [#2696](https://github.com/lightseekorg/tokenspeed/pull/2696) | merged | bench(kernel): benchmark Muse Spark kernels on gfx950 | `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` |
| 2026-10-25 | [#2571](https://github.com/lightseekorg/tokenspeed/pull/2571) | merged | perf(amd): cap Muse Spark's fused routed Lamport at 32 rows on EP8 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-10-25 | [#2572](https://github.com/lightseekorg/tokenspeed/pull/2572) | merged | perf(amd): add Gluon BF16 expert-route kernels for gfx950 | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-26 | [#2633](https://github.com/lightseekorg/tokenspeed/pull/2633) | merged | perf(amd): implement muse spark fused gemv + iris lamport all gather + post-expert norm | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` |
| 2026-10-26 | [#2634](https://github.com/lightseekorg/tokenspeed/pull/2634) | merged | perf(amd): implement muse spark fused gated rmsnorm + o_proj gemv | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-10-26 | [#2635](https://github.com/lightseekorg/tokenspeed/pull/2635) | merged | perf(amd): run muse spark decode router in the main stream | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-10-26 | [#2637](https://github.com/lightseekorg/tokenspeed/pull/2637) | merged | perf(amd): optimize muse spark fused gemv + iris lamport all gather for 2-8 decode rows | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` |
| 2026-10-27 | [#2743](https://github.com/lightseekorg/tokenspeed/pull/2743) | merged | ci(amd): organize architecture tests and scope MI350/MI450 coverage | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` |
| 2026-10-29 | [#2732](https://github.com/lightseekorg/tokenspeed/pull/2732) | merged | refactor(amd): select split vector-memory waits through Iris policy | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` |
| 2026-10-31 | [#2843](https://github.com/lightseekorg/tokenspeed/pull/2843) | merged | cleanup(models): remove dead code from the model definitions | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-03 | [#2891](https://github.com/lightseekorg/tokenspeed/pull/2891) | merged | feat(muse): serve Muse Spark with a DFlash2 draft | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-03 | [#2959](https://github.com/lightseekorg/tokenspeed/pull/2959) | merged | ci: raise the max_tokens of the Kimi-K3 and Muse Spark TP8/EP1 AIME26 evals | `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` |
| 2026-11-05 | [#3022](https://github.com/lightseekorg/tokenspeed/pull/3022) | merged | refactor(models): run MiniMax-M3's final norm on CommManager | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-05 | [#3079](https://github.com/lightseekorg/tokenspeed/pull/3079) | merged | refactor(models): run every decoder layer on CommManager | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/base/compiler.py`, `python/tokenspeed/runtime/models/base/comm_ops.py` |
| 2026-11-06 | [#3085](https://github.com/lightseekorg/tokenspeed/pull/3085) | merged | fix(test): parse the cached Muse Spark checkpoint with its own quantization format | `test/runtime/models/test_muse_spark_checkpoint.py` |
| 2026-11-06 | [#2897](https://github.com/lightseekorg/tokenspeed/pull/2897) | merged | fix(amd): make gfx950 mha attention over fp8 caches accurate and faster | `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` |
| 2026-11-06 | [#2900](https://github.com/lightseekorg/tokenspeed/pull/2900) | merged | perf(muse): cut copies and RCCL fallbacks from Muse Spark communication | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-06 | [#2901](https://github.com/lightseekorg/tokenspeed/pull/2901) | merged | perf(amd): reduce Muse expert TP8 routes on their token owners | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-06 | [#2902](https://github.com/lightseekorg/tokenspeed/pull/2902) | merged | perf(amd): split Muse expert TP8 prefill down projection by columns | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-06 | [#2903](https://github.com/lightseekorg/tokenspeed/pull/2903) | merged | perf(amd): fuse the Muse expert TP8 decode route all-reduce and norm | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-06 | [#2957](https://github.com/lightseekorg/tokenspeed/pull/2957) | merged | fix(amd): wait for every wave's stores to reach L2 before a release | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-07 | [#3120](https://github.com/lightseekorg/tokenspeed/pull/3120) | merged | perf(amd): fuse muse spark's decode layer boundaries into fewer launches | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-08 | [#3155](https://github.com/lightseekorg/tokenspeed/pull/3155) | merged | refactor(amd): split extern intrinsics into per-category libraries | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-08 | [#3122](https://github.com/lightseekorg/tokenspeed/pull/3122) | merged | perf(spec): shorten the dflash2 draft step and keep sampling vocab-sharded | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/layers/quantization/__init__.py` |
| 2026-11-08 | [#3118](https://github.com/lightseekorg/tokenspeed/pull/3118) | merged | fix: close warmup gaps and gate gfx950 inline asm | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-08 | [#3193](https://github.com/lightseekorg/tokenspeed/pull/3193) | merged | ci: skip kernel unit tests for runtime-only pull requests | `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `python/tokenspeed/runtime/layers/dense/nvfp4.py` |
| 2026-11-09 | [#3209](https://github.com/lightseekorg/tokenspeed/pull/3209) | merged | ci: skip a model's tasks when a pull request changes only other models | `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` |
| 2026-11-10 | [#3098](https://github.com/lightseekorg/tokenspeed/pull/3098) | merged | feat(lm-head): support tensor parallel heads across attention DP groups | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-10 | [#3268](https://github.com/lightseekorg/tokenspeed/pull/3268) | merged | refactor(amd): replace inline-asm waits, votes and scans with LLVM intrinsics | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` |
| 2026-11-11 | [#3278](https://github.com/lightseekorg/tokenspeed/pull/3278) | merged | perf(muse-spark): let the mailbox consumers store this rank's block | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py` |
| 2026-11-11 | [#3286](https://github.com/lightseekorg/tokenspeed/pull/3286) | merged | perf(muse-spark): all-reduce the MoE tail inside the routed-sum kernel | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-12 | [#3233](https://github.com/lightseekorg/tokenspeed/pull/3233) | merged | feat(monokernel): Muse Spark single-request decode monokernels on gfx950 | `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-12 | [#3366](https://github.com/lightseekorg/tokenspeed/pull/3366) | merged | ci(monokernel): run the monokernel cross-GPU unit tests on two GPUs | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py` |
| 2026-11-13 | [#3371](https://github.com/lightseekorg/tokenspeed/pull/3371) | merged | feat(model): day 0 support for Inkling 2 Small | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/inkling2.py`, `python/tokenspeed/runtime/models/inkling2_mtp.py` |
| 2026-11-13 | [#3338](https://github.com/lightseekorg/tokenspeed/pull/3338) | merged | perf(muse-spark): run the BF16 expert layers through MoELayer | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py` |
| 2026-11-14 | [#3409](https://github.com/lightseekorg/tokenspeed/pull/3409) | merged | test(muse_spark): give the norm finite values before comparing | `test/runtime/models/test_muse_spark.py` |
| 2026-11-14 | [#3082](https://github.com/lightseekorg/tokenspeed/pull/3082) | merged | feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py`, `python/tokenspeed/runtime/models/glm5.py` |
| 2026-11-15 | [#3443](https://github.com/lightseekorg/tokenspeed/pull/3443) | merged | perf(muse_spark): own token rows over NCCL in large NVIDIA prefill steps | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-15 | [#3404](https://github.com/lightseekorg/tokenspeed/pull/3404) | merged | feat(amd): serve Muse Spark with attention DP8 and Gluon Petit MegaMoE | `test/runtime/models/test_muse_spark_attention_dp.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-15 | [#3459](https://github.com/lightseekorg/tokenspeed/pull/3459) | merged | perf(muse_spark): store sharded projections straight into rank-major mailboxes | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-16 | [#3469](https://github.com/lightseekorg/tokenspeed/pull/3469) | merged | perf(muse_spark): gather sharded projections through their mailboxes up to 512 rows | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-16 | [#3362](https://github.com/lightseekorg/tokenspeed/pull/3362) | merged | feat(pd): decode-extra-slots | `test/runtime/test_muse_spark_dflash2_monokernel_seam.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py`, `python/tokenspeed/runtime/layers/attention/configs/base.py` |
| 2026-11-16 | [#3280](https://github.com/lightseekorg/tokenspeed/pull/3280) | merged | feat(monokernel): Muse Spark monokernels serve two requests a launch | `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-18 | [#3597](https://github.com/lightseekorg/tokenspeed/pull/3597) | merged | cleanup(runtime): remove unreferenced layer and model code | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-19 | [#3644](https://github.com/lightseekorg/tokenspeed/pull/3644) | merged | perf(muse): overlap owned-row gathers with their projections on the copy engine | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py` |
| 2026-11-20 | [#3651](https://github.com/lightseekorg/tokenspeed/pull/3651) | merged | refactor(comm): add gather and scatter projections for owner rows | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py` |
| 2026-11-20 | [#3662](https://github.com/lightseekorg/tokenspeed/pull/3662) | merged | perf(comm): fuse scatter projections' GEMM with their reduce-scatter | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-20 | [#3675](https://github.com/lightseekorg/tokenspeed/pull/3675) | merged | perf(muse-spark): gfx950 decode gates its output in the kernel; TP4 Lamport two-shot | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-11-20 | [#3678](https://github.com/lightseekorg/tokenspeed/pull/3678) | merged | perf(muse-spark): wide MXFP4 MoE prefill tiles and regrouped decode route tiles on gfx950 | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` |
| 2026-11-20 | [#3679](https://github.com/lightseekorg/tokenspeed/pull/3679) | merged | fix(amd): MXFP4 MoE GEMMs compile once across token counts; scale reader in the Iris tests | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` |
| 2026-11-20 | [#3683](https://github.com/lightseekorg/tokenspeed/pull/3683) | merged | perf(muse-spark): fused pre-expert gather serves up to 320 rows on gfx950 | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-11-21 | [#3690](https://github.com/lightseekorg/tokenspeed/pull/3690) | merged | perf(amd): gfx950 router launches and the Iris column gather compile their variants at startup | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-21 | [#3685](https://github.com/lightseekorg/tokenspeed/pull/3685) | merged | feat(muse-spark): int8-block16 payloads for the owned-row prefill collectives | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-11-21 | [#3686](https://github.com/lightseekorg/tokenspeed/pull/3686) | merged | feat(muse-spark): owned rows follow the prefill chunk size on gfx950 | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-11-21 | [#3693](https://github.com/lightseekorg/tokenspeed/pull/3693) | merged | feat(muse-spark): owned attention output via heads all-to-all | `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-21 | [#3704](https://github.com/lightseekorg/tokenspeed/pull/3704) | merged | perf(amd): one compiled binary per KV-arena kernel; no compile on the first decode graph replay | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`, `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` |
| 2026-11-21 | [#3694](https://github.com/lightseekorg/tokenspeed/pull/3694) | merged | feat: add cache recovery observations and bounded debug retractions | `test/runtime/distributed/test_muse_owned_projections.py`, `python/tokenspeed/runtime/entrypoints/engine.py`, `tokenspeed-engine/crates/ts-host/src/cache_events.rs` |
| 2026-11-22 | [#3668](https://github.com/lightseekorg/tokenspeed/pull/3668) | merged | perf(comm): store transpose projections' outputs in their owners' rows | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-22 | [#3711](https://github.com/lightseekorg/tokenspeed/pull/3711) | merged | perf(amd): BF16 Gluon GEMMs for the Muse Spark pre-expert projection at 9-128 rows on gfx950 | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-23 | [#3712](https://github.com/lightseekorg/tokenspeed/pull/3712) | merged | feat(muse-spark): FP8 QKV projection in decode on gfx950 (--dense-fp8-small-m qkv) | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_monokernel.py` |
| 2026-11-23 | [#3527](https://github.com/lightseekorg/tokenspeed/pull/3527) | merged | feat: enable projection TP for Kimi-K3.1 DSA | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-23 | [#3730](https://github.com/lightseekorg/tokenspeed/pull/3730) | merged | fix(attention): hold the output gate without pinning it in prefill graphs | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-24 | [#3749](https://github.com/lightseekorg/tokenspeed/pull/3749) | merged | perf(muse-spark): own NVIDIA forward rows from 2048 tokens | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-11-25 | [#3751](https://github.com/lightseekorg/tokenspeed/pull/3751) | merged | fix(client): close local streams on explicit cancellation | `test/runtime/distributed/test_muse_owned_projections.py`, `tokenspeed-engine/crates/ts-py/src/tests.rs`, `tokenspeed-engine/crates/ts-client/src/client.rs` |
| 2026-11-26 | [#3667](https://github.com/lightseekorg/tokenspeed/pull/3667) | merged | feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/qwen3.py`, `python/tokenspeed/runtime/models/base/causal_lm.py` |
| 2026-11-28 | [#3908](https://github.com/lightseekorg/tokenspeed/pull/3908) | merged | test(amd): trim low-value AMD kernel tests | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py` |
| 2026-11-28 | [#3933](https://github.com/lightseekorg/tokenspeed/pull/3933) | merged | ci(amd-kernel): Retune Muse Spark gfx950 benchmarks to AgentX shapes | `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` |
| 2026-11-28 | [#3940](https://github.com/lightseekorg/tokenspeed/pull/3940) | merged | ci(amd): tighten the gfx950 monokernel perf gates | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` |
| 2026-11-29 | [#3947](https://github.com/lightseekorg/tokenspeed/pull/3947) | merged | refactor(amd): drop dead gfx950 and gfx1250 kernel code | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/weight_preprocess.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/projection.py` |
| 2026-11-30 | [#3986](https://github.com/lightseekorg/tokenspeed/pull/3986) | merged | refactor(cache): use int64 token write slots across backends | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py` |
| 2026-12-03 | [#3800](https://github.com/lightseekorg/tokenspeed/pull/3800) | merged | perf(muse-spark): the TP4 attention two-shot all-reduce runs the layer boundary in the same launch | `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-12-04 | [#4209](https://github.com/lightseekorg/tokenspeed/pull/4209) | merged | fix(muse): read a vocab-sharded LM head over its group under attention DP | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-04 | [#4122](https://github.com/lightseekorg/tokenspeed/pull/4122) | merged | perf(muse-spark): owners keep the attention output gate in the QKVG all-to-all | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-12-05 | [#2930](https://github.com/lightseekorg/tokenspeed/pull/2930) | merged | feat(iris): Lamport all-reduces, producer-direct and column gathers on gfx1250 | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-12-05 | [#3772](https://github.com/lightseekorg/tokenspeed/pull/3772) | merged | feat(amd): Gluon draft-tree decode over BF16 and FP8 E4M3 KV on gfx950 | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` |
| 2026-12-06 | [#4264](https://github.com/lightseekorg/tokenspeed/pull/4264) | merged | ci: move Muse Spark benchmark to the MI350 8-GPU bench runner | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/muse-spark-open.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/muse-spark-open.md` |
| 2026-12-07 | [#4071](https://github.com/lightseekorg/tokenspeed/pull/4071) | merged | perf(amd): size Gluon Petit's per-rank token capacity from the server | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-07 | [#4334](https://github.com/lightseekorg/tokenspeed/pull/4334) | merged | ci: run multi-process runtime tests one at a time | `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_attention_dp.py`, `test/runtime/models/test_muse_spark_iris.py` |
| 2026-12-09 | [#3894](https://github.com/lightseekorg/tokenspeed/pull/3894) | merged | perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-09 | [#4411](https://github.com/lightseekorg/tokenspeed/pull/4411) | merged | feat(cache): a sliding block draft keeps its window in a group of its own | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/ordinary.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` |
| 2026-12-09 | [#4303](https://github.com/lightseekorg/tokenspeed/pull/4303) | merged | feat(moe): add an opt-in SM107 NVFP4 CuTe FC1 | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-12-10 | [#4507](https://github.com/lightseekorg/tokenspeed/pull/4507) | merged | ci: run the AMD MI350 model performance tests in a perf-test stage | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` |
| 2026-12-11 | [#4519](https://github.com/lightseekorg/tokenspeed/pull/4519) | merged | fix: preserve batch invariance in speculative sampling | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/layers/paged_attention.py`, `python/tokenspeed/runtime/models/inkling2_mtp.py` |
| 2026-12-11 | [#4539](https://github.com/lightseekorg/tokenspeed/pull/4539) | merged | refactor(kernel): use gl.amd.cdna4.async_copy directly | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` |
| 2026-12-12 | [#4450](https://github.com/lightseekorg/tokenspeed/pull/4450) | merged | feat(model): serve Amazon Ergo MXFP4, BF16, and DSpark | `test/runtime/distributed/test_muse_owned_projections.py`, `python/tokenspeed/runtime/models/ergo.py`, `python/tokenspeed/runtime/models/ergo_moe.py` |
| 2026-12-12 | [#4556](https://github.com/lightseekorg/tokenspeed/pull/4556) | merged | ci(amd): run the 8-GPU evals and perf gates on the MI355X 8-GPU pool | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` |
| 2026-12-12 | [#4595](https://github.com/lightseekorg/tokenspeed/pull/4595) | merged | ci(amd): run AMD performance jobs on MI355X and 8-GPU evals on MI350X | `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` |
| 2026-12-13 | [#4597](https://github.com/lightseekorg/tokenspeed/pull/4597) | merged | perf(amd): iris row copies issue every peer load before the first store | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` |
| 2026-12-13 | [#4598](https://github.com/lightseekorg/tokenspeed/pull/4598) | merged | perf(amd): iris two-shot pull all-reduce gathers every peer before storing | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_reduce.py` |
| 2026-12-13 | [#4578](https://github.com/lightseekorg/tokenspeed/pull/4578) | merged | perf(dsv41): fuse the gfx950 decode MoE preparation, shared expert and wo_a launches | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `python/tokenspeed/runtime/models/deepseek_v41_moe.py`, `python/tokenspeed/runtime/models/deepseek_v41.py` |
| 2026-12-14 | [#4601](https://github.com/lightseekorg/tokenspeed/pull/4601) | merged | refactor(models): run the Qwen3.5 and Qwen3-Omni backbones on the base loop | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-14 | [#4651](https://github.com/lightseekorg/tokenspeed/pull/4651) | merged | fix(muse): gather the final draft capture by the last layer's layout | `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-12-14 | [#4687](https://github.com/lightseekorg/tokenspeed/pull/4687) | merged | ci(amd): run the MI350 perf tests in model-test again | `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` |
| 2026-12-15 | [#4676](https://github.com/lightseekorg/tokenspeed/pull/4676) | merged | perf(dsv41): overlap the MoE shared expert with routing under HIP graphs | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-15 | [#4706](https://github.com/lightseekorg/tokenspeed/pull/4706) | merged | Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs" | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-16 | [#4736](https://github.com/lightseekorg/tokenspeed/pull/4736) | merged | perf(amd): sliding decode split merge without a per-split L2 write-back | `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` |
| 2026-12-17 | [#4794](https://github.com/lightseekorg/tokenspeed/pull/4794) | merged | build(deps): pin tokenspeed-smg 1.18.0.post20261217 and matching gRPC packages | `docs/recipes/muse-spark-open.md`, `python/tokenspeed/runtime/grammar/reasoning_structural_tag.py`, `python/tokenspeed/cli/serve_smg.py` |
| 2026-12-17 | [#4816](https://github.com/lightseekorg/tokenspeed/pull/4816) | merged | refactor(amd): drop Iris waits that release atomics now cover | `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` |
| 2026-12-18 | [#4825](https://github.com/lightseekorg/tokenspeed/pull/4825) | merged | docs(recipes): follow the InferenceX recipes for MI355X launch commands | `docs/recipes/muse-spark-open.md` |
| 2026-12-18 | [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829) | merged | docs(recipes): state shared builder and MI355X guidance once | `docs/recipes/muse-spark-open.md` |
| 2026-12-18 | [#4685](https://github.com/lightseekorg/tokenspeed/pull/4685) | merged | ci(amd): move MI350X tasks to amd-mi350- gpu labels | `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` |
| 2026-12-18 | [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846) | merged | docs(recipes): restructure the model recipes and state shared guidance once | `docs/recipes/muse-spark-open.md` |
| 2026-12-18 | [#4735](https://github.com/lightseekorg/tokenspeed/pull/4735) | merged | perf(muse-spark): owned decode collectives skip their exit waits | `test/runtime/models/test_muse_spark_iris.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py` |
| 2026-12-18 | [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) | merged | docs: align page titles and headings | `docs/recipes/muse-spark-open.md` |
| 2026-12-18 | [#4807](https://github.com/lightseekorg/tokenspeed/pull/4807) | merged | fix(sampling): preserve draft distributions across PD and unify chain rejection sampling | `docs/recipes/muse-spark-open.md`, `python/tokenspeed/runtime/execution/model_executor.py`, `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` |
| 2026-12-18 | [#4896](https://github.com/lightseekorg/tokenspeed/pull/4896) | merged | test(amd): trim excessive kernel test combinations to cut CI time | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` |
| 2026-12-19 | [#4923](https://github.com/lightseekorg/tokenspeed/pull/4923) | merged | refactor(amd): drop dead code from the AMD kernels | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_mlp.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` |
| 2026-12-19 | [#4924](https://github.com/lightseekorg/tokenspeed/pull/4924) | merged | docs(kernel): improve readability and consistency | `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/msa/cute/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/conv/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/README.md` |
| 2026-12-19 | [#4931](https://github.com/lightseekorg/tokenspeed/pull/4931) | merged | docs(amd): improve readability and consistency | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md`, `tokenspeed-kernel-amd/README.md` |
| 2026-12-20 | [#4974](https://github.com/lightseekorg/tokenspeed/pull/4974) | merged | test(runtime): start spawned ranks from a file rendezvous instead of a probed port | `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/models/test_muse_spark_attention_dp.py` |
| 2026-12-22 | [#4850](https://github.com/lightseekorg/tokenspeed/pull/4850) | merged | feat(moe): add NemoChonk latent MoE, ClampedRelu2 experts and MXFP8/MXFP4 quantization | `test/runtime/models/test_muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` |
| 2026-12-23 | [#4444](https://github.com/lightseekorg/tokenspeed/pull/4444) | merged | refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors | `python/tokenspeed/runtime/models/muse_spark.py` |
| 2026-12-23 | [#5051](https://github.com/lightseekorg/tokenspeed/pull/5051) | merged | feat(monokernel): fixed regions, zero-sentinel words and branch-free puts | `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_pool_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_route_gfx950.py` |
| 2026-12-24 | [#5052](https://github.com/lightseekorg/tokenspeed/pull/5052) | merged | perf(monokernel): Muse Spark zero-sentinel handoffs and one-round attention | `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` |

## Per-PR Diff Audit Cards

### PR #2388 - feat(models): add Muse Spark Open support

- Link: https://github.com/lightseekorg/tokenspeed/pull/2388
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/muse_spark_config.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_audio.py`, `python/tokenspeed/runtime/models/muse_spark_vision.py`, `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` and 13 files; associated commits `3d44d6e9d65d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 138 files, +21843/-1195, 26528 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` added +2405/-0 (2405 lines); hunks: -0,0 +1,2405; symbols: _acquire_all_reduce_output, _muse_all_reduce, _gemm_dispatch_required, _MuseGatheredLinear, touching `_acquire_all_reduce_output, _muse_all_reduce, _gemm_dispatch_required`; `test/runtime/models/test_muse_spark.py` added +1475/-0 (1475 lines); hunks: -0,0 +1,1475; symbols: bf16_default_dtype, _layer_types, _text_config, _vision_config, touching `bf16_default_dtype, _layer_types, _text_config`; `python/tokenspeed/runtime/models/muse_spark_vision.py` added +622/-0 (622 lines); hunks: -0,0 +1,622; symbols: MuseSparkVisionConfig, from_dict, rope_frequencies, apply_complex_rope, touching `MuseSparkVisionConfig, from_dict, rope_frequencies`; `python/tokenspeed/runtime/models/muse_spark_audio.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: MuseSparkAudioPatchEmbedder, __init__, forward, MuseSparkAudioCausalConv, touching `MuseSparkAudioPatchEmbedder, __init__, forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` added +2405/-0 (2405 lines); hunks: -0,0 +1,2405; symbols: _acquire_all_reduce_output, _muse_all_reduce, _gemm_dispatch_required, _MuseGatheredLinear
  - `test/runtime/models/test_muse_spark.py` added +1475/-0 (1475 lines); hunks: -0,0 +1,1475; symbols: bf16_default_dtype, _layer_types, _text_config, _vision_config
  - `python/tokenspeed/runtime/models/muse_spark_vision.py` added +622/-0 (622 lines); hunks: -0,0 +1,622; symbols: MuseSparkVisionConfig, from_dict, rope_frequencies, apply_complex_rope
  - `python/tokenspeed/runtime/models/muse_spark_audio.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: MuseSparkAudioPatchEmbedder, __init__, forward, MuseSparkAudioCausalConv
  - `test/runtime/models/test_muse_spark_checkpoint.py` added +208/-0 (208 lines); hunks: -0,0 +1,208; symbols: _single_rank_mapping, _snapshot, _raw_config, _checkpoint_tensor_names
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -0,0 +1,2405 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_muse_spark.py
@@ -0,0 +1,1475 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/muse_spark_vision.py
@@ -0,0 +1,622 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` added +2405/-0; `python/tokenspeed/runtime/models/muse_spark_vision.py` added +622/-0; `python/tokenspeed/runtime/models/muse_spark_audio.py` added +210/-0; `python/tokenspeed/runtime/configs/muse_spark_config.py` added +162/-0; `python/tokenspeed/runtime/configs/__init__.py` modified +2/-0
  - tests: `test/runtime/models/test_muse_spark.py` added +1475/-0; `test/runtime/models/test_muse_spark_checkpoint.py` added +208/-0; `test/runtime/models/test_muse_spark_audio.py` added +192/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_checkpoint.py`, `test/runtime/models/test_muse_spark_audio.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2449 - feat(amd): Enable Muse Spark TP8/EP8 optimizations

- Link: https://github.com/lightseekorg/tokenspeed/pull/2449
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` and 8 files; associated commits `050ca7256d2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +795/-508, 3122 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +33/-19 (52 lines); hunks: -794,8 +794,9 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prol...; -804,8 +805,9 @@ def test_owned_attention_stores_prepared_rows_once(; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, test_attention_output_preserves_dense_projection, touching `test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, test_attention_output_preserves_dense_projection`; `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-8 (21 lines); hunks: -157,7 +157,7 @@ def _muse_all_reduce(; -193,7 +193,7 @@ def __init__(; symbols: _muse_all_reduce, __init__, forward, _can_use_owned_rows, touching `_muse_all_reduce, __init__, forward`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +109/-59 (168 lines); hunks: -97,18 +97,26 @@ def _column_all_gather_worker(rank, world_size, device):; -147,10 +155,13 @@ def run():; symbols: _column_all_gather_worker, run, _logical_cdna4_scales, _check_all_reduce_routed_rmsnorm_sum, touching `_column_all_gather_worker, run, _logical_cdna4_scales`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +68/-87 (155 lines); hunks: -29,14 +29,14; -61,6 +61,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum_tp4(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum_tp4, iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, touching `iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum_tp4, iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +33/-19 (52 lines); hunks: -794,8 +794,9 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prol...; -804,8 +805,9 @@ def test_owned_attention_stores_prepared_rows_once(; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, test_attention_output_preserves_dense_projection
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-8 (21 lines); hunks: -157,7 +157,7 @@ def _muse_all_reduce(; -193,7 +193,7 @@ def __init__(; symbols: _muse_all_reduce, __init__, forward, _can_use_owned_rows
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +109/-59 (168 lines); hunks: -97,18 +97,26 @@ def _column_all_gather_worker(rank, world_size, device):; -147,10 +155,13 @@ def run():; symbols: _column_all_gather_worker, run, _logical_cdna4_scales, _check_all_reduce_routed_rmsnorm_sum
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +68/-87 (155 lines); hunks: -29,14 +29,14; -61,6 +61,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum_tp4(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum_tp4, iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +88/-65 (153 lines); hunks: -19,7 +19,7; -34,14 +34,14; symbols: MuseIrisState, heap_bytes, __init__
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -794,8 +794,9 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prologue(
+@pytest.mark.parametrize("world_size", [4, 8])
-    monkeypatch: pytest.MonkeyPatch, with_rope: bool
+    monkeypatch: pytest.MonkeyPatch, with_rope: bool, world_size: int
@@ -804,8 +805,9 @@ def test_owned_attention_stores_prepared_rows_once(
-    rows, head_dim, heads, kv_heads = 2049, 64, 32, 4
+    rows, head_dim, heads, kv_heads = 2049, 64, 128 // world_size, 16 // world_size
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -157,7 +157,7 @@ def _muse_all_reduce(
-            and tensor.numel() % 32 == 0
+            and tensor.numel() % (iris.world_size * 8) == 0
@@ -193,7 +193,7 @@ def __init__(
-            and len(tp_group) == 4
+            and len(tp_group) in (4, 8)
@@ -709,7 +709,8 @@ def __init__(
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -97,18 +97,26 @@ def _column_all_gather_worker(rank, world_size, device):
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +33/-19; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +109/-59; `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` added +63/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-8; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +68/-87; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +88/-65; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +72/-40; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +39/-29
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2419 - serve: Muse Spark through the gateway's Symphony parser, xgrammar by default

- Link: https://github.com/lightseekorg/tokenspeed/pull/2419
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `b45eecf5d7b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +249/-6, 389 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +5/-1 (6 lines); hunks: -44,7 +44,7; -247,6 +247,10 @@ def test_muse_spark_architecture_is_multimodal() -> None:; symbols: test_muse_spark_architecture_is_multimodal, test_muse_spark_architecture_is_an_audio_model, test_muse_spark_config_groups_the_attention_pattern_into_caches, touching `test_muse_spark_architecture_is_multimodal, test_muse_spark_architecture_is_an_audio_model, test_muse_spark_config_groups_the_attention_pattern_into_caches`; `python/tokenspeed/runtime/configs/model_config.py` modified +1/-0 (1 lines); hunks: -1320,6 +1320,7 @@ def is_audio_model(model_architectures: list[str] | None):; symbols: is_audio_model, touching `is_audio_model`; `python/tokenspeed/cli/serve_smg.py` modified +46/-0 (46 lines); hunks: -29,6 +29,14; -77,6 +85,8; symbols: _is_muse_spark_model, _args_select_tree_drafting, _args_with_default_model_parsers, touching `_is_muse_spark_model, _args_select_tree_drafting, _args_with_default_model_parsers`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +5/-1 (6 lines); hunks: -44,7 +44,7; -247,6 +247,10 @@ def test_muse_spark_architecture_is_multimodal() -> None:; symbols: test_muse_spark_architecture_is_multimodal, test_muse_spark_architecture_is_an_audio_model, test_muse_spark_config_groups_the_attention_pattern_into_caches
  - `python/tokenspeed/runtime/configs/model_config.py` modified +1/-0 (1 lines); hunks: -1320,6 +1320,7 @@ def is_audio_model(model_architectures: list[str] | None):; symbols: is_audio_model
  - `python/tokenspeed/cli/serve_smg.py` modified +46/-0 (46 lines); hunks: -29,6 +29,14; -77,6 +85,8; symbols: _is_muse_spark_model, _args_select_tree_drafting, _args_with_default_model_parsers
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -44,7 +44,7 @@
-from tokenspeed.runtime.configs.model_config import is_multimodal_model
+from tokenspeed.runtime.configs.model_config import is_audio_model, is_multimodal_model
@@ -247,6 +247,10 @@ def test_muse_spark_architecture_is_multimodal() -> None:
+def test_muse_spark_architecture_is_an_audio_model() -> None:
+    assert is_audio_model(["MuseSparkForConditionalGeneration"])
diff -- python/tokenspeed/runtime/configs/model_config.py
@@ -1320,6 +1320,7 @@ def is_audio_model(model_architectures: list[str] | None):
+        "MuseSparkForConditionalGeneration",
diff -- python/tokenspeed/cli/serve_smg.py
@@ -29,6 +29,14 @@
+Model-family defaults (``_args_with_default_model_parsers``) pick the
+reasoning and tool-call parsers from the model. Muse Spark Open also gets the
+gateway's Symphony parser (``--parser symphony``) and the engine's xgrammar
+backend (``--grammar-backend xgrammar``), so forced tool calls and JSON answers
+work out of the box; an explicit flag always wins, and the xgrammar default
+steps aside when the engine argv selects tree drafting, which rejects every
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +5/-1
  - runtime: `python/tokenspeed/runtime/configs/model_config.py` modified +1/-0; `python/tokenspeed/cli/serve_smg.py` modified +46/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2487 - perf(models): publish Muse multi-token projection blocks without a strided copy

- Link: https://github.com/lightseekorg/tokenspeed/pull/2487
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `57fedf8daa63`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +68/-2, 84 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +66/-0 (66 lines); hunks: -1439,6 +1439,72 @@ def test_replicated_pool_preserves_column_projection_afte...; symbols: test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish, record_publish, _FakeMailbox, touching `test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish, record_publish`; `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -243,8 +243,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +66/-0 (66 lines); hunks: -1439,6 +1439,72 @@ def test_replicated_pool_preserves_column_projection_afte...; symbols: test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish, record_publish, _FakeMailbox
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-2 (4 lines); hunks: -243,8 +243,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -1439,6 +1439,72 @@ def test_replicated_pool_preserves_column_projection_after_reload(
+@requires_gpu
+@pytest.mark.skipif(
+    not current_platform().is_nvidia, reason="requires a NVIDIA CUDA pointer view"
+)
+def test_gathered_projection_hands_wider_batches_to_the_mailbox_publish(
+    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -243,8 +243,8 @@ def __init__(
-                # The pooled mailbox receives this invocation's weight view.
-                publish_gemm=self._project,
+                # Takes this call's weight view; the mailbox publishes wider blocks.
+                publish_gemm=partial(_block_gemm, self),
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +66/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2561 - feat(amd): enable Muse Spark TP8 with EP1 using Iris collectives

- Link: https://github.com/lightseekorg/tokenspeed/pull/2561
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `1e6c3a648c9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1070/-78, 1763 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +180/-25 (205 lines); hunks: -47,6 +47,7; -156,7 +157,7 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, __init__, MuseSparkMoE, touching `_muse_all_reduce, __init__, MuseSparkMoE`; `test/runtime/models/test_muse_spark.py` modified +152/-0 (152 lines); hunks: -70,6 +70,7; -377,6 +378,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(; symbols: test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_tensor_parallel_expert_shards_reconstruct_full_routes, test_tensor_parallel_checkpoint_loading_preserves_gate_up_pairing, touching `test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_tensor_parallel_expert_shards_reconstruct_full_routes`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +258/-8 (266 lines); hunks: -286,6 +286,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):; -453,9 +454,12 @@ def _muse_collective_policy_worker(rank, world_size, device):; symbols: _muse_state, _muse_collective_policy_worker, sequence, touching `_muse_state, _muse_collective_policy_worker, sequence`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +138/-8 (146 lines); hunks: -60,6 +60,7; -69,6 +70,8; symbols: MuseIrisState, heap_bytes, touching `MuseIrisState, heap_bytes`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +180/-25 (205 lines); hunks: -47,6 +47,7; -156,7 +157,7 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, __init__, MuseSparkMoE
  - `test/runtime/models/test_muse_spark.py` modified +152/-0 (152 lines); hunks: -70,6 +70,7; -377,6 +378,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(; symbols: test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_tensor_parallel_expert_shards_reconstruct_full_routes, test_tensor_parallel_checkpoint_loading_preserves_gate_up_pairing
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +258/-8 (266 lines); hunks: -286,6 +286,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):; -453,9 +454,12 @@ def _muse_collective_policy_worker(rank, world_size, device):; symbols: _muse_state, _muse_collective_policy_worker, sequence
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +138/-8 (146 lines); hunks: -60,6 +60,7; -69,6 +70,8; symbols: MuseIrisState, heap_bytes
  - `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +64/-0 (64 lines); hunks: -0,0 +1,64
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -47,6 +47,7 @@
+    gather_moe_routes,
@@ -156,7 +157,7 @@ def _muse_all_reduce(
-            and 0 < tensor.numel() <= iris.all_reduce.producer_direct_max_numel
+            and tensor.numel() > 0
@@ -709,10 +710,10 @@ def __init__(
-                and mapping.attn.tp_size == mapping.moe.ep_size
diff -- test/runtime/models/test_muse_spark.py
@@ -70,6 +70,7 @@
+    shard_expert_projection,
@@ -377,6 +378,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(
+    assert quantized.experts.deferred_output_is_token_order is False
@@ -435,6 +437,154 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
+def test_tensor_parallel_expert_shards_reconstruct_full_routes() -> None:
+    generator = torch.Generator().manual_seed(173)
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -286,6 +286,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +180/-25; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +138/-8; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +6/-0
  - tests: `test/runtime/models/test_muse_spark.py` modified +152/-0; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +258/-8; `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` added +64/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2562 - perf(amd): let experts directly write to iris reduce scatter buffer in muse spark tp8/ep1

- Link: https://github.com/lightseekorg/tokenspeed/pull/2562
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `524ed743aa91`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +330/-25, 725 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +18/-1 (19 lines); hunks: -1284,6 +1284,21 @@ def _quantized_combined(; -1292,10 +1307,12 @@ def _quantized_combined(; symbols: _quantized_combined, touching `_quantized_combined`; `test/runtime/models/test_muse_spark.py` modified +1/-0 (1 lines); hunks: -1242,6 +1242,7 @@ def test_quantized_combined_prepares_routing_once_per_toke...; symbols: test_quantized_combined_prepares_routing_once_per_token_count, touching `test_quantized_combined_prepares_routing_once_per_token_count`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +63/-12 (75 lines); hunks: -1130,6 +1130,7 @@ def _muse_tp_routes_worker(rank, world_size, device):; -1142,10 +1143,14 @@ def _muse_tp_routes_worker(rank, world_size, device):; symbols: _muse_tp_routes_worker, update, run, touching `_muse_tp_routes_worker, update, run`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +19/-2 (21 lines); hunks: -408,14 +408,24 @@ def reduce_scatter_owned_rows(self, tensor: torch.Tensor)...; -425,7 +435,14 @@ def reduce_scatter_owned_routes(; symbols: reduce_scatter_owned_rows, acquire_owned_route_input, reduce_scatter_owned_routes, touching `reduce_scatter_owned_rows, acquire_owned_route_input, reduce_scatter_owned_routes`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +18/-1 (19 lines); hunks: -1284,6 +1284,21 @@ def _quantized_combined(; -1292,10 +1307,12 @@ def _quantized_combined(; symbols: _quantized_combined
  - `test/runtime/models/test_muse_spark.py` modified +1/-0 (1 lines); hunks: -1242,6 +1242,7 @@ def test_quantized_combined_prepares_routing_once_per_toke...; symbols: test_quantized_combined_prepares_routing_once_per_token_count
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +63/-12 (75 lines); hunks: -1130,6 +1130,7 @@ def _muse_tp_routes_worker(rank, world_size, device):; -1142,10 +1143,14 @@ def _muse_tp_routes_worker(rank, world_size, device):; symbols: _muse_tp_routes_worker, update, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +19/-2 (21 lines); hunks: -408,14 +408,24 @@ def reduce_scatter_owned_rows(self, tensor: torch.Tensor)...; -425,7 +435,14 @@ def reduce_scatter_owned_routes(; symbols: reduce_scatter_owned_rows, acquire_owned_route_input, reduce_scatter_owned_routes
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +11/-0 (11 lines); hunks: -1822,6 +1822,9 @@ def moe_plan(; -1864,6 +1867,7 @@ def moe_plan(; symbols: moe_plan, moe_apply
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1284,6 +1284,21 @@ def _quantized_combined(
+        norm_weight = self.post_expert_norm.weight
+        iris = self.iris_state
+        deferred_out = None
+        if (
+            owned_rows
+            and self.tp_size > 1
diff -- test/runtime/models/test_muse_spark.py
@@ -1242,6 +1242,7 @@ def test_quantized_combined_prepares_routing_once_per_token_count(
+    moe.iris_state = None
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -1130,6 +1130,7 @@ def _muse_tp_routes_worker(rank, world_size, device):
+        (193, True, True),
@@ -1142,10 +1143,14 @@ def _muse_tp_routes_worker(rank, world_size, device):
-        routes = torch.empty(
-            (indices.numel(), width if canonical else width + 16),
-            device=device,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +18/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +19/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +11/-0
  - tests: `test/runtime/models/test_muse_spark.py` modified +1/-0; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +63/-12
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2564 - perf(amd): optimize iris lamport fused post-expert normalization + all reduce for skinny shapes

- Link: https://github.com/lightseekorg/tokenspeed/pull/2564
- Status/date: merged / 2026-10-24
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`; associated commits `53cebba25cda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +163/-127, 401 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +65/-123 (188 lines); hunks: -32,6 +32,7; -122,71 +123,6 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, _iris_lamport_poll_bf16, _iris_lamport_unpack_bf16, iris_fused_lamport_allreduce_routed_rmsnorm_sum, touching `iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, _iris_lamport_poll_bf16, _iris_lamport_unpack_bf16`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-3 (12 lines); hunks: -37,7 +37,10; -939,7 +942,9 @@ def all_reduce_routed_rmsnorm_sum(; symbols: all_reduce_routed_rmsnorm_sum, touching `all_reduce_routed_rmsnorm_sum`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +65/-123 (188 lines); hunks: -32,6 +32,7; -122,71 +123,6 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, _iris_lamport_poll_bf16, _iris_lamport_unpack_bf16, iris_fused_lamport_allreduce_routed_rmsnorm_sum
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-3 (12 lines); hunks: -37,7 +37,10; -939,7 +942,9 @@ def all_reduce_routed_rmsnorm_sum(; symbols: all_reduce_routed_rmsnorm_sum
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py
@@ -32,6 +32,7 @@
+    _iris_wait_lamport_peers,
@@ -122,71 +123,6 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(
-@gluon.jit
-def _iris_lamport_poll_bf16(addresses):
-    """Wait for every peer BF16 pack and return its packed 32-bit words."""
-    # Native Gluon waits for the whole workgroup; each lane reads 16 aligned bytes.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -37,7 +37,10 @@
-from tokenspeed_kernel.ops.communication._iris.all_reduce import ProducerAllReduce
+from tokenspeed_kernel.ops.communication._iris.all_reduce import (
+    ProducerAllReduce,
+    iris_cache_policy,
+)
@@ -939,7 +942,9 @@ def all_reduce_routed_rmsnorm_sum(
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +65/-123; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2565 - perf(amd): implement iris lamport all gather + rmsnorm + mxfp4 quantize

- Link: https://github.com/lightseekorg/tokenspeed/pull/2565
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `5692be475b7f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +332/-3, 388 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +36/-0 (36 lines); hunks: -34,6 +34,7; -1049,6 +1050,41 @@ def all_gather_rmsnorm_mxfp4_quant(; symbols: all_gather_rmsnorm_mxfp4_quant, touching `all_gather_rmsnorm_mxfp4_quant`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +36/-0 (36 lines); hunks: -34,6 +34,7; -1049,6 +1050,41 @@ def all_gather_rmsnorm_mxfp4_quant(; symbols: all_gather_rmsnorm_mxfp4_quant
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -34,6 +34,7 @@
+    iris_fused_lamport_allgather_rmsnorm_mxfp4,
@@ -1049,6 +1050,41 @@ def all_gather_rmsnorm_mxfp4_quant(
+        if (
+            self.reduction.lamport_region is not None
+            and self.reduction.lamport_epochs is not None
+            and local_width % 512 == 0
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +36/-0
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2566 - perf(amd): optimize muse spark fused iris lamport + attntail AR for skinny shapes

- Link: https://github.com/lightseekorg/tokenspeed/pull/2566
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; associated commits `0507eb15cc86`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +539/-96, 837 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +285/-69 (354 lines); hunks: -26,17 +26,31; -54,20 +68,18 @@ def _iris_muse_attntail(; symbols: _iris_muse_attntail_inputs, _iris_muse_attntail, iris_fused_pull_allgather_muse_attntail, touching `_iris_muse_attntail_inputs, _iris_muse_attntail, iris_fused_pull_allgather_muse_attntail`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +24/-20 (44 lines); hunks: -52,8 +52,8; -70,6 +70,10; symbols: heap_bytes, __init__, all_reduce_symmetric_boundary, touching `heap_bytes, __init__, all_reduce_symmetric_boundary`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +285/-69 (354 lines); hunks: -26,17 +26,31; -54,20 +68,18 @@ def _iris_muse_attntail(; symbols: _iris_muse_attntail_inputs, _iris_muse_attntail, iris_fused_pull_allgather_muse_attntail
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +24/-20 (44 lines); hunks: -52,8 +52,8; -70,6 +70,10; symbols: heap_bytes, __init__, all_reduce_symmetric_boundary
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -26,17 +26,31 @@
+    _iris_sanitize_lamport_bf16x2,
+@gluon.jit
+def _iris_muse_attntail_inputs(
+    stream_ptr, alpha_ptr, beta_ptr, pre_weight_ptr, row, columns, WIDTH: gl.constexpr
+):
+    """Load the residual row and per-column coefficients ahead of the reduction."""
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -52,8 +52,8 @@
+    iris_fused_lamport_allreduce_muse_attntail,
-    iris_fused_push_oneshot_allreduce_muse_attntail,
@@ -70,6 +70,10 @@
+# Workgroups that push each small-boundary row; one more waits and normalizes.
+_MUSE_BOUNDARY_SENDERS = 8
+# From this many rows, staggering each sender's peer order spreads link load.
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +285/-69; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +24/-20
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2567 - perf(amd): serve Muse Spark TP8 decode GEMMs with Gluon kernels on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/2567
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `8aeb4024e86f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +407/-76, 716 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +29/-0 (29 lines); hunks: -1460,6 +1460,35 @@ def test_attention_output_preserves_dense_projection(; symbols: test_attention_output_preserves_dense_projection, test_gathered_projection_writes_decode_rows_into_the_caller_buffer, _gathered_mxfp4_workspace_worker, touching `test_attention_output_preserves_dense_projection, test_gathered_projection_writes_decode_rows_into_the_caller_buffer, _gathered_mxfp4_workspace_worker`; `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-6 (19 lines); hunks: -256,13 +256,19 @@ def _project(; -936,6 +942,7 @@ def __init__(; symbols: _project, __init__, touching `_project, __init__`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +29/-0 (29 lines); hunks: -1460,6 +1460,35 @@ def test_attention_output_preserves_dense_projection(; symbols: test_attention_output_preserves_dense_projection, test_gathered_projection_writes_decode_rows_into_the_caller_buffer, _gathered_mxfp4_workspace_worker
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-6 (19 lines); hunks: -256,13 +256,19 @@ def _project(; -936,6 +942,7 @@ def __init__(; symbols: _project, __init__
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -1460,6 +1460,35 @@ def test_attention_output_preserves_dense_projection(
+@requires_gpu
+@pytest.mark.parametrize("tokens", [2, 16])
+def test_gathered_projection_writes_decode_rows_into_the_caller_buffer(
+    bf16_default_dtype, tokens: int
+) -> None:
+    """Multi-row decode batches land in the gather input, not a copy of a new result."""
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -256,13 +256,19 @@ def _project(
-        if x.shape[0] == 1 and (
-            (
-                current_platform().is_cdna4
-                and x.dtype == weight.dtype
-                and not _gemm_dispatch_required()
+        if (
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +29/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-6
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2685 - ci: run the amd muse spark eval per-commit

- Link: https://github.com/lightseekorg/tokenspeed/pull/2685
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; associated commits `225101720dec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-0, 19 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ name: eval-muse-spark-mxfp4-tp8ep1-aime26-amd.
- Code diff details:
  - `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ name: eval-muse-spark-mxfp4-tp8ep1-aime26-amd
- Key code excerpts:

```diff
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -3,6 +3,7 @@ name: eval-muse-spark-mxfp4-tp8ep1-aime26-amd
+  - per-commit
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2569 - perf(amd): optimize iris lamport polling globally

- Link: https://github.com/lightseekorg/tokenspeed/pull/2569
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; associated commits `ec7ec1f740d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +370/-113, 658 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +12/-14 (26 lines); hunks: -27,6 +27,7; -194,34 +195,31 @@ def _iris_muse_wait_mailbox(; symbols: _iris_muse_wait_mailbox, touching `_iris_muse_wait_mailbox`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +12/-14 (26 lines); hunks: -27,6 +27,7; -194,34 +195,31 @@ def _iris_muse_wait_mailbox(; symbols: _iris_muse_wait_mailbox
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -27,6 +27,7 @@
+    _iris_subgroup_any,
@@ -194,34 +195,31 @@ def _iris_muse_wait_mailbox(
-    A thread stops reloading once its words from every peer have arrived; the
-    loop-carried mask also keeps the reloads inside the polling loop.
+    Each subgroup polls on its own, without a workgroup-wide reduction, until
+    its words from every peer have arrived.
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +12/-14
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2570 - perf(amd): drop staging copies from MXFP4 scales, BF16 routes and the router

- Link: https://github.com/lightseekorg/tokenspeed/pull/2570
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `0c5e6526b0ad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +297/-110, 678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-18 (72 lines); hunks: -1178,11 +1178,12 @@ def _reduce_expert_routes(; -1191,6 +1192,7 @@ def _reduce_expert_routes(; symbols: _reduce_expert_routes, _quantized_combined, touching `_reduce_expert_routes, _quantized_combined`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +40/-2 (42 lines); hunks: -1601,6 +1601,7 @@ def bf16_moe_routes(; -1610,12 +1611,49 @@ def bf16_moe_routes(; symbols: bf16_moe_routes, _check_bf16_route_destination, moe_plan, touching `bf16_moe_routes, _check_bf16_route_destination, moe_plan`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +12/-21 (33 lines); hunks: -473,12 +473,9 @@ def _muse_collective_policy_worker(rank, world_size, device):; -550,10 +547,10 @@ def sequence():; symbols: _muse_collective_policy_worker, sequence, step, touching `_muse_collective_policy_worker, sequence, step`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +0/-22 (22 lines); hunks: -233,28 +233,6 @@ def reduce(self, tensor: torch.Tensor) -> torch.Tensor:; symbols: reduce, can_reduce_borrowed, reduce_borrowed, reduce_outputs, touching `reduce, can_reduce_borrowed, reduce_borrowed`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-18 (72 lines); hunks: -1178,11 +1178,12 @@ def _reduce_expert_routes(; -1191,6 +1192,7 @@ def _reduce_expert_routes(; symbols: _reduce_expert_routes, _quantized_combined
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +40/-2 (42 lines); hunks: -1601,6 +1601,7 @@ def bf16_moe_routes(; -1610,12 +1611,49 @@ def bf16_moe_routes(; symbols: bf16_moe_routes, _check_bf16_route_destination, moe_plan
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +12/-21 (33 lines); hunks: -473,12 +473,9 @@ def _muse_collective_policy_worker(rank, world_size, device):; -550,10 +547,10 @@ def sequence():; symbols: _muse_collective_policy_worker, sequence, step
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +0/-22 (22 lines); hunks: -233,28 +233,6 @@ def reduce(self, tensor: torch.Tensor) -> torch.Tensor:; symbols: reduce, can_reduce_borrowed, reduce_borrowed, reduce_outputs
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1178,11 +1178,12 @@ def _reduce_expert_routes(
-                routes = routes.reshape(num_tokens * self.topk, width)
-                if iris is not None and iris.can_reduce_borrowed(routes):
-                    routes = iris.reduce_borrowed(routes)
-                else:
-                    (routes,) = _muse_all_reduce(iris, (routes,), self.tp_group)
+                # Routes already in the acquired producer views reduce without staging.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py
@@ -1601,6 +1601,7 @@ def bf16_moe_routes(
+    output: torch.Tensor | None = None,
@@ -1610,12 +1611,49 @@ def bf16_moe_routes(
+        output: Optional caller-owned contiguous destination of
+            ``tokens * topk * hidden`` elements with ``x``'s dtype that overlaps
+            no input; every route row is overwritten.
-        Route outputs ``[tokens, topk, hidden]``; routes to other ranks' experts are zero.
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -473,12 +473,9 @@ def _muse_collective_policy_worker(rank, world_size, device):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-18; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +40/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +0/-22
  - tests: `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +12/-21
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2696 - bench(kernel): benchmark Muse Spark kernels on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/2696
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/layernorm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json`; associated commits `9cdc5add0f7d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +2406/-3, 2604 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` added +270/-0 (270 lines); hunks: -0,0 +1,270; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` added +252/-0 (252 lines); hunks: -0,0 +1,252; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` added +221/-0 (221 lines); hunks: -0,0 +1,221; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` added +83/-0 (83 lines); hunks: -0,0 +1,83.
- Code diff details:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` added +270/-0 (270 lines); hunks: -0,0 +1,270
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` added +252/-0 (252 lines); hunks: -0,0 +1,252
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` added +221/-0 (221 lines); hunks: -0,0 +1,221
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` added +83/-0 (83 lines); hunks: -0,0 +1,83
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/layernorm.json` added +52/-0 (52 lines); hunks: -0,0 +1,52
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json
@@ -0,0 +1,270 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "model_profile": "muse_spark_tp8",
+    "num_experts": 256
+  },
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json
@@ -0,0 +1,252 @@
+{
+  "schema_version": 1,
+  "common_parameters": {
+    "num_q_heads": 16,
+    "num_kv_heads": 2,
+    "head_dim": 64,
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json
@@ -0,0 +1,221 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` added +270/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` added +252/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` added +221/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` added +83/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/layernorm.json` added +52/-0
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2571 - perf(amd): cap Muse Spark's fused routed Lamport at 32 rows on EP8

- Link: https://github.com/lightseekorg/tokenspeed/pull/2571
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `2c898394a724`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +35/-3, 75 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-1 (10 lines); hunks: -74,6 +74,9; -140,6 +143,11 @@ def __init__(; symbols: __init__, can_all_reduce_routed_rmsnorm_sum, touching `__init__, can_all_reduce_routed_rmsnorm_sum`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-1 (10 lines); hunks: -74,6 +74,9; -140,6 +143,11 @@ def __init__(; symbols: __init__, can_all_reduce_routed_rmsnorm_sum
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -74,6 +74,9 @@
+# Largest row count for the fused routed Lamport when the TP8 Lamport two-shot
+# is prepared; above it, the separate routed norm plus the two-shot is faster.
+_MUSE_ROUTED_LAMPORT_TWO_SHOT_MAX_ROWS = 32
@@ -140,6 +143,11 @@ def __init__(
+        self.routed_lamport_max_rows = (
+            _MUSE_ROUTED_LAMPORT_TWO_SHOT_MAX_ROWS
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +9/-1
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2572 - perf(amd): add Gluon BF16 expert-route kernels for gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/2572
- Status/date: merged / 2026-10-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `71c4a9636171`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +1893/-18, 2075 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +28/-8 (36 lines); hunks: -47,6 +47,7; -1555,6 +1556,8 @@ def forward(; symbols: forward, post_quant_warmup, touching `forward, post_quant_warmup`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +26/-2 (28 lines); hunks: -1318,9 +1318,33 @@ def raw(index):; -1391,7 +1415,7 @@ def run():; symbols: raw, run, touching `raw, run`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +28/-8 (36 lines); hunks: -47,6 +47,7; -1555,6 +1556,8 @@ def forward(; symbols: forward, post_quant_warmup
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +26/-2 (28 lines); hunks: -1318,9 +1318,33 @@ def raw(index):; -1391,7 +1415,7 @@ def run():; symbols: raw, run
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -47,6 +47,7 @@
+    bf16_moe_routes_warmup,
@@ -1555,6 +1556,8 @@ def forward(
+                batch_invariant=global_server_args_dict["numerics"]
+                in BITWISE_ENVELOPES,
@@ -2585,15 +2588,20 @@ def post_quant_warmup(self) -> None:
-        if global_server_args_dict["disable_autotune"]:
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -1318,9 +1318,33 @@ def raw(index):
+    # The fused path ends at the one-shot mailbox capacity, or earlier where
+    # TP8's two-shot plus the separate routed norm is faster; above it the
+    # model normalizes locally and reduces through the generic policy.
+    max_rows = state.routed_lamport_max_rows
+    # This heap prepares the two-shot on 8 ranks only; pin the policy value.
+    assert max_rows == (32 if world_size == 8 else 43)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +28/-8
  - tests: `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +26/-2
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2633 - perf(amd): implement muse spark fused gemv + iris lamport all gather + post-expert norm

- Link: https://github.com/lightseekorg/tokenspeed/pull/2633
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py`; associated commits `6d78f3a2b8fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +809/-30, 1040 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +63/-11 (74 lines); hunks: -226,6 +226,8 @@ def __init__(; -1435,10 +1437,13 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`; `test/runtime/models/test_muse_spark.py` modified +1/-1 (2 lines); hunks: -399,7 +399,7 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default...; symbols: test_muse_spark_moe_matches_torch_reference, touching `test_muse_spark_moe_matches_torch_reference`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: _iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce, iris_fused_gemv_lamport_allgather_muse_moetail, touching `_iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +248/-12 (260 lines); hunks: -970,8 +970,12 @@ def sequence():; -983,7 +987,7 @@ def _compile_gfx950(fn, types, constexprs, num_warps):; symbols: sequence, _compile_gfx950, test_gather_lamport_polling_codegen, touching `sequence, _compile_gfx950, test_gather_lamport_polling_codegen`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +63/-11 (74 lines); hunks: -226,6 +226,8 @@ def __init__(; -1435,10 +1437,13 @@ def forward(; symbols: __init__, forward
  - `test/runtime/models/test_muse_spark.py` modified +1/-1 (2 lines); hunks: -399,7 +399,7 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default...; symbols: test_muse_spark_moe_matches_torch_reference
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` added +309/-0 (309 lines); hunks: -0,0 +1,309; symbols: _iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce, iris_fused_gemv_lamport_allgather_muse_moetail
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +248/-12 (260 lines); hunks: -970,8 +970,12 @@ def sequence():; -983,7 +987,7 @@ def _compile_gfx950(fn, types, constexprs, num_warps):; symbols: sequence, _compile_gfx950, test_gather_lamport_polling_codegen
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +147/-0 (147 lines); hunks: -55,6 +55,9; -67,6 +70,11; symbols: all_reduce_symmetric_boundary, _moetail_geometry, can_gemv_all_gather_boundary, gemv_all_gather_boundary
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -226,6 +226,8 @@ def __init__(
+        # Every rank holds the whole weight, so a rank can project any columns.
+        self.replicated = replicated
@@ -1435,10 +1437,13 @@ def forward(
+        project: bool,
+        Without ``project`` the combined expert rows are returned unprojected
+        for a boundary that applies ``post_expert_proj`` itself.
diff -- test/runtime/models/test_muse_spark.py
@@ -399,7 +399,7 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
-        hidden, router_input, hidden.shape[0], hidden.shape[0], None
+        hidden, router_input, hidden.shape[0], hidden.shape[0], None, project=True
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py
@@ -0,0 +1,309 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +63/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` added +309/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +147/-0
  - tests: `test/runtime/models/test_muse_spark.py` modified +1/-1; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +248/-12
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2634 - perf(amd): implement muse spark fused gated rmsnorm + o_proj gemv

- Link: https://github.com/lightseekorg/tokenspeed/pull/2634
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `c01d8e0dff21`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +452/-10, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +36/-10 (46 lines); hunks: -37,6 +37,8; -807,28 +809,32 @@ def __init__(; symbols: __init__, _project_output, _acquire_projection_output, forward, touching `__init__, _project_output, _acquire_projection_output`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +36/-10 (46 lines); hunks: -37,6 +37,8; -807,28 +809,32 @@ def __init__(; symbols: __init__, _project_output, _acquire_projection_output, forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -37,6 +37,8 @@
+    mv_weightless_rmsnorm_gated_sigmoid,
+    mv_weightless_rmsnorm_gated_sigmoid_supported,
@@ -807,28 +809,32 @@ def __init__(
-    def _project_output(
-        self,
-        x: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +36/-10
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2635 - perf(amd): run muse spark decode router in the main stream

- Link: https://github.com/lightseekorg/tokenspeed/pull/2635
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `66233d9e2c8f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +10/-3, 27 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +10/-3 (13 lines); hunks: -1471,7 +1471,8 @@ def forward(; -1970,8 +1971,14 @@ def resolve_layers(; symbols: forward, resolve_layers, touching `forward, resolve_layers`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +10/-3 (13 lines); hunks: -1471,7 +1471,8 @@ def forward(; -1970,8 +1971,14 @@ def resolve_layers(; symbols: forward, resolve_layers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1471,7 +1471,8 @@ def forward(
-        # The graph phase warms the fork serially, so capture never first-touches it.
+        # Without an auxiliary stream (gfx950) the branch runs inline. Otherwise
+        # the graph phase warms the fork serially, so capture never first-touches it.
@@ -1970,8 +1971,14 @@ def resolve_layers(
-        """Build the decoder layers around one shared auxiliary stream."""
-        self.alt_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +10/-3
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2637 - perf(amd): optimize muse spark fused gemv + iris lamport all gather for 2-8 decode rows

- Link: https://github.com/lightseekorg/tokenspeed/pull/2637
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py`; associated commits `cb37f90a17df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +194/-140, 685 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1847,7 +1847,7 @@ def forward(; symbols: forward, touching `forward`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +85/-84 (169 lines); hunks: -18,7 +18,7; -27,45 +27,13; symbols: _iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce, touching `_iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce`; `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +83/-43 (126 lines); hunks: -1177,15 +1177,16 @@ def test_gather_lamport_polling_codegen():; -1205,6 +1206,7 @@ def test_moetail_lamport_codegen():; symbols: test_gather_lamport_polling_codegen, test_moetail_lamport_codegen, touching `test_gather_lamport_polling_codegen, test_moetail_lamport_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +25/-12 (37 lines); hunks: -91,6 +91,11; -866,17 +871,20 @@ def _moetail_geometry(; symbols: MuseIrisState, _moetail_geometry, can_gemv_all_gather_boundary, gemv_all_gather_boundary, touching `MuseIrisState, _moetail_geometry, can_gemv_all_gather_boundary`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -1847,7 +1847,7 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +85/-84 (169 lines); hunks: -18,7 +18,7; -27,45 +27,13; symbols: _iris_muse_moetail_project, _iris_muse_moetail_send, _iris_muse_moetail_reduce
  - `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +83/-43 (126 lines); hunks: -1177,15 +1177,16 @@ def test_gather_lamport_polling_codegen():; -1205,6 +1206,7 @@ def test_moetail_lamport_codegen():; symbols: test_gather_lamport_polling_codegen, test_moetail_lamport_codegen
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +25/-12 (37 lines); hunks: -91,6 +91,11; -866,17 +871,20 @@ def _moetail_geometry(; symbols: MuseIrisState, _moetail_geometry, can_gemv_all_gather_boundary, gemv_all_gather_boundary
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1847,7 +1847,7 @@ def forward(
-        # One decode row projects only this rank's post-expert columns; the
+        # A few decode rows project only this rank's post-expert columns; the
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py
@@ -18,7 +18,7 @@
-"""Fuse Muse's single-row post-expert projection, column gather and layer boundary."""
+"""Fuse Muse's post-expert projection, column gather and layer boundary for decode rows."""
@@ -27,45 +27,13 @@
+from tokenspeed_kernel.platform import current_platform
-@gluon.jit
-def _iris_muse_moetail_project(
diff -- tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py
@@ -1177,15 +1177,16 @@ def test_gather_lamport_polling_codegen():
-def test_moetail_lamport_codegen():
+@pytest.mark.parametrize("block_m", [1, 8])
+def test_moetail_lamport_codegen(block_m):
-    Each sender's eight 8-byte packets (seven peers and its own slot) must
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +85/-84; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +25/-12
  - tests: `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py` modified +83/-43
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2743 - ci(amd): organize architecture tests and scope MI350/MI450 coverage

- Link: https://github.com/lightseekorg/tokenspeed/pull/2743
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `6fb2852d08ce`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 118 files, +864/-166, 1504 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` renamed +0/-0 (0 lines); `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1 (2 lines); hunks: -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerica....
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` renamed +0/-0 (0 lines)
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1 (2 lines); hunks: -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerica...
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md
@@ -83,7 +83,7 @@ Run the GFX950 helper tests and the EP8 sparse-weight numerical reference:
-  tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_distributed.py
+  tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` renamed +0/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/README.md` modified +1/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2732 - refactor(amd): select split vector-memory waits through Iris policy

- Link: https://github.com/lightseekorg/tokenspeed/pull/2732
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` and 6 files; associated commits `474199f75ffb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +279/-103, 1281 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +16/-16 (32 lines); hunks: -1023,11 +1023,12 @@ def test_routed_lamport_polling_codegen(rank):; -1048,9 +1049,8 @@ def test_routed_lamport_polling_codegen(rank):; symbols: test_routed_lamport_polling_codegen, test_attntail_lamport_polling_codegen, test_gather_lamport_polling_codegen, touching `test_routed_lamport_polling_codegen, test_attntail_lamport_polling_codegen, test_gather_lamport_polling_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +18/-5 (23 lines); hunks: -40,7 +40,7; -149,6 +149,7 @@ def __init__(; symbols: __init__, all_to_all_transpose_qkvg, all_to_all_transpose_qkvg_norm_rope, reduce_scatter_owned_rows, touching `__init__, all_to_all_transpose_qkvg, all_to_all_transpose_qkvg_norm_rope`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +7/-6 (13 lines); hunks: -26,7 +26,6; -35,7 +34,7; symbols: run, iris_pull_allgather_rows, iris_fused_lamport_allgather_rmsnorm_mxfp4, touching `run, iris_pull_allgather_rows, iris_fused_lamport_allgather_rmsnorm_mxfp4`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +4/-3 (7 lines); hunks: -28,7 +28,6; -45,6 +44,7 @@ def iris_a2a_transpose_qkvg(; symbols: iris_a2a_transpose_qkvg, iris_fused_a2a_transpose_qkvg_norm_rope, touching `iris_a2a_transpose_qkvg, iris_fused_a2a_transpose_qkvg_norm_rope`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +16/-16 (32 lines); hunks: -1023,11 +1023,12 @@ def test_routed_lamport_polling_codegen(rank):; -1048,9 +1049,8 @@ def test_routed_lamport_polling_codegen(rank):; symbols: test_routed_lamport_polling_codegen, test_attntail_lamport_polling_codegen, test_gather_lamport_polling_codegen
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +18/-5 (23 lines); hunks: -40,7 +40,7; -149,6 +149,7 @@ def __init__(; symbols: __init__, all_to_all_transpose_qkvg, all_to_all_transpose_qkvg_norm_rope, reduce_scatter_owned_rows
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +7/-6 (13 lines); hunks: -26,7 +26,6; -35,7 +34,7; symbols: run, iris_pull_allgather_rows, iris_fused_lamport_allgather_rmsnorm_mxfp4
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +4/-3 (7 lines); hunks: -28,7 +28,6; -45,6 +44,7 @@ def iris_a2a_transpose_qkvg(; symbols: iris_a2a_transpose_qkvg, iris_fused_a2a_transpose_qkvg_norm_rope
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +4/-3 (7 lines); hunks: -28,7 +28,6; -140,6 +139,7 @@ def iris_fused_lamport_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_lamport_allreduce_routed_rmsnorm_sum, iris_routed_rmsnorm_weighted_sum_write_through
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1023,11 +1023,12 @@ def test_routed_lamport_polling_codegen(rank):
-    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_cache_policy
+    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
+    policy = iris_arch_policy(ArchVersion(9, 5))
@@ -1048,9 +1049,8 @@ def test_routed_lamport_polling_codegen(rank):
-            "PEER_SIGNAL_STORE_CACHE": iris_cache_policy(
-                ArchVersion(9, 5)
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -40,7 +40,7 @@
-    iris_cache_policy,
+    iris_arch_policy,
@@ -149,6 +149,7 @@ def __init__(
+        self._arch = iris_arch_policy()
@@ -318,6 +319,7 @@ def all_to_all_transpose_qkvg(
+            WAIT_VMEM=self._arch.wait_vmem,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py
@@ -26,7 +26,6 @@
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +16/-16
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +18/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +7/-6; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +4/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +4/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` modified +3/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2843 - cleanup(models): remove dead code from the model definitions

- Link: https://github.com/lightseekorg/tokenspeed/pull/2843
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `ca8c78cf6bad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +10/-567, 1218 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-9 (9 lines); hunks: -114,13 +114,11; -2512,13 +2510,6 @@ def get_multimodal_encoder_specs(self) -> dict[Modality,...; symbols: get_multimodal_encoder_specs, pad_input_ids, multimodal_input_embeds, touching `get_multimodal_encoder_specs, pad_input_ids, multimodal_input_embeds`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-9 (9 lines); hunks: -114,13 +114,11; -2512,13 +2510,6 @@ def get_multimodal_encoder_specs(self) -> dict[Modality,...; symbols: get_multimodal_encoder_specs, pad_input_ids, multimodal_input_embeds
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -114,13 +114,11 @@
-    pad_input_tokens,
-    MultimodalInputs,
@@ -2512,13 +2510,6 @@ def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
-    def pad_input_ids(
-        self,
-        input_ids: list[int],
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-9
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #2891 - feat(muse): serve Muse Spark with a DFlash2 draft

- Link: https://github.com/lightseekorg/tokenspeed/pull/2891
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `fdd4a90c51d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +281/-13, 461 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +94/-0 (94 lines); hunks: -300,6 +300,7 @@ def __init__(self, value: float) -> None:; -323,6 +324,7 @@ def test_forward_threads_attention_input_rows_between_layers...; symbols: __init__, forward, test_forward_threads_attention_input_rows_between_layers, _CaptureSink, touching `__init__, forward, test_forward_threads_attention_input_rows_between_layers`; `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-4 (66 lines); hunks: -108,6 +108,7; -2024,7 +2025,6 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardConte...; symbols: _can_use_owned_rows, forward, _capture, touching `_can_use_owned_rows, forward, _capture`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +94/-0 (94 lines); hunks: -300,6 +300,7 @@ def __init__(self, value: float) -> None:; -323,6 +324,7 @@ def test_forward_threads_attention_input_rows_between_layers...; symbols: __init__, forward, test_forward_threads_attention_input_rows_between_layers, _CaptureSink
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-4 (66 lines); hunks: -108,6 +108,7; -2024,7 +2025,6 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardConte...; symbols: _can_use_owned_rows, forward, _capture
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -300,6 +300,7 @@ def __init__(self, value: float) -> None:
+        self.comm_manager = SimpleNamespace(gather_residual=lambda rows, ctx: rows)
@@ -323,6 +324,7 @@ def test_forward_threads_attention_input_rows_between_layers() -> None:
+    model.layers_to_capture = []
@@ -341,6 +343,98 @@ def test_forward_threads_attention_input_rows_between_layers() -> None:
+class _CaptureSink:
+    def __init__(self) -> None:
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -108,6 +108,7 @@
+from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
@@ -2024,7 +2025,6 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardContext) -> bool:
-            and not self.layers_to_capture
@@ -2059,7 +2059,7 @@ def forward(
-    ) -> tuple[torch.Tensor, None]:
+    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +94/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-4
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2959 - ci: raise the max_tokens of the Kimi-K3 and Muse Spark TP8/EP1 AIME26 evals

- Link: https://github.com/lightseekorg/tokenspeed/pull/2959
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; associated commits `7fbc5e724ac3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +6/-4, 38 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ eval:.
- Code diff details:
  - `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -58,7 +58,7 @@ eval:
- Key code excerpts:

```diff
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -58,7 +58,7 @@ eval:
-    --generation-config '{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":64,"seed":0,"max_tokens":32768,"timeout":7200,"extra_body":{"reasoning_effort":"high","skip_speci
+    --generation-config '{"do_sample":true,"temperature":1.0,"top_p":0.95,"top_k":64,"seed":0,"max_tokens":63488,"timeout":7200,"extra_body":{"reasoning_effort":"high","skip_speci
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3022 - refactor(models): run MiniMax-M3's final norm on CommManager

- Link: https://github.com/lightseekorg/tokenspeed/pull/3022
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `43219f393ee5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +30/-51, 170 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-1 (1 lines); hunks: -1961,7 +1961,6 @@ def __init__(; symbols: __init__, resolve_layers, touching `__init__, resolve_layers`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-1 (1 lines); hunks: -1961,7 +1961,6 @@ def __init__(; symbols: __init__, resolve_layers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1961,7 +1961,6 @@ def __init__(
-        self._final_norm_op = self._build_final_norm_op()
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3079 - refactor(models): run every decoder layer on CommManager

- Link: https://github.com/lightseekorg/tokenspeed/pull/3079
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `03d3d713b3e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +17/-1605, 1729 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +0/-3 (3 lines); hunks: -684,9 +684,6 @@ def test_muse_spark_checkpoint_names_load_into_runtime_layout(; symbols: test_muse_spark_checkpoint_names_load_into_runtime_layout, touching `test_muse_spark_checkpoint_names_load_into_runtime_layout`; `python/tokenspeed/runtime/models/base/compiler.py` removed +0/-556 (556 lines); hunks: -1,556 +0,0; symbols: _TrackedState, _runner_from_node, _run_fused_reduce_norm, _run_norm, touching `_TrackedState, _runner_from_node, _run_fused_reduce_norm`; `python/tokenspeed/runtime/models/base/comm_ops.py` removed +0/-406 (406 lines); hunks: -1,406 +0,0; symbols: _scattered_num_tokens_all, _group_scattered_num_tokens, _get_group_info, _should_fuse_allreduce_norm, touching `_scattered_num_tokens_all, _group_scattered_num_tokens, _get_group_info`; `python/tokenspeed/runtime/models/base/execution.py` removed +0/-176 (176 lines); hunks: -1,176 +0,0; symbols: ExecutionNode, ExecutionState, ExecutionStep, CompiledDecoderLayer, touching `ExecutionNode, ExecutionState, ExecutionStep`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +0/-3 (3 lines); hunks: -684,9 +684,6 @@ def test_muse_spark_checkpoint_names_load_into_runtime_layout(; symbols: test_muse_spark_checkpoint_names_load_into_runtime_layout
  - `python/tokenspeed/runtime/models/base/compiler.py` removed +0/-556 (556 lines); hunks: -1,556 +0,0; symbols: _TrackedState, _runner_from_node, _run_fused_reduce_norm, _run_norm
  - `python/tokenspeed/runtime/models/base/comm_ops.py` removed +0/-406 (406 lines); hunks: -1,406 +0,0; symbols: _scattered_num_tokens_all, _group_scattered_num_tokens, _get_group_info, _should_fuse_allreduce_norm
  - `python/tokenspeed/runtime/models/base/execution.py` removed +0/-176 (176 lines); hunks: -1,176 +0,0; symbols: ExecutionNode, ExecutionState, ExecutionStep, CompiledDecoderLayer
  - `python/tokenspeed/runtime/models/base/decoder_layer.py` modified +1/-148 (149 lines); hunks: -20,8 +20,7; -37,14 +36,6; symbols: capture_layer_input, _default_compute_output_placement, BaseMoEDecoderLayer, is_moe_layer
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -684,9 +684,6 @@ def test_muse_spark_checkpoint_names_load_into_runtime_layout(
-    assert not any(
-        name.startswith("model._final_norm_op") for name, _ in model.named_parameters()
-    )
diff -- python/tokenspeed/runtime/models/base/compiler.py
@@ -1,556 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
-# of this software and associated documentation files (the "Software"), to deal
-# in the Software without restriction, including without limitation the rights
-# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/base/comm_ops.py
@@ -1,406 +0,0 @@
-# Copyright (c) 2026 LightSeek Foundation
-#
-# Permission is hereby granted, free of charge, to any person obtaining a copy
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +0/-3
  - runtime: `python/tokenspeed/runtime/models/base/compiler.py` removed +0/-556; `python/tokenspeed/runtime/models/base/comm_ops.py` removed +0/-406; `python/tokenspeed/runtime/models/base/execution.py` removed +0/-176; `python/tokenspeed/runtime/models/base/decoder_layer.py` modified +1/-148; `python/tokenspeed/runtime/models/base/placement.py` removed +0/-125; `python/tokenspeed/runtime/models/base/transformer_model.py` modified +10/-90
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3085 - fix(test): parse the cached Muse Spark checkpoint with its own quantization format

- Link: https://github.com/lightseekorg/tokenspeed/pull/3085
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark_checkpoint.py`; associated commits `9b7672401973`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +50/-7, 105 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_checkpoint.py` modified +50/-7 (57 lines); hunks: -26,6 +26,7; -43,10 +44,14; symbols: _raw_config, _quant_config, _checkpoint_tensor_names, test_the_checkpoint_config_builds_the_runtime_view, touching `_raw_config, _quant_config, _checkpoint_tensor_names`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_checkpoint.py` modified +50/-7 (57 lines); hunks: -26,6 +26,7; -43,10 +44,14; symbols: _raw_config, _quant_config, _checkpoint_tensor_names, test_the_checkpoint_config_builds_the_runtime_view
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_checkpoint.py
@@ -26,6 +26,7 @@
+from collections import Counter
@@ -43,10 +44,14 @@
-from tokenspeed.runtime.layers.quantization.nvfp4 import Nvfp4Config
+from tokenspeed.runtime.layers.quantization import (
+    QUANTIZATION_METHODS,
+    QuantizationConfig,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_checkpoint.py` modified +50/-7
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_checkpoint.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2897 - fix(amd): make gfx950 mha attention over fp8 caches accurate and faster

- Link: https://github.com/lightseekorg/tokenspeed/pull/2897
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `d3a5abbc65b1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 26 files, +717/-39, 1365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +1/-0 (1 lines); hunks: -1134,6 +1134,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):; symbols: attend, touching `attend`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -878,6 +878,7 @@ def run(item):; symbols: run, touching `run`; `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` modified +10/-0 (10 lines); hunks: -173,6 +173,15 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:; -371,6 +380,7 @@ def forward_decode(; symbols: reads_fp8_kv_scales, query_dtype, forward_decode, touching `reads_fp8_kv_scales, query_dtype, forward_decode`; `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +7/-0 (7 lines); hunks: -156,6 +156,13 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:; symbols: reads_fp8_kv_scales, query_dtype, touching `reads_fp8_kv_scales, query_dtype`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +1/-0 (1 lines); hunks: -1134,6 +1134,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):; symbols: attend
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -878,6 +878,7 @@ def run(item):; symbols: run
  - `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` modified +10/-0 (10 lines); hunks: -173,6 +173,15 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:; -371,6 +380,7 @@ def forward_decode(; symbols: reads_fp8_kv_scales, query_dtype, forward_decode
  - `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +7/-0 (7 lines); hunks: -156,6 +156,13 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:; symbols: reads_fp8_kv_scales, query_dtype
  - `python/tokenspeed/runtime/layers/attention/backends/paged/qsa.py` modified +7/-0 (7 lines); hunks: -51,6 +51,7; -92,6 +93,12 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:; symbols: reads_fp8_kv_scales, query_dtype, _sparse_attention
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -1134,6 +1134,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):
+            query_dtype=lambda layer, mode, activation: activation,
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -878,6 +878,7 @@ def run(item):
+                query_dtype=q.dtype,
diff -- python/tokenspeed/runtime/layers/attention/backends/paged/mha.py
@@ -173,6 +173,15 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
+    def query_dtype(
+        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
+    ) -> torch.dtype:
+        # Decode reads an FP8 cache with FP8 queries. A fresh prefill attends
+        # the activation-dtype K/V rows instead, so extend converts its own.
+        if self.is_fp8 and forward_mode.is_decode():
diff -- python/tokenspeed/runtime/layers/attention/backends/base.py
@@ -156,6 +156,13 @@ def reads_fp8_kv_scales(self, layer: PagedAttention) -> bool:
+    def query_dtype(
+        self, layer: PagedAttention, forward_mode: ForwardMode, activation: torch.dtype
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +1/-0; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` modified +10/-0; `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +7/-0; `python/tokenspeed/runtime/layers/attention/backends/paged/qsa.py` modified +7/-0; `python/tokenspeed/runtime/layers/attention/backends/hybrid/linear.py` modified +5/-0; `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +3/-0; `python/tokenspeed/runtime/layers/paged_attention.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2900 - perf(muse): cut copies and RCCL fallbacks from Muse Spark communication

- Link: https://github.com/lightseekorg/tokenspeed/pull/2900
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `271c48e59609`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +690/-83, 1191 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +47/-24 (71 lines); hunks: -36,6 +36,7; -130,8 +131,17; symbols: _acquire_all_reduce_output, __init__, _project, forward, touching `_acquire_all_reduce_output, __init__, _project`; `test/runtime/models/test_muse_spark.py` modified +55/-11 (66 lines); hunks: -418,6 +418,12 @@ def all_gather_owned_rows(; -1553,15 +1559,17 @@ def test_attention_output_preserves_dense_projection(; symbols: all_gather_owned_rows, all_gather_owned_stream_bf16, test_owned_row_taps_gather_full_rows, test_attention_output_preserves_dense_projection, touching `all_gather_owned_rows, all_gather_owned_stream_bf16, test_owned_row_taps_gather_full_rows`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +287/-2 (289 lines); hunks: -372,7 +372,7 @@ def sequence():; -454,6 +454,8 @@ def _muse_collective_policy_worker(rank, world_size, device):; symbols: sequence, _muse_collective_policy_worker, raw, run, touching `sequence, _muse_collective_policy_worker, raw`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +69/-25 (94 lines); hunks: -102,7 +102,10 @@ class MuseIrisState:; -240,7 +243,14 @@ def __init__(; symbols: MuseIrisState, __init__, reduce, all_gather_owned_rows, touching `MuseIrisState, __init__, reduce`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +47/-24 (71 lines); hunks: -36,6 +36,7; -130,8 +131,17; symbols: _acquire_all_reduce_output, __init__, _project, forward
  - `test/runtime/models/test_muse_spark.py` modified +55/-11 (66 lines); hunks: -418,6 +418,12 @@ def all_gather_owned_rows(; -1553,15 +1559,17 @@ def test_attention_output_preserves_dense_projection(; symbols: all_gather_owned_rows, all_gather_owned_stream_bf16, test_owned_row_taps_gather_full_rows, test_attention_output_preserves_dense_projection
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +287/-2 (289 lines); hunks: -372,7 +372,7 @@ def sequence():; -454,6 +454,8 @@ def _muse_collective_policy_worker(rank, world_size, device):; symbols: sequence, _muse_collective_policy_worker, raw, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +69/-25 (94 lines); hunks: -102,7 +102,10 @@ class MuseIrisState:; -240,7 +243,14 @@ def __init__(; symbols: MuseIrisState, __init__, reduce, all_gather_owned_rows
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -36,6 +36,7 @@
+    mm,
@@ -130,8 +131,17 @@
+# Row limit of the generic column gather and the NVLS mailbox.
-_gather_workspaces: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}
+# Row limit of the fused gather + RMSNorm + MXFP4 pre-expert path. It is the
+# TP4 Lamport mailbox capacity (43 * 4096 elements, i.e. 172 rows of a
diff -- test/runtime/models/test_muse_spark.py
@@ -418,6 +418,12 @@ def all_gather_owned_rows(
+    def all_gather_owned_stream_bf16(
+        self, stream: torch.Tensor, global_rows: int
+    ) -> torch.Tensor:
+        assert stream.dtype == torch.float32
+        return self.all_gather_owned_rows(stream.bfloat16(), global_rows, False)
@@ -1553,15 +1559,17 @@ def test_attention_output_preserves_dense_projection(
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -372,7 +372,7 @@ def sequence():
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +47/-24; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +69/-25
  - tests: `test/runtime/models/test_muse_spark.py` modified +55/-11; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +287/-2
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2901 - perf(amd): reduce Muse expert TP8 routes on their token owners

- Link: https://github.com/lightseekorg/tokenspeed/pull/2901
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `397ed697995d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +604/-19, 774 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +26/-1 (27 lines); hunks: -1190,6 +1190,22 @@ def _reduce_expert_routes(; -1401,7 +1417,9 @@ def _acquire_route_destination(; symbols: _reduce_expert_routes, _acquire_route_destination, prepare_communication_runtime, __init__, touching `_reduce_expert_routes, _acquire_route_destination, prepare_communication_runtime`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +292/-16 (308 lines); hunks: -1073,6 +1073,63 @@ def test_routed_lamport_polling_codegen(rank):; -1382,7 +1439,7 @@ def _muse_routed_lamport_worker(rank, world_size, device):; symbols: test_routed_lamport_polling_codegen, test_route_sum_gather_lamport_polling_codegen, test_attntail_lamport_polling_codegen, _muse_routed_lamport_worker, touching `test_routed_lamport_polling_codegen, test_route_sum_gather_lamport_polling_codegen, test_attntail_lamport_polling_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +140/-0 (140 lines); hunks: -61,6 +61,7; -213,6 +214,19 @@ def __init__(; symbols: __init__, all_reduce_routed_rmsnorm_sum, can_reduce_scatter_routed_rmsnorm_sum_all_gather, reduce_scatter_routed_rmsnorm_sum_all_gather, touching `__init__, all_reduce_routed_rmsnorm_sum, can_reduce_scatter_routed_rmsnorm_sum_all_gather`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +114/-0 (114 lines); hunks: -32,6 +32,7; -303,3 +304,116 @@ def iris_routed_rmsnorm_weighted_sum_write_through(; symbols: iris_routed_rmsnorm_weighted_sum_write_through, iris_fused_routed_rmsnorm_sum_lamport_allgather, touching `iris_routed_rmsnorm_weighted_sum_write_through, iris_fused_routed_rmsnorm_sum_lamport_allgather`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +26/-1 (27 lines); hunks: -1190,6 +1190,22 @@ def _reduce_expert_routes(; -1401,7 +1417,9 @@ def _acquire_route_destination(; symbols: _reduce_expert_routes, _acquire_route_destination, prepare_communication_runtime, __init__
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +292/-16 (308 lines); hunks: -1073,6 +1073,63 @@ def test_routed_lamport_polling_codegen(rank):; -1382,7 +1439,7 @@ def _muse_routed_lamport_worker(rank, world_size, device):; symbols: test_routed_lamport_polling_codegen, test_route_sum_gather_lamport_polling_codegen, test_attntail_lamport_polling_codegen, _muse_routed_lamport_worker
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +140/-0 (140 lines); hunks: -61,6 +61,7; -213,6 +214,19 @@ def __init__(; symbols: __init__, all_reduce_routed_rmsnorm_sum, can_reduce_scatter_routed_rmsnorm_sum_all_gather, reduce_scatter_routed_rmsnorm_sum_all_gather
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +114/-0 (114 lines); hunks: -32,6 +32,7; -303,3 +304,116 @@ def iris_routed_rmsnorm_weighted_sum_write_through(; symbols: iris_routed_rmsnorm_weighted_sum_write_through, iris_fused_routed_rmsnorm_sum_lamport_allgather
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1190,6 +1190,22 @@ def _reduce_expert_routes(
+            if (
+                not owned_rows
+                and route_map is None
+                and iris is not None
+                and iris.can_reduce_scatter_routed_rmsnorm_sum_all_gather(num_tokens)
+            ):
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1073,6 +1073,63 @@ def test_routed_lamport_polling_codegen(rank):
+def test_route_sum_gather_lamport_polling_codegen():
+    """Keep the expert TP8 route-sum gather's polls batched on the retry path.
+    Each subgroup polls its own 16-byte packs: a retry issues all seven peer
+    reads before waiting and branches on one subgroup lane mask, with no
+    workgroup barrier inside the loop.
+    """
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -61,6 +61,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +26/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +140/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +114/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +292/-16
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2902 - perf(amd): split Muse expert TP8 prefill down projection by columns

- Link: https://github.com/lightseekorg/tokenspeed/pull/2902
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `7c85ba1e78f4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +2342/-108, 3055 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-0 (129 lines); hunks: -53,11 +53,13; -95,6 +97,7; symbols: __init__, _quantized_combined, _column_split_combined, _acquire_route_destination, touching `__init__, _quantized_combined, _column_split_combined`; `test/runtime/models/test_muse_spark.py` modified +46/-0 (46 lines); hunks: -55,9 +55,11; -1398,6 +1400,49 @@ def combine(tokens: int, prepared: object) -> None:; symbols: combine, test_communication_fallback_frees_the_column_split_down_copy, test_weight_update_is_refused_before_writing_with_a_column_split_down_copy, test_select_experts_routes_in_the_topk_kernel_when_prepared, touching `combine, test_communication_fallback_frees_the_column_split_down_copy, test_weight_update_is_refused_before_writing_with_a_column_split_down_copy`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +293/-0 (293 lines); hunks: -55,6 +55,10; -75,6 +79,9; symbols: heap_bytes, _intermediate_gather_buffers, __init__, touching `heap_bytes, _intermediate_gather_buffers, __init__`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return, touching `iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-0 (129 lines); hunks: -53,11 +53,13; -95,6 +97,7; symbols: __init__, _quantized_combined, _column_split_combined, _acquire_route_destination
  - `test/runtime/models/test_muse_spark.py` modified +46/-0 (46 lines); hunks: -55,9 +55,11; -1398,6 +1400,49 @@ def combine(tokens: int, prepared: object) -> None:; symbols: combine, test_communication_fallback_frees_the_column_split_down_copy, test_weight_update_is_refused_before_writing_with_a_column_split_down_copy, test_select_experts_routes_in_the_topk_kernel_when_prepared
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +293/-0 (293 lines); hunks: -55,6 +55,10; -75,6 +79,9; symbols: heap_bytes, _intermediate_gather_buffers, __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +255/-7 (262 lines); hunks: -289,6 +289,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):; -728,7 +729,10 @@ def _prepare_muse_backend(world_size, projection, moe, *, e...; symbols: _muse_state, _prepare_muse_backend, _muse_tp_routes_worker, _muse_tp_route_scatter_worker
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -53,11 +53,13 @@
+    moe_sorted_gate_up,
+    warmup_moe_sorted_prefill,
@@ -95,6 +97,7 @@
+from tokenspeed.runtime.layers.moe.down_columns import MoEDownColumns
@@ -1158,6 +1161,32 @@ def __init__(
+        # At expert TP8 (EP1) on gfx950, owned-row prefill gathers MXFP4
diff -- test/runtime/models/test_muse_spark.py
@@ -55,9 +55,11 @@
+from tokenspeed.runtime.layers.moe.down_columns import MoEDownColumns
+from tokenspeed.runtime.models.base.weight_update import weight_update_session
@@ -1398,6 +1400,49 @@ def combine(tokens: int, prepared: object) -> None:
+def test_communication_fallback_frees_the_column_split_down_copy() -> None:
+    """Only the Iris intermediate exchange reads the copy; without it, free it."""
+    mlp = SimpleNamespace(down_columns=MoEDownColumns(2, 16, 64, tp_rank=0, tp_size=8))
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -55,6 +55,10 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +293/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` added +281/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py` modified +10/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/__init__.py` modified +8/-0
  - tests: `test/runtime/models/test_muse_spark.py` modified +46/-0; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +255/-7
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2903 - perf(amd): fuse the Muse expert TP8 decode route all-reduce and norm

- Link: https://github.com/lightseekorg/tokenspeed/pull/2903
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `f0d73294411d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +827/-9, 950 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +19/-0 (19 lines); hunks: -1219,6 +1219,23 @@ def _reduce_expert_routes(; -1501,6 +1518,8 @@ def _acquire_route_destination(; symbols: _reduce_expert_routes, _acquire_route_destination, touching `_reduce_expert_routes, _acquire_route_destination`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +401/-0 (401 lines); hunks: -30,6 +30,8; -417,3 +419,402 @@ def iris_fused_routed_rmsnorm_sum_lamport_allgather(; symbols: iris_fused_routed_rmsnorm_sum_lamport_allgather, _iris_column_routes_offsets, _iris_column_routes_send, _iris_column_routes_complete, touching `iris_fused_routed_rmsnorm_sum_lamport_allgather, _iris_column_routes_offsets, _iris_column_routes_send`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +251/-0 (251 lines); hunks: -1241,6 +1241,59 @@ def test_gather_lamport_polling_codegen():; -2250,9 +2303,23 @@ def run():; symbols: test_gather_lamport_polling_codegen, test_column_routes_lamport_codegen, test_moetail_lamport_codegen, run, touching `test_gather_lamport_polling_codegen, test_column_routes_lamport_codegen, test_moetail_lamport_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +142/-0 (142 lines); hunks: -64,6 +64,7; -166,8 +167,54 @@ def heap_bytes(; symbols: heap_bytes, _column_routes_max_rows, _column_routes_words, _intermediate_gather_buffers, touching `heap_bytes, _column_routes_max_rows, _column_routes_words`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +19/-0 (19 lines); hunks: -1219,6 +1219,23 @@ def _reduce_expert_routes(; -1501,6 +1518,8 @@ def _acquire_route_destination(; symbols: _reduce_expert_routes, _acquire_route_destination
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +401/-0 (401 lines); hunks: -30,6 +30,8; -417,3 +419,402 @@ def iris_fused_routed_rmsnorm_sum_lamport_allgather(; symbols: iris_fused_routed_rmsnorm_sum_lamport_allgather, _iris_column_routes_offsets, _iris_column_routes_send, _iris_column_routes_complete
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +251/-0 (251 lines); hunks: -1241,6 +1241,59 @@ def test_gather_lamport_polling_codegen():; -2250,9 +2303,23 @@ def run():; symbols: test_gather_lamport_polling_codegen, test_column_routes_lamport_codegen, test_moetail_lamport_codegen, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +142/-0 (142 lines); hunks: -64,6 +64,7; -166,8 +167,54 @@ def heap_bytes(; symbols: heap_bytes, _column_routes_max_rows, _column_routes_words, _intermediate_gather_buffers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1219,6 +1219,23 @@ def _reduce_expert_routes(
+            if (
+                not owned_rows
+                and route_map is None
+                and iris is not None
+                and iris.can_reduce_column_routed_rmsnorm_sum(num_tokens)
+            ):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py
@@ -30,6 +30,8 @@
+    _iris_sanitize_lamport_bf16x2,
+    _iris_subgroup_any,
@@ -417,3 +419,402 @@ def iris_fused_routed_rmsnorm_sum_lamport_allgather(
+# Column-owned route completion. A route row holds 4096 BF16 features, 2048
+# 32-bit words in the mailboxes; each of the eight ranks owns a 512-feature
+# slice (256 words) of every route.
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1241,6 +1241,59 @@ def test_gather_lamport_polling_codegen():
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +19/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +401/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +142/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +251/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2957 - fix(amd): wait for every wave's stores to reach L2 before a release

- Link: https://github.com/lightseekorg/tokenspeed/pull/2957
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `df28b51e7762`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +389/-0, 540 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-0 (53 lines); hunks: -1073,6 +1073,56 @@ def test_routed_lamport_polling_codegen(rank):; -1563,6 +1613,7 @@ def run():; symbols: test_routed_lamport_polling_codegen, test_routed_pull_stores_reach_l2_before_release, test_route_sum_gather_lamport_polling_codegen, run, touching `test_routed_lamport_polling_codegen, test_routed_pull_stores_reach_l2_before_release, test_route_sum_gather_lamport_polling_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +6/-0 (6 lines); hunks: -54,6 +54,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; -97,6 +98,11 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, touching `iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +2/-0 (2 lines); hunks: -1200,6 +1200,7 @@ def all_reduce_routed_rmsnorm_sum(; -1455,6 +1456,7 @@ def all_gather_rmsnorm_mxfp4_quant(; symbols: all_reduce_routed_rmsnorm_sum, all_gather_rmsnorm_mxfp4_quant, touching `all_reduce_routed_rmsnorm_sum, all_gather_rmsnorm_mxfp4_quant`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-0 (53 lines); hunks: -1073,6 +1073,56 @@ def test_routed_lamport_polling_codegen(rank):; -1563,6 +1613,7 @@ def run():; symbols: test_routed_lamport_polling_codegen, test_routed_pull_stores_reach_l2_before_release, test_route_sum_gather_lamport_polling_codegen, run
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +6/-0 (6 lines); hunks: -54,6 +54,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; -97,6 +98,11 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +2/-0 (2 lines); hunks: -1200,6 +1200,7 @@ def all_reduce_routed_rmsnorm_sum(; -1455,6 +1456,7 @@ def all_gather_rmsnorm_mxfp4_quant(; symbols: all_reduce_routed_rmsnorm_sum, all_gather_rmsnorm_mxfp4_quant
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1073,6 +1073,56 @@ def test_routed_lamport_polling_codegen(rank):
+def test_routed_pull_stores_reach_l2_before_release():
+    """Every subgroup's routed sum reaches L2 before the readiness release.
+    All eight subgroups store the token sum into the symmetric input, and the
+    release run by one thread waits only for its own subgroup's stores.
+    Compile without launching and check that, on every path, each subgroup
+    runs s_waitcnt vmcnt(0) before the barrier preceding the release. The
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py
@@ -54,6 +54,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(
+    WAIT_STORES: gl.constexpr,
@@ -97,6 +98,11 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(
+    # The barrier the compiler inserts before the one-thread release does not
+    # wait for memory, and the releasing thread's buffer_wbl2 and s_waitcnt
+    # vmcnt(0) cover only its own subgroup's stores. So each subgroup first
+    # waits until its stores reach L2 (s_waitcnt vmcnt(0) on gfx950).
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -1200,6 +1200,7 @@ def all_reduce_routed_rmsnorm_sum(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-0
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +6/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +2/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3120 - perf(amd): fuse muse spark's decode layer boundaries into fewer launches

- Link: https://github.com/lightseekorg/tokenspeed/pull/3120
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` and 7 files; associated commits `10173bb9b55a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +4305/-331, 5562 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +316/-84 (400 lines); hunks: -34,8 +34,10; -133,6 +135,8; symbols: forward_with_mailbox, forward_rmsnorm, forward_mxfp4, forward, touching `forward_with_mailbox, forward_rmsnorm, forward_mxfp4`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +863/-1 (864 lines); hunks: -21,13 +21,28; -485,4 +500,851 @@ def iris_fused_lamport_allreduce_muse_attntail(; symbols: iris_fused_lamport_allreduce_muse_attntail, _muse_attntail_wait_buffer, muse_attntail_store_attention, muse_attntail_attention, touching `iris_fused_lamport_allreduce_muse_attntail, _muse_attntail_wait_buffer, muse_attntail_store_attention`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +693/-19 (712 lines); hunks: -277,6 +277,58 @@ def test_iris_column_all_gather(world_size):; -977,14 +1029,21 @@ def sequence():; symbols: test_iris_column_all_gather, _lamport_gather_rmsnorm_worker, run, test_iris_lamport_gather_rmsnorm_matches_affine_rmsnorm, touching `test_iris_column_all_gather, _lamport_gather_rmsnorm_worker, run`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +405/-128 (533 lines); hunks: -18,7 +18,19; -32,63 +44,151; symbols: _send_layout, _row_layout, _iris_muse_moetail_send, iris_muse_moetail_project_weights, touching `_send_layout, _row_layout, _iris_muse_moetail_send`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +316/-84 (400 lines); hunks: -34,8 +34,10; -133,6 +135,8; symbols: forward_with_mailbox, forward_rmsnorm, forward_mxfp4, forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +863/-1 (864 lines); hunks: -21,13 +21,28; -485,4 +500,851 @@ def iris_fused_lamport_allreduce_muse_attntail(; symbols: iris_fused_lamport_allreduce_muse_attntail, _muse_attntail_wait_buffer, muse_attntail_store_attention, muse_attntail_attention
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +693/-19 (712 lines); hunks: -277,6 +277,58 @@ def test_iris_column_all_gather(world_size):; -977,14 +1029,21 @@ def sequence():; symbols: test_iris_column_all_gather, _lamport_gather_rmsnorm_worker, run, test_iris_lamport_gather_rmsnorm_matches_affine_rmsnorm
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +405/-128 (533 lines); hunks: -18,7 +18,19; -32,63 +44,151; symbols: _send_layout, _row_layout, _iris_muse_moetail_send, iris_muse_moetail_project_weights
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +520/-10 (530 lines); hunks: -34,6 +34,7; -44,6 +45,7; symbols: MuseIrisState, heap_bytes, _attntail_supported, _attntail_buffers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -34,8 +34,10 @@
+    fp32_router_gemv_execute_with_mm,
+    fp32_router_gemv_with_mm_supported,
@@ -133,6 +135,8 @@
+    from tokenspeed.runtime.layers.attention.backends.base import DecodeKVView
@@ -409,6 +413,29 @@ def forward_with_mailbox(
+    def forward_rmsnorm(self, x: torch.Tensor, norm: MuseSparkRMSNorm) -> torch.Tensor:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -21,13 +21,28 @@
-from tokenspeed_kernel._triton import gl, gluon
+from tokenspeed_kernel._triton import gl, gluon, tl
+    _iris_sanitize_lamport_bf16,
+    _iris_wait_lamport_slots,
+    iris_lamport_twoshot_ag_push,
+    iris_lamport_twoshot_rs_wait_reduce,
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -277,6 +277,58 @@ def test_iris_column_all_gather(world_size):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +316/-84; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +863/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/moetail.py` modified +405/-128; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +520/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +129/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +127/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +693/-19; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_moetail_gfx950.py` added +129/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_moetail_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3155 - refactor(amd): split extern intrinsics into per-category libraries

- Link: https://github.com/lightseekorg/tokenspeed/pull/3155
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `b6218ed1a4e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 33 files, +489/-322, 1302 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +6/-6 (12 lines); hunks: -1333,7 +1333,7 @@ def _sliding_tail_assembly() -> str:; -1402,7 +1402,7 @@ def _sliding_tail_assembly() -> str:; symbols: _sliding_tail_assembly, test_sliding_attntail_page_loads_keep_copies_in_flight, test_moetail_lamport_codegen, touching `_sliding_tail_assembly, test_sliding_attntail_page_loads_keep_copies_in_flight, test_moetail_lamport_codegen`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +4/-4 (8 lines); hunks: -81,7 +81,7; -1568,7 +1568,7 @@ def sliding_attention_boundary(; symbols: sliding_attention_boundary, gemv_all_gather_boundary, touching `sliding_attention_boundary, gemv_all_gather_boundary`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +6/-6 (12 lines); hunks: -1333,7 +1333,7 @@ def _sliding_tail_assembly() -> str:; -1402,7 +1402,7 @@ def _sliding_tail_assembly() -> str:; symbols: _sliding_tail_assembly, test_sliding_attntail_page_loads_keep_copies_in_flight, test_moetail_lamport_codegen
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +4/-4 (8 lines); hunks: -81,7 +81,7; -1568,7 +1568,7 @@ def sliding_attention_boundary(; symbols: sliding_attention_boundary, gemv_all_gather_boundary
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1333,7 +1333,7 @@ def _sliding_tail_assembly() -> str:
-    from tokenspeed_kernel_amd._scheduling import sched_compile_options
+    from tokenspeed_kernel_amd._extern import extern_compile_options
@@ -1402,7 +1402,7 @@ def _sliding_tail_assembly() -> str:
-        options=sched_compile_options(),
+        options=extern_compile_options(),
@@ -1472,7 +1472,7 @@ def test_sliding_attntail_page_loads_keep_copies_in_flight(rows):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -81,7 +81,7 @@
-    from tokenspeed_kernel_amd._scheduling import sched_compile_options
+    from tokenspeed_kernel_amd._extern import extern_compile_options
@@ -1568,7 +1568,7 @@ def sliding_attention_boundary(
-            **sched_compile_options(),
+            **extern_compile_options(),
@@ -1770,8 +1770,8 @@ def gemv_all_gather_boundary(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +6/-6
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +4/-4
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3122 - perf(spec): shorten the dflash2 draft step and keep sampling vocab-sharded

- Link: https://github.com/lightseekorg/tokenspeed/pull/3122
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `885ede9ebc1f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 58 files, +4764/-530, 6578 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +24/-10 (34 lines); hunks: -302,7 +302,10 @@ def __init__(self, value: float) -> None:; -353,7 +356,7 @@ def on_target_capture(self, capture_idx: int, hidden: torch....; symbols: __init__, forward, on_target_capture, _tapping_model, touching `__init__, forward, on_target_capture`; `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-2 (15 lines); hunks: -2268,12 +2268,23 @@ def _capture(; symbols: _capture, touching `_capture`; `python/tokenspeed/runtime/layers/quantization/__init__.py` modified +4/-0 (4 lines); hunks: -26,6 +26,9; -34,6 +37,7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/__init__.py` modified +101/-0 (101 lines); hunks: -39,6 +39,10; -230,8 +234,105 @@ def eagle4_candidate_tail(; symbols: eagle4_candidate_tail, vocab_shard_topk_supports, vocab_topk_merge_supports, vocab_shard_topk, touching `eagle4_candidate_tail, vocab_shard_topk_supports, vocab_topk_merge_supports`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +24/-10 (34 lines); hunks: -302,7 +302,10 @@ def __init__(self, value: float) -> None:; -353,7 +356,7 @@ def on_target_capture(self, capture_idx: int, hidden: torch....; symbols: __init__, forward, on_target_capture, _tapping_model
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-2 (15 lines); hunks: -2268,12 +2268,23 @@ def _capture(; symbols: _capture
  - `python/tokenspeed/runtime/layers/quantization/__init__.py` modified +4/-0 (4 lines); hunks: -26,6 +26,9; -34,6 +37,7
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/__init__.py` modified +101/-0 (101 lines); hunks: -39,6 +39,10; -230,8 +234,105 @@ def eagle4_candidate_tail(; symbols: eagle4_candidate_tail, vocab_shard_topk_supports, vocab_topk_merge_supports, vocab_shard_topk
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +57/-1 (58 lines); hunks: -98,6 +98,8; -1942,6 +1944,57 @@ def mv_weight_split(weight: torch.Tensor) -> torch.Tensor...; symbols: mv_weight_split, mv_fp8_weight, _select_mv_weightless_rmsnorm_gated_sigmoid, kimi3_router_projection
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -302,7 +302,10 @@ def __init__(self, value: float) -> None:
-        self.comm_manager = SimpleNamespace(gather_residual=lambda rows, ctx: rows)
+        self.comm_manager = SimpleNamespace(
+            gather_residual=lambda rows, ctx: rows,
+            needs_pre_attn_all_gather=lambda: False,
+        )
@@ -353,7 +356,7 @@ def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2268,12 +2268,23 @@ def _capture(
-        full rows; the other layers keep the owned-row layout.
+        full rows; the other layers keep the owned-row layout. A forward's
+        capture sink copies each tap into its own storage, rounding as it
+        copies, so on full rows it gets the FP32 residual itself. The sink
+        may run an attention-TP collective here (DFlash gathers its context
+        columns at the last tap), so no borrowed Iris output may be live
diff -- python/tokenspeed/runtime/layers/quantization/__init__.py
@@ -26,6 +26,9 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +24/-10; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +16/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +13/-2; `python/tokenspeed/runtime/layers/quantization/__init__.py` modified +4/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/__init__.py` modified +101/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +57/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +3/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/sampling/triton/__init__.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3118 - fix: close warmup gaps and gate gfx950 inline asm

- Link: https://github.com/lightseekorg/tokenspeed/pull/3118
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `76f1b59b2dcb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +1232/-20, 1387 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-0 (2 lines); hunks: -2850,6 +2850,8 @@ def prepare_communication_runtime(self, max_num_tokens: in...; symbols: prepare_communication_runtime, touching `prepare_communication_runtime`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +24/-0 (24 lines); hunks: -646,6 +646,29 @@ def sequence():; -4291,6 +4314,7 @@ def check(expected, targets, step_index):; symbols: sequence, _muse_pull_warmup_worker, _muse_owned_packet_worker, check, touching `sequence, _muse_pull_warmup_worker, _muse_owned_packet_worker`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +5/-0 (5 lines); hunks: -2039,6 +2039,11 @@ def reduce_scatter_routed_rmsnorm_sum_all_gather(; symbols: reduce_scatter_routed_rmsnorm_sum_all_gather, warmup_reduce_outputs, warmup_reduce_scatter_routed_rmsnorm_sum_all_gather, touching `reduce_scatter_routed_rmsnorm_sum_all_gather, warmup_reduce_outputs, warmup_reduce_scatter_routed_rmsnorm_sum_all_gather`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-0 (2 lines); hunks: -2850,6 +2850,8 @@ def prepare_communication_runtime(self, max_num_tokens: in...; symbols: prepare_communication_runtime
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +24/-0 (24 lines); hunks: -646,6 +646,29 @@ def sequence():; -4291,6 +4314,7 @@ def check(expected, targets, step_index):; symbols: sequence, _muse_pull_warmup_worker, _muse_owned_packet_worker, check
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +5/-0 (5 lines); hunks: -2039,6 +2039,11 @@ def reduce_scatter_routed_rmsnorm_sum_all_gather(; symbols: reduce_scatter_routed_rmsnorm_sum_all_gather, warmup_reduce_outputs, warmup_reduce_scatter_routed_rmsnorm_sum_all_gather
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2850,6 +2850,8 @@ def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
+        # Startup might not reduce any payload in the two-shot pull's window.
+        state.warmup_reduce_outputs()
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -646,6 +646,29 @@ def sequence():
+def _muse_pull_warmup_worker(rank, world_size, device):
+    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
+        iris_pull_twoshot_allreduce,
+    )
+    from utils import assert_no_triton_compile
+    # Past the push and Lamport two-shot windows, below the owned-row path:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -2039,6 +2039,11 @@ def reduce_scatter_routed_rmsnorm_sum_all_gather(
+    def warmup_reduce_outputs(self) -> None:
+        """Compile the two-shot pull that ``reduce_outputs`` takes between
+        the Lamport two-shot and owned-row windows, without running it."""
+        self.reduction.warmup_pull_two_shot(self.gather.output)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +5/-0
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +24/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3193 - ci: skip kernel unit tests for runtime-only pull requests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3193
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `0a3b2b41d6e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +1978/-1475, 3750 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _kernel_test_utils, _get_open_port, _skip_if_unsupported, _spawn_and_collect, touching `_kernel_test_utils, _get_open_port, _skip_if_unsupported`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-1001 (1001 lines); hunks: -25,7 +25,6; -806,268 +805,6 @@ def one(item):; symbols: one, _prepare_muse_backend, _muse_owned_qkvg_worker, make_inputs, touching `one, _prepare_muse_backend, _muse_owned_qkvg_worker`; `python/tokenspeed/runtime/layers/dense/nvfp4.py` modified +6/-60 (66 lines); hunks: -24,10 +24,16; -312,63 +318,3 @@ def apply(self, layer, x, bias=None):; symbols: apply, swizzle_blockscale_2d, round_up, interleave_linear_and_gate, touching `apply, swizzle_blockscale_2d, round_up`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/_cute_dsl/nvfp4_gemm_swiglu_layout.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: swizzle_blockscale_2d, round_up, interleave_linear_and_gate, touching `swizzle_blockscale_2d, round_up, interleave_linear_and_gate`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` added +1128/-0 (1128 lines); hunks: -0,0 +1,1128; symbols: _kernel_test_utils, _get_open_port, _skip_if_unsupported, _spawn_and_collect
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-1001 (1001 lines); hunks: -25,7 +25,6; -806,268 +805,6 @@ def one(item):; symbols: one, _prepare_muse_backend, _muse_owned_qkvg_worker, make_inputs
  - `python/tokenspeed/runtime/layers/dense/nvfp4.py` modified +6/-60 (66 lines); hunks: -24,10 +24,16; -312,63 +318,3 @@ def apply(self, layer, x, bias=None):; symbols: apply, swizzle_blockscale_2d, round_up, interleave_linear_and_gate
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/_cute_dsl/nvfp4_gemm_swiglu_layout.py` added +80/-0 (80 lines); hunks: -0,0 +1,80; symbols: swizzle_blockscale_2d, round_up, interleave_linear_and_gate
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +7/-0 (7 lines); hunks: -30,6 +30,10; -85,6 +89,9
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -0,0 +1,1128 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -25,7 +25,6 @@
-from types import SimpleNamespace
@@ -806,268 +805,6 @@ def one(item):
-def _prepare_muse_backend(world_size, projection, moe, *, expert_tp_size):
-    from tokenspeed.runtime.distributed import process_group_manager as pgm
-    from tokenspeed.runtime.distributed.comm_backend.registry import (
-        initialize_comm_backend,
diff -- python/tokenspeed/runtime/layers/dense/nvfp4.py
@@ -24,10 +24,16 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` added +1128/-0; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-1001
  - runtime: `python/tokenspeed/runtime/layers/dense/nvfp4.py` modified +6/-60; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/_cute_dsl/nvfp4_gemm_swiglu_layout.py` added +80/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py` modified +7/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3209 - ci: skip a model's tasks when a pull request changes only other models

- Link: https://github.com/lightseekorg/tokenspeed/pull/3209
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; associated commits `b1987d9914b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +511/-11, 764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +5/-0 (5 lines); hunks: -5,6 +5,11 @@ workflow_stage: model-test.
- Code diff details:
  - `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +5/-0 (5 lines); hunks: -5,6 +5,11 @@ workflow_stage: model-test
- Key code excerpts:

```diff
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -5,6 +5,11 @@ workflow_stage: model-test
+# The model modules this task serves; pull requests changing only other models skip it.
+model_sources:
+  - python/tokenspeed/runtime/models/muse_spark.py
+  - python/tokenspeed/runtime/models/muse_spark_audio.py
+  - python/tokenspeed/runtime/models/muse_spark_vision.py
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +5/-0
- Risk and verification: The selected diff files include tests in `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3098 - feat(lm-head): support tensor parallel heads across attention DP groups

- Link: https://github.com/lightseekorg/tokenspeed/pull/3098
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `07f628c8d427`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 42 files, +1121/-157, 2146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0 (1 lines); hunks: -3047,6 +3047,7 @@ def resolve_logits_processor(self, config: MuseSparkConfig...; symbols: resolve_logits_processor, touching `resolve_logits_processor`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0 (1 lines); hunks: -3047,6 +3047,7 @@ def resolve_logits_processor(self, config: MuseSparkConfig...; symbols: resolve_logits_processor
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -3047,6 +3047,7 @@ def resolve_logits_processor(self, config: MuseSparkConfig) -> LogitsProcessor:
+            attn_tp_size=self.mapping.attn.tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3268 - refactor(amd): replace inline-asm waits, votes and scans with LLVM intrinsics

- Link: https://github.com/lightseekorg/tokenspeed/pull/3268
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` and 6 files; associated commits `15d7b7c77442`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +197/-224, 1091 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +5/-5 (10 lines); hunks: -359,7 +359,7 @@ def iris_pull_allgather_rows(; -378,7 +378,7 @@ def iris_pull_allgather_rows(; symbols: iris_pull_allgather_rows, iris_fused_pull_allgather_rmsnorm_mxfp4, iris_fused_lamport_allgather_rmsnorm_mxfp4, iris_fused_lamport_allgather_rmsnorm, touching `iris_pull_allgather_rows, iris_fused_pull_allgather_rmsnorm_mxfp4, iris_fused_lamport_allgather_rmsnorm_mxfp4`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-2 (10 lines); hunks: -811,9 +811,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspe...; -840,7 +842,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspe...; symbols: _compile_gfx950, touching `_compile_gfx950`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` modified +4/-4 (8 lines); hunks: -134,7 +134,7 @@ def iris_pull_allgather_sorted_mxfp4_slices(; -215,7 +215,7 @@ def iris_column_routed_rmsnorm_sum_return(; symbols: iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return, touching `iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +4/-4 (8 lines); hunks: -104,7 +104,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; -264,7 +264,7 @@ def iris_fused_lamport_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, iris_fused_lamport_allreduce_routed_rmsnorm_sum, iris_routed_rmsnorm_weighted_sum_write_through, iris_fused_routed_rmsnorm_sum_lamport_allgather, touching `iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, iris_fused_lamport_allreduce_routed_rmsnorm_sum, iris_routed_rmsnorm_weighted_sum_write_through`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +5/-5 (10 lines); hunks: -359,7 +359,7 @@ def iris_pull_allgather_rows(; -378,7 +378,7 @@ def iris_pull_allgather_rows(; symbols: iris_pull_allgather_rows, iris_fused_pull_allgather_rmsnorm_mxfp4, iris_fused_lamport_allgather_rmsnorm_mxfp4, iris_fused_lamport_allgather_rmsnorm
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-2 (10 lines); hunks: -811,9 +811,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspe...; -840,7 +842,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspe...; symbols: _compile_gfx950
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` modified +4/-4 (8 lines); hunks: -134,7 +134,7 @@ def iris_pull_allgather_sorted_mxfp4_slices(; -215,7 +215,7 @@ def iris_column_routed_rmsnorm_sum_return(; symbols: iris_pull_allgather_sorted_mxfp4_slices, iris_column_routed_rmsnorm_sum_return
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +4/-4 (8 lines); hunks: -104,7 +104,7 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; -264,7 +264,7 @@ def iris_fused_lamport_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum, iris_fused_lamport_allreduce_routed_rmsnorm_sum, iris_routed_rmsnorm_weighted_sum_write_through, iris_fused_routed_rmsnorm_sum_lamport_allgather
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` modified +2/-2 (4 lines); hunks: -144,7 +144,7 @@ def iris_pull_allgather_moe_inputs(; -184,7 +184,7 @@ def iris_pull_allgather_moe_inputs(; symbols: iris_pull_allgather_moe_inputs
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py
@@ -359,7 +359,7 @@ def iris_pull_allgather_rows(
-        WAIT_VMEM(args=[], constraints="=r,~{memory}")
+        WAIT_VMEM()
@@ -378,7 +378,7 @@ def iris_pull_allgather_rows(
-    WAIT_VMEM(args=[], constraints="=r,~{memory}")
+    WAIT_VMEM()
@@ -443,7 +443,7 @@ def iris_fused_pull_allgather_rmsnorm_mxfp4(
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -811,9 +811,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspecialized=(), options=
-    at launch. ``options`` adds compile options (such as extern libraries).
+    at launch. ``options`` adds compile options. Every compile links the
+    extern intrinsic libraries.
+    from tokenspeed_kernel_amd._extern import extern_compile_options
@@ -840,7 +842,11 @@ def _compile_gfx950(fn, types, constexprs, num_warps, unspecialized=(), options=
-        options={"num_warps": num_warps, **(options or {})},
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py
@@ -134,7 +134,7 @@ def iris_pull_allgather_sorted_mxfp4_slices(
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +5/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/column_split.py` modified +4/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +4/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +2/-2; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +2/-2
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-2
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3278 - perf(muse-spark): let the mailbox consumers store this rank's block

- Link: https://github.com/lightseekorg/tokenspeed/pull/3278
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `8db8d25cc344`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +538/-83, 1408 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +91/-8 (99 lines); hunks: -514,10 +514,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defau...; -1883,6 +1883,89 @@ def record_publish(block, destination):; symbols: test_muse_spark_moe_matches_torch_reference, record_publish, test_gathered_projection_leaves_a_wider_block_for_the_consumer_to_publish, test_publish_leaves_only_small_batches_to_the_consumer, touching `test_muse_spark_moe_matches_torch_reference, record_publish, test_gathered_projection_leaves_a_wider_block_for_the_consumer_to_publish`; `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-27 (89 lines); hunks: -63,7 +63,10; -140,6 +143,8; symbols: forward_with_mailbox, forward_rmsnorm, weight_loader, _publish, touching `forward_with_mailbox, forward_rmsnorm, weight_loader`; `test/runtime/models/test_muse_spark_iris.py` modified +5/-3 (8 lines); hunks: -669,10 +669,12 @@ def _muse_tp_owned_forward_worker(; -689,7 +691,7 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker, touching `_muse_tp_owned_forward_worker`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +2/-0 (2 lines); hunks: -381,6 +381,7 @@ def _boundary_reference(stream, reduced, post, alpha, beta,...; -1996,6 +1997,7 @@ def _muse_moetail_reference(x, weight, stream, post, alpha...; symbols: _boundary_reference, _muse_moetail_reference, touching `_boundary_reference, _muse_moetail_reference`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +91/-8 (99 lines); hunks: -514,10 +514,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defau...; -1883,6 +1883,89 @@ def record_publish(block, destination):; symbols: test_muse_spark_moe_matches_torch_reference, record_publish, test_gathered_projection_leaves_a_wider_block_for_the_consumer_to_publish, test_publish_leaves_only_small_batches_to_the_consumer
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-27 (89 lines); hunks: -63,7 +63,10; -140,6 +143,8; symbols: forward_with_mailbox, forward_rmsnorm, weight_loader, _publish
  - `test/runtime/models/test_muse_spark_iris.py` modified +5/-3 (8 lines); hunks: -669,10 +669,12 @@ def _muse_tp_owned_forward_worker(; -689,7 +691,7 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +2/-0 (2 lines); hunks: -381,6 +381,7 @@ def _boundary_reference(stream, reduced, post, alpha, beta,...; -1996,6 +1997,7 @@ def _muse_moetail_reference(x, weight, stream, post, alpha...; symbols: _boundary_reference, _muse_moetail_reference
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -514,10 +514,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
-    output, sentinel = module_(
+    output, sentinel, publish = module_(
-    assert sentinel is None
+    assert sentinel is None and publish is None
@@ -1883,6 +1883,89 @@ def record_publish(block, destination):
+@requires_gpu
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -63,7 +63,10 @@
-from tokenspeed_kernel.ops.moe._cute_dsl.latent_down import KimiK3LatentDownOp
+from tokenspeed_kernel.ops.moe._cute_dsl.latent_down import (
+    KimiK3LatentDownOp,
+    MailboxPublish,
+)
@@ -140,6 +143,8 @@
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -669,10 +669,12 @@ def _muse_tp_owned_forward_worker(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +91/-8; `test/runtime/models/test_muse_spark_iris.py` modified +5/-3; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +62/-27
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3286 - perf(muse-spark): all-reduce the MoE tail inside the routed-sum kernel

- Link: https://github.com/lightseekorg/tokenspeed/pull/3286
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `e04f500eef9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +369/-33, 760 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +49/-0 (49 lines); hunks: -61,9 +61,11; -732,6 +734,30 @@ def _bind_mailbox(; symbols: _bind_mailbox, _no_route_sum_gemm, _bind_ep_all_reduce, _ScaledHeadNorm, touching `_bind_mailbox, _no_route_sum_gemm, _bind_ep_all_reduce`; `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -786,6 +786,7 @@ def reference(routes, mapping, rows, weights):; symbols: reference, touching `reference`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -248,6 +248,7 @@ def update(scale, empty_last_rank):; symbols: update, touching `update`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +49/-0 (49 lines); hunks: -61,9 +61,11; -732,6 +734,30 @@ def _bind_mailbox(; symbols: _bind_mailbox, _no_route_sum_gemm, _bind_ep_all_reduce, _ScaledHeadNorm
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -786,6 +786,7 @@ def reference(routes, mapping, rows, weights):; symbols: reference
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -248,6 +248,7 @@ def update(scale, empty_last_rank):; symbols: update
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -61,9 +61,11 @@
+    routed_sum_reduces_mailbox,
+    AllReduceMailbox,
@@ -732,6 +734,30 @@ def _bind_mailbox(
+def _no_route_sum_gemm(
+    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
+) -> torch.Tensor:
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -786,6 +786,7 @@ def reference(routes, mapping, rows, weights):
+                None,
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -248,6 +248,7 @@ def update(scale, empty_last_rank):
+                None,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +49/-0
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +1/-0; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3233 - feat(monokernel): Muse Spark single-request decode monokernels on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3233
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/muse_spark_config.py`, `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` and 56 files; associated commits `e43c28a7c2c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 111 files, +19297/-221, 20986 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` added +912/-0 (912 lines); hunks: -0,0 +1,912; symbols: _config_value, config_reasons, model_reasons, _attention_matches, touching `_config_value, config_reasons, model_reasons`; `python/tokenspeed/runtime/models/muse_spark_monokernel.py` added +789/-0 (789 lines); hunks: -0,0 +1,789; symbols: _gain, _bf16, _experts, model_reasons, touching `_gain, _bf16, _experts`; `python/tokenspeed/runtime/models/muse_spark.py` modified +107/-18 (125 lines); hunks: -121,6 +121,13; -2372,10 +2379,16 @@ def _widen_modelopt_exclusions(quant_config: Quantizatio...; symbols: _widen_modelopt_exclusions, MuseSparkMonokernelDecoderLayer, MuseSparkModel, with, touching `_widen_modelopt_exclusions, MuseSparkMonokernelDecoderLayer, MuseSparkModel`; `test/runtime/models/test_muse_spark.py` modified +77/-1 (78 lines); hunks: -60,6 +60,7; -325,6 +326,7 @@ def forward(; symbols: forward, test_forward_threads_attention_input_rows_between_layers, on_target_capture, _tapping_model, touching `forward, test_forward_threads_attention_input_rows_between_layers, on_target_capture`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` added +912/-0 (912 lines); hunks: -0,0 +1,912; symbols: _config_value, config_reasons, model_reasons, _attention_matches
  - `python/tokenspeed/runtime/models/muse_spark_monokernel.py` added +789/-0 (789 lines); hunks: -0,0 +1,789; symbols: _gain, _bf16, _experts, model_reasons
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +107/-18 (125 lines); hunks: -121,6 +121,13; -2372,10 +2379,16 @@ def _widen_modelopt_exclusions(quant_config: Quantizatio...; symbols: _widen_modelopt_exclusions, MuseSparkMonokernelDecoderLayer, MuseSparkModel, with
  - `test/runtime/models/test_muse_spark.py` modified +77/-1 (78 lines); hunks: -60,6 +60,7; -325,6 +326,7 @@ def forward(; symbols: forward, test_forward_threads_attention_input_rows_between_layers, on_target_capture, _tapping_model
  - `test/runtime/models/test_muse_spark_iris.py` modified +6/-1 (7 lines); hunks: -152,7 +152,12 @@ def _prepare_muse_backend(world_size, projection, moe, *, e...; symbols: _prepare_muse_backend
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py
@@ -0,0 +1,912 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/muse_spark_monokernel.py
@@ -0,0 +1,789 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -121,6 +121,13 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` added +912/-0; `python/tokenspeed/runtime/models/muse_spark_monokernel.py` added +789/-0; `python/tokenspeed/runtime/models/muse_spark.py` modified +107/-18; `python/tokenspeed/runtime/configs/muse_spark_config.py` modified +5/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` added +1825/-0
  - tests: `test/runtime/models/test_muse_spark.py` modified +77/-1; `test/runtime/models/test_muse_spark_iris.py` modified +6/-1; `test/runtime/models/test_muse_spark_audio.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/models/test_muse_spark_audio.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3366 - ci(monokernel): run the monokernel cross-GPU unit tests on two GPUs

- Link: https://github.com/lightseekorg/tokenspeed/pull/3366
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/benchmark/muse_spark_monokernel_gluon.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attn_tail_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` and 14 files; associated commits `a7b66cc3dbb6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1557/-300, 3067 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +379/-60 (439 lines); hunks: -42,7 +42,8; -81,7 +82,55 @@ def _all_experts(t: torch.Tensor) -> torch.Tensor:; symbols: _all_experts, _reference, _Shards, absent_columns, touching `_all_experts, _reference, _Shards`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` modified +172/-29 (201 lines); hunks: -37,6 +37,7; -53,36 +54,89; symbols: plan, _worker, _copy, _inputs, touching `plan, _worker, _copy`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: absent_columns, _word_regions, _segments, _values, touching `absent_columns, _word_regions, _segments`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` modified +110/-23 (133 lines); hunks: -36,6 +36,7; -128,6 +129,18 @@ def reference_head(parts, w, cos, sin, rotated: bool) -> to...; symbols: reference_head, rope_terms, _close_bf16, _far, touching `reference_head, rope_terms, _close_bf16`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +379/-60 (439 lines); hunks: -42,7 +42,8; -81,7 +82,55 @@ def _all_experts(t: torch.Tensor) -> torch.Tensor:; symbols: _all_experts, _reference, _Shards, absent_columns
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` modified +172/-29 (201 lines); hunks: -37,6 +37,7; -53,36 +54,89; symbols: plan, _worker, _copy, _inputs
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py` added +183/-0 (183 lines); hunks: -0,0 +1,183; symbols: absent_columns, _word_regions, _segments, _values
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` modified +110/-23 (133 lines); hunks: -36,6 +36,7; -128,6 +129,18 @@ def reference_head(parts, w, cos, sin, rotated: bool) -> to...; symbols: reference_head, rope_terms, _close_bf16, _far
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +93/-16 (109 lines); hunks: -36,6 +36,7; -56,6 +57,7; symbols: moe_tail_kernel, _inputs, _downstream
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py
@@ -42,7 +42,8 @@
-from monokernel_testing import payloads  # noqa: E402
+import muse_spark_standins as standins  # noqa: E402
+from monokernel_testing import payloads, words  # noqa: E402
@@ -81,7 +82,55 @@ def _all_experts(t: torch.Tensor) -> torch.Tensor:
-def _reference(sh, length, full, kernel_pooled, kernel_hp, dev):
+@dataclasses.dataclass(frozen=True)
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py
@@ -37,6 +37,7 @@
+import muse_spark_standins as standins  # noqa: E402
@@ -53,36 +54,89 @@
+ALL = tuple(range(WORLD))
-def _worker(rank: int, port: int, prefix: int) -> None:
+def _copy(step: int, layer: int) -> int:
+    """The peer copy of a launch: the copies alternate across forwards too."""
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py
@@ -0,0 +1,183 @@
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +379/-60; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` modified +172/-29; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py` added +183/-0; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` modified +110/-23; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +93/-16; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attn_tail_gfx950.py` modified +77/-21
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_standins.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3371 - feat(model): day 0 support for Inkling 2 Small

- Link: https://github.com/lightseekorg/tokenspeed/pull/3371
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark_iris.py`; associated commits `c485a46a1364`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 201 files, +30682/-903, 36311 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _muse_owned_qkvg_worker, make_inputs, touching `_muse_owned_qkvg_worker, make_inputs`; `python/tokenspeed/runtime/models/inkling2.py` added +893/-0 (893 lines); hunks: -0,0 +1,893; symbols: Inkling2LMHeadMethod, apply, Inkling2LogitsProcessor, __init__, touching `Inkling2LMHeadMethod, apply, Inkling2LogitsProcessor`; `python/tokenspeed/runtime/models/inkling2_mtp.py` added +844/-0 (844 lines); hunks: -0,0 +1,844; symbols: padded_shard_ids_to_vocab, vocab_ids_to_padded_shards, _norm, Inkling2MTPAttention, touching `padded_shard_ids_to_vocab, vocab_ids_to_padded_shards, _norm`; `python/tokenspeed/runtime/models/inkling2_attention.py` added +726/-0 (726 lines); hunks: -0,0 +1,726; symbols: _fp32_split_k_sums, FP32AccumulationLinearMethod, apply, apply_into, touching `_fp32_split_k_sums, FP32AccumulationLinearMethod, apply`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -231,6 +231,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _muse_owned_qkvg_worker, make_inputs
  - `python/tokenspeed/runtime/models/inkling2.py` added +893/-0 (893 lines); hunks: -0,0 +1,893; symbols: Inkling2LMHeadMethod, apply, Inkling2LogitsProcessor, __init__
  - `python/tokenspeed/runtime/models/inkling2_mtp.py` added +844/-0 (844 lines); hunks: -0,0 +1,844; symbols: padded_shard_ids_to_vocab, vocab_ids_to_padded_shards, _norm, Inkling2MTPAttention
  - `python/tokenspeed/runtime/models/inkling2_attention.py` added +726/-0 (726 lines); hunks: -0,0 +1,726; symbols: _fp32_split_k_sums, FP32AccumulationLinearMethod, apply, apply_into
  - `python/tokenspeed/runtime/layers/attention_residual.py` added +473/-0 (473 lines); hunks: -0,0 +1,473; symbols: PrecisionRMSNorm, __init__, forward, AttentionResidual
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -231,6 +231,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):
+        round_before_rope=False,
diff -- python/tokenspeed/runtime/models/inkling2.py
@@ -0,0 +1,893 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/inkling2_mtp.py
@@ -0,0 +1,844 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/models/inkling2.py` added +893/-0; `python/tokenspeed/runtime/models/inkling2_mtp.py` added +844/-0; `python/tokenspeed/runtime/models/inkling2_attention.py` added +726/-0; `python/tokenspeed/runtime/layers/attention_residual.py` added +473/-0; `python/tokenspeed/runtime/models/inkling2_vision.py` added +472/-0; `python/tokenspeed/runtime/configs/inkling2.py` added +398/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3338 - perf(muse-spark): run the BF16 expert layers through MoELayer

- Link: https://github.com/lightseekorg/tokenspeed/pull/3338
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; associated commits `61f4959be1dd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +370/-130, 706 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +58/-119 (177 lines); hunks: -51,8 +51,6; -1185,11 +1183,10 @@ def __init__(; symbols: __init__, MuseSparkMoE, touching `__init__, MuseSparkMoE`; `test/runtime/models/test_muse_spark.py` modified +11/-8 (19 lines); hunks: -547,6 +547,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(; -569,6 +570,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defaul...; symbols: test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_reloaded_gates_refresh_the_cached_coefficients_in_place, test_quantized_combined_prepares_routing_once_per_token_count, touching `test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_reloaded_gates_refresh_the_cached_coefficients_in_place`; `test/runtime/models/test_muse_spark_iris.py` modified +1/-1 (2 lines); hunks: -660,10 +660,10 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker, touching `_muse_tp_owned_forward_worker`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +58/-119 (177 lines); hunks: -51,8 +51,6; -1185,11 +1183,10 @@ def __init__(; symbols: __init__, MuseSparkMoE
  - `test/runtime/models/test_muse_spark.py` modified +11/-8 (19 lines); hunks: -547,6 +547,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(; -569,6 +570,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defaul...; symbols: test_muse_mxfp4_honors_quark_expert_exclusions, test_muse_spark_moe_matches_torch_reference, test_reloaded_gates_refresh_the_cached_coefficients_in_place, test_quantized_combined_prepares_routing_once_per_token_count
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-1 (2 lines); hunks: -660,10 +660,10 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -51,8 +51,6 @@
-    bf16_moe_routes,
-    bf16_moe_routes_warmup,
@@ -1185,11 +1183,10 @@ def __init__(
-    The experts run as raw BF16 weights through the portable Triton route
-    kernel, or as FP4 weights through ``MoELayer``'s planned kernel when the
-    checkpoint quantizes this layer. Both arms finish with the same post-expert
diff -- test/runtime/models/test_muse_spark.py
@@ -547,6 +547,7 @@ def test_muse_mxfp4_honors_quark_expert_exclusions(
+    assert kept.experts.supports_deferred_finalize is True
@@ -569,6 +570,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
+    # The planned expert kernel may repack its weights; keep the loaded layout.
+    w13 = module_.experts.w13_weight.detach().clone()
+    w2 = module_.experts.w2_weight.detach().clone()
+    module_.experts.process_weights_after_loading(module_.experts)
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -660,10 +660,10 @@ def _muse_tp_owned_forward_worker(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +58/-119
  - tests: `test/runtime/models/test_muse_spark.py` modified +11/-8; `test/runtime/models/test_muse_spark_iris.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3409 - test(muse_spark): give the norm finite values before comparing

- Link: https://github.com/lightseekorg/tokenspeed/pull/3409
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `482694a98bd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +3/-0 (3 lines); hunks: -1519,6 +1519,9 @@ def test_weight_update_is_refused_before_writing_with_a_co...; symbols: test_weight_update_is_refused_before_writing_with_a_column_split_down_copy, touching `test_weight_update_is_refused_before_writing_with_a_column_split_down_copy`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +3/-0 (3 lines); hunks: -1519,6 +1519,9 @@ def test_weight_update_is_refused_before_writing_with_a_co...; symbols: test_weight_update_is_refused_before_writing_with_a_column_split_down_copy
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -1519,6 +1519,9 @@ def test_weight_update_is_refused_before_writing_with_a_column_split_down_copy(
+    # The parameters are allocated uninitialized and may hold NaN, which
+    # never compares equal; give the norm finite values.
+    norm.data.fill_(1.0)
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3082 - feat(k3.1): support KV/context parallelism on gfx950 and serve startup requests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3082
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `9159a6443d84`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 120 files, +10011/-878, 14999 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +2/-0 (2 lines); hunks: -33,6 +33,7; -1217,6 +1218,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):; symbols: attend, touching `attend`; `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +627/-61 (688 lines); hunks: -28,10 +28,14; -45,6 +49,10; symbols: DSAQueryShardMetadata, HistoryPrefillGroup, send_pages, HistoryPrefillPlan, touching `DSAQueryShardMetadata, HistoryPrefillGroup, send_pages`; `python/tokenspeed/runtime/models/glm5.py` modified +244/-59 (303 lines); hunks: -51,14 +51,17; -173,6 +176,13 @@ class GlmDsaDecodeTopK:; symbols: GlmDsaDecodeTopK, GlmDsaSparseAttentionMixin, _slice_decode_topk, _retire_decode_workspace, touching `GlmDsaDecodeTopK, GlmDsaSparseAttentionMixin, _slice_decode_topk`; `python/tokenspeed/runtime/layers/attention/backends/paged/mla.py` modified +284/-7 (291 lines); hunks: -25,14 +25,18; -49,6 +53,16; symbols: _dcp_kernel_heads, MLAPrefillMetadata, MLAAttnBackend, __init__, touching `_dcp_kernel_heads, MLAPrefillMetadata, MLAAttnBackend`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +2/-0 (2 lines); hunks: -33,6 +33,7; -1217,6 +1218,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):; symbols: attend
  - `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +627/-61 (688 lines); hunks: -28,10 +28,14; -45,6 +49,10; symbols: DSAQueryShardMetadata, HistoryPrefillGroup, send_pages, HistoryPrefillPlan
  - `python/tokenspeed/runtime/models/glm5.py` modified +244/-59 (303 lines); hunks: -51,14 +51,17; -173,6 +176,13 @@ class GlmDsaDecodeTopK:; symbols: GlmDsaDecodeTopK, GlmDsaSparseAttentionMixin, _slice_decode_topk, _retire_decode_workspace
  - `python/tokenspeed/runtime/layers/attention/backends/paged/mla.py` modified +284/-7 (291 lines); hunks: -25,14 +25,18; -49,6 +53,16; symbols: _dcp_kernel_heads, MLAPrefillMetadata, MLAAttnBackend, __init__
  - `python/tokenspeed/runtime/layers/attention/dcp/indexer.py` modified +246/-31 (277 lines); hunks: -28,13 +28,16; -370,6 +373,8 @@ def select_dsa_topk(; symbols: select_dsa_topk, tile_pages, score_tile
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -33,6 +33,7 @@
+from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
@@ -1217,6 +1218,7 @@ def attend(q, k, v, layer, pool, mode, bs, **kwargs):
+            sparse_topk=SparseTopKShare(),
diff -- python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py
@@ -28,10 +28,14 @@
+    dsa_decode_dcp_records,
+    dsa_decode_dcp_records_supported,
+    dsa_decode_dcp_records_workspace_bytes,
+    dsa_select_owned_candidates_supported,
@@ -45,6 +49,10 @@
+from tokenspeed.runtime.distributed.comm_ops import (
diff -- python/tokenspeed/runtime/models/glm5.py
@@ -51,14 +51,17 @@
+from tokenspeed.runtime.layers.attention.backends.paged.dsa import HistoryPrefillPlan
+    owned_dsa_topk_fits,
+    select_owned_dsa_topk,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +2/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/dsa.py` modified +627/-61; `python/tokenspeed/runtime/models/glm5.py` modified +244/-59; `python/tokenspeed/runtime/layers/attention/backends/paged/mla.py` modified +284/-7; `python/tokenspeed/runtime/layers/attention/dcp/indexer.py` modified +246/-31; `python/tokenspeed/runtime/layers/attention/dcp/comm.py` modified +66/-1; `python/tokenspeed/runtime/layers/attention/configs/dsa.py` modified +33/-7
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3443 - perf(muse_spark): own token rows over NCCL in large NVIDIA prefill steps

- Link: https://github.com/lightseekorg/tokenspeed/pull/3443
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `ca05aa13d36e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +272/-10, 393 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +169/-10 (179 lines); hunks: -86,7 +86,9; -197,6 +199,48 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, _NcclOwnedRows, __init__, local_rows, touching `_muse_all_reduce, _NcclOwnedRows, __init__`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +169/-10 (179 lines); hunks: -86,7 +86,9; -197,6 +199,48 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, _NcclOwnedRows, __init__, local_rows
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -86,7 +86,9 @@
+    all_to_all_transpose,
+    reduce_scatter,
@@ -197,6 +199,48 @@ def _muse_all_reduce(
+class _NcclOwnedRows:
+    """NCCL owned-row collectives for the sharded projections NVIDIA keeps.
+    Rank ``r`` owns rows ``[r * L, (r + 1) * L)`` of the batch padded to
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +169/-10
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3404 - feat(amd): serve Muse Spark with attention DP8 and Gluon Petit MegaMoE

- Link: https://github.com/lightseekorg/tokenspeed/pull/3404
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_attention_dp.py`; associated commits `40ee5558ea99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1179/-84, 1701 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_attention_dp.py` added +459/-0 (459 lines); hunks: -0,0 +1,459; symbols: _text_config, _config, _attention_dp_mapping, _quark_mxfp4_config, touching `_text_config, _config, _attention_dp_mapping`; `python/tokenspeed/runtime/models/muse_spark.py` modified +228/-19 (247 lines); hunks: -87,6 +87,7; -1187,6 +1188,12 @@ class MuseSparkMoE(nn.Module):; symbols: MuseSparkMoE, __init__, touching `MuseSparkMoE, __init__`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_attention_dp.py` added +459/-0 (459 lines); hunks: -0,0 +1,459; symbols: _text_config, _config, _attention_dp_mapping, _quark_mxfp4_config
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +228/-19 (247 lines); hunks: -87,6 +87,7; -1187,6 +1188,12 @@ class MuseSparkMoE(nn.Module):; symbols: MuseSparkMoE, __init__
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_attention_dp.py
@@ -0,0 +1,459 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -87,6 +87,7 @@
+    reduce_scatter,
@@ -1187,6 +1188,12 @@ class MuseSparkMoE(nn.Module):
+    Under attention TP, the MoE group holds the same rows on every rank. Under
+    attention DP, each rank holds its own rows (``exchanges_rank_local_rows``):
+    Gluon Petit returns every route of this rank's rows from the EP group,
+    and other expert layers gather the group's compressed rows, padded to the
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_attention_dp.py` added +459/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +228/-19
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_attention_dp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3459 - perf(muse_spark): store sharded projections straight into rank-major mailboxes

- Link: https://github.com/lightseekorg/tokenspeed/pull/3459
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `69688535a374`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +597/-753, 2733 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +20/-110 (130 lines); hunks: -578,10 +578,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defau...; -1904,10 +1904,10 @@ def test_replicated_pool_preserves_column_projection_aft...; symbols: test_muse_spark_moe_matches_torch_reference, test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish, test_gathered_projection_stores_its_block_into_a_rank_major_mailbox, touching `test_muse_spark_moe_matches_torch_reference, test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish`; `python/tokenspeed/runtime/models/muse_spark.py` modified +43/-71 (114 lines); hunks: -31,7 +31,6; -65,7 +64,6; symbols: __init__, forward_with_mailbox, forward_rmsnorm, weight_loader, touching `__init__, forward_with_mailbox, forward_rmsnorm`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-2 (2 lines); hunks: -382,7 +382,6 @@ def _boundary_reference(stream, reduced, post, alpha, beta,...; -1998,7 +1997,6 @@ def _muse_moetail_reference(x, weight, stream, post, alpha...; symbols: _boundary_reference, _muse_moetail_reference, touching `_boundary_reference, _muse_moetail_reference`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +0/-1 (1 lines); hunks: -223,7 +223,6 @@ def _boundary(sh, which, stream, branch, post_gain, pre_gain):; symbols: _boundary, touching `_boundary`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +20/-110 (130 lines); hunks: -578,10 +578,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defau...; -1904,10 +1904,10 @@ def test_replicated_pool_preserves_column_projection_aft...; symbols: test_muse_spark_moe_matches_torch_reference, test_replicated_pool_preserves_column_projection_after_reload, test_gathered_projection_hands_wider_batches_to_the_mailbox_publish, test_gathered_projection_stores_its_block_into_a_rank_major_mailbox
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +43/-71 (114 lines); hunks: -31,7 +31,6; -65,7 +64,6; symbols: __init__, forward_with_mailbox, forward_rmsnorm, weight_loader
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-2 (2 lines); hunks: -382,7 +382,6 @@ def _boundary_reference(stream, reduced, post, alpha, beta,...; -1998,7 +1997,6 @@ def _muse_moetail_reference(x, weight, stream, post, alpha...; symbols: _boundary_reference, _muse_moetail_reference
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +0/-1 (1 lines); hunks: -223,7 +223,6 @@ def _boundary(sh, which, stream, branch, post_gain, pre_gain):; symbols: _boundary
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -578,10 +578,10 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
-    output, sentinel, publish = module_(
+    output, sentinel = module_(
-    assert sentinel is None and publish is None
+    assert sentinel is None
@@ -1904,10 +1904,10 @@ def test_replicated_pool_preserves_column_projection_after_reload(
-def test_gathered_projection_hands_wider_batches_to_the_mailbox_publish(
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -31,7 +31,6 @@
-    _use_mv,
@@ -65,7 +64,6 @@
-    MailboxPublish,
@@ -152,8 +150,6 @@
-# Past this the consumer's own stores cost more than the copy launch (TP4: -1.4% at 16 rows, +1.3% at 64).
-_CONSUMER_PUBLISH_MAX_ROWS = 32
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -382,7 +382,6 @@ def _boundary_reference(stream, reduced, post, alpha, beta, pre):
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +20/-110; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +0/-2; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +0/-1
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +43/-71
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3469 - perf(muse_spark): gather sharded projections through their mailboxes up to 512 rows

- Link: https://github.com/lightseekorg/tokenspeed/pull/3469
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `075187923076`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +168/-45, 339 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-4 (12 lines); hunks: -148,8 +148,12; -317,7 +321,7 @@ def __init__(; symbols: __init__, _bind_mailbox, _bind_ep_all_reduce, touching `__init__, _bind_mailbox, _bind_ep_all_reduce`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-4 (12 lines); hunks: -148,8 +148,12; -317,7 +321,7 @@ def __init__(; symbols: __init__, _bind_mailbox, _bind_ep_all_reduce
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -148,8 +148,12 @@
-# Row limit of the generic column gather and the NVLS mailbox.
+# Row limit of the generic column gather.
+# A gather mailbox moves only each rank's own block, so it beats the NCCL gather well past 64 rows.
+_GATHER_MAILBOX_ROWS = 512
+# Past this, multicasting a full partial per rank costs more than the two-shot all-reduce (128 rows: 73 us vs 29).
+_REDUCE_MAILBOX_ROWS = 64
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-4
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3362 - feat(pd): decode-extra-slots

- Link: https://github.com/lightseekorg/tokenspeed/pull/3362
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/test_muse_spark_dflash2_monokernel_seam.py`; associated commits `34eaef6da1e7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 181 files, +2329/-170, 5368 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/test_muse_spark_dflash2_monokernel_seam.py` modified +1/-0 (1 lines); hunks: -480,6 +480,7 @@ def test_each_request_of_a_block_forward_reads_its_own_lengt...; symbols: test_each_request_of_a_block_forward_reads_its_own_length, touching `test_each_request_of_a_block_forward_reads_its_own_length`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits, touching `setup_for_layers, scheduler_limits`; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs, touching `AttnConfig, __post_init__, model_wide_kwargs`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options, touching `workspace_bytes, pool_options`.
- Code diff details:
  - `test/runtime/test_muse_spark_dflash2_monokernel_seam.py` modified +1/-0 (1 lines); hunks: -480,6 +480,7 @@ def test_each_request_of_a_block_forward_reads_its_own_lengt...; symbols: test_each_request_of_a_block_forward_reads_its_own_length
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7 (24 lines); hunks: -178,8 +178,12 @@ def setup_for_layers(; -497,13 +501,19 @@ def scheduler_limits(self) -> SchedulerLimits:; symbols: setup_for_layers, scheduler_limits
  - `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2 (16 lines); hunks: -204,6 +204,8 @@ class AttnConfig:; -235,6 +237,13 @@ class AttnConfig:; symbols: AttnConfig, __post_init__, model_wide_kwargs
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3 (8 lines); hunks: -431,9 +431,11 @@ def workspace_bytes(self) -> int:; -444,7 +446,7 @@ def pool_options(self) -> Glm53FlashPoolOptions:; symbols: workspace_bytes, pool_options
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2 (6 lines); hunks: -145,7 +145,8 @@ class SchedulerLimits:; -177,7 +178,8 @@ def capacity_model(; symbols: SchedulerLimits, capacity_model
- Key code excerpts:

```diff
diff -- test/runtime/test_muse_spark_dflash2_monokernel_seam.py
@@ -480,6 +480,7 @@ def test_each_request_of_a_block_forward_reads_its_own_length() -> None:
+        max_resident_requests=4,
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
+    # Real resident requests. Null row 0 and graph padding are additional rows.
+    max_resident_requests: int
@@ -235,6 +237,13 @@ class AttnConfig:
+        from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
+        if type(self.max_bs) is not int or self.max_bs <= 0:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/test_muse_spark_dflash2_monokernel_seam.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +17/-7; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +14/-2; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/glm53_flash.py` modified +5/-3; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/scheduler_bridge.py` modified +4/-2; `python/tokenspeed/runtime/layers/attention/backends/specific/inkling.py` modified +2/-2; `python/tokenspeed/runtime/execution/model_executor.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/runtime/test_muse_spark_dflash2_monokernel_seam.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3280 - feat(monokernel): Muse Spark monokernels serve two requests a launch

- Link: https://github.com/lightseekorg/tokenspeed/pull/3280
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py`, `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`, `test/runtime/test_muse_spark_dflash2_monokernel_seam.py` and 23 files; associated commits `fbca3d43362c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 30 files, +1169/-378, 2466 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +46/-32 (78 lines); hunks: -36,11 +36,13; -87,11 +89,13; symbols: first, takes_monokernels, __init__, store_tap_slots, touching `first, takes_monokernels, __init__`; `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` modified +10/-8 (18 lines); hunks: -22,8 +22,8; -36,7 +36,7; `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-15 (15 lines); hunks: -124,7 +124,6; -3210,14 +3209,6 @@ class MuseSparkForConditionalGeneration(BaseCausalLM):; symbols: MuseSparkForConditionalGeneration, set_eagle3_layers_to_capture, set_dflash_layers_to_capture, stores_capture_taps, touching `MuseSparkForConditionalGeneration, set_eagle3_layers_to_capture, set_dflash_layers_to_capture`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +174/-53 (227 lines); hunks: -887,22 +887,28 @@ def ex1_xq(mb, task, active, STAGE: gl.constexpr):; -1010,6 +1016,39 @@ def ex1_issue(; symbols: ex1_xq, ex1_prefetch, ex1_issue, _p1_layout, touching `ex1_xq, ex1_prefetch, ex1_issue`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +46/-32 (78 lines); hunks: -36,11 +36,13; -87,11 +89,13; symbols: first, takes_monokernels, __init__, store_tap_slots
  - `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` modified +10/-8 (18 lines); hunks: -22,8 +22,8; -36,7 +36,7
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-15 (15 lines); hunks: -124,7 +124,6; -3210,14 +3209,6 @@ class MuseSparkForConditionalGeneration(BaseCausalLM):; symbols: MuseSparkForConditionalGeneration, set_eagle3_layers_to_capture, set_dflash_layers_to_capture, stores_capture_taps
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +174/-53 (227 lines); hunks: -887,22 +887,28 @@ def ex1_xq(mb, task, active, STAGE: gl.constexpr):; -1010,6 +1016,39 @@ def ex1_issue(; symbols: ex1_xq, ex1_prefetch, ex1_issue, _p1_layout
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +195/-15 (210 lines); hunks: -50,6 +50,7; -306,8 +307,8 @@ def _worker(rank: int, port: int, length: int, full: bool, r...; symbols: _worker, launch, compile_launch, test_layer_matches_the_regular_path_math
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark_monokernel.py
@@ -36,11 +36,13 @@
-A step serves one token row, or the rows of a speculative verify (the
-request's draft tokens, one row each; row ``t`` has length ``seq - rows + t +
-1`` for the step's ``seq_lens``). A draft model that taps the residual
-entering a layer (``layers_to_capture``) gets the whole row there: the fused
-run before that layer gathers it, as before a regular layer.
+A step serves one or two requests of equal rows: a token row each, or the
diff -- python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py
@@ -22,8 +22,8 @@
-the regular layer class), and a draft block forward of one request runs each
-of the draft's layers as one launch of
+the regular layer class), and a draft block forward of one or two requests
+runs each of the draft's layers as one launch of
@@ -36,7 +36,7 @@
-* after a verify of one request, the drafter runs
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -124,7 +124,6 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +46/-32; `python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py` modified +10/-8; `python/tokenspeed/runtime/models/muse_spark.py` modified +0/-15; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +174/-53; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +83/-34; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +75/-28
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +195/-15
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3597 - cleanup(runtime): remove unreferenced layer and model code

- Link: https://github.com/lightseekorg/tokenspeed/pull/3597
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `58f7374c075e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +1/-342, 413 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-2 (3 lines); hunks: -1113,8 +1113,7 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Te...; symbols: _project, touching `_project`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-2 (3 lines); hunks: -1113,8 +1113,7 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Te...; symbols: _project
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1113,8 +1113,7 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Tensor, int | None, int]
-# Norm-preserving residual gate constants, fixed by the architecture.
-RESIDUAL_GATE_TEMPERATURE = 0.3
+# Norm-preserving residual gate epsilon, fixed by the architecture.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3644 - perf(muse): overlap owned-row gathers with their projections on the copy engine

- Link: https://github.com/lightseekorg/tokenspeed/pull/3644
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; associated commits `a33c5a1e9af0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +226/-25, 402 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +141/-20 (161 lines); hunks: -198,6 +198,35 @@ def _muse_all_reduce(; -208,10 +237,55 @@ class _NcclOwnedRows:; symbols: _muse_all_reduce, _CopyEngineRows, __init__, _NcclOwnedRows, touching `_muse_all_reduce, _CopyEngineRows, __init__`; `test/runtime/models/test_muse_spark.py` modified +5/-1 (6 lines); hunks: -1183,6 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(; -1486,6 +1487,7 @@ def test_communication_fallback_frees_the_column_split_dow...; symbols: test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause, touching `test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause`; `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -157,6 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, ex...; symbols: _prepare_muse_backend, touching `_prepare_muse_backend`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +141/-20 (161 lines); hunks: -198,6 +198,35 @@ def _muse_all_reduce(; -208,10 +237,55 @@ class _NcclOwnedRows:; symbols: _muse_all_reduce, _CopyEngineRows, __init__, _NcclOwnedRows
  - `test/runtime/models/test_muse_spark.py` modified +5/-1 (6 lines); hunks: -1183,6 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(; -1486,6 +1487,7 @@ def test_communication_fallback_frees_the_column_split_dow...; symbols: test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -157,6 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, ex...; symbols: _prepare_muse_backend
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -198,6 +198,35 @@ def _muse_all_reduce(
+class _CopyEngineRows:
+    """Every rank's owned BF16 rows in symmetric memory, which peers pull on
+    the copy engine.
+    A gather writes this rank's rows into one of two parities and passes a
+    barrier before peers pull them. A rank rewrites a parity only after the
+    next gather's barrier, which every peer passes after its reads of this
diff -- test/runtime/models/test_muse_spark.py
@@ -1183,6 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(
+    attention.nccl_owned_rows = None
@@ -1486,6 +1487,7 @@ def test_communication_fallback_frees_the_column_split_down_copy() -> None:
+            nccl_owned_rows=None,
@@ -1504,7 +1506,9 @@ def test_decode_monokernels_without_iris_fail_startup_with_the_cause() -> None:
-            layers=[], config=SimpleNamespace(decode_monokernel=True)
+            layers=[],
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -157,6 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, expert_tp_size):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +141/-20
  - tests: `test/runtime/models/test_muse_spark.py` modified +5/-1; `test/runtime/models/test_muse_spark_iris.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3651 - refactor(comm): add gather and scatter projections for owner rows

- Link: https://github.com/lightseekorg/tokenspeed/pull/3651
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/distributed/test_muse_owned_projections.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; associated commits `94397ff09918`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +790/-357, 1519 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-157 (286 lines); hunks: -78,14 +78,22; -198,37 +206,8 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, _CopyEngineRows, __init__, _NcclOwnedRows, touching `_muse_all_reduce, _CopyEngineRows, __init__`; `test/runtime/models/test_muse_spark.py` modified +3/-3 (6 lines); hunks: -1183,7 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(; -1487,7 +1487,7 @@ def test_communication_fallback_frees_the_column_split_dow...; symbols: test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause, touching `test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause`; `test/runtime/models/test_muse_spark_iris.py` modified +1/-1 (2 lines); hunks: -157,7 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, ex...; symbols: _prepare_muse_backend, touching `_prepare_muse_backend`; `test/runtime/distributed/test_muse_owned_projections.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: _integers, _all_gather, _project, _worker, touching `_integers, _all_gather, _project`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-157 (286 lines); hunks: -78,14 +78,22; -198,37 +206,8 @@ def _muse_all_reduce(; symbols: _muse_all_reduce, _CopyEngineRows, __init__, _NcclOwnedRows
  - `test/runtime/models/test_muse_spark.py` modified +3/-3 (6 lines); hunks: -1183,7 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(; -1487,7 +1487,7 @@ def test_communication_fallback_frees_the_column_split_dow...; symbols: test_owned_attention_stores_prepared_rows_once, test_communication_fallback_frees_the_column_split_down_copy, test_decode_monokernels_without_iris_fail_startup_with_the_cause
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-1 (2 lines); hunks: -157,7 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, ex...; symbols: _prepare_muse_backend
  - `test/runtime/distributed/test_muse_owned_projections.py` added +212/-0 (212 lines); hunks: -0,0 +1,212; symbols: _integers, _all_gather, _project, _worker
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -78,14 +78,22 @@
+from tokenspeed.runtime.distributed.comm_backend.projection import (
+    ProjectionSpec,
+    ProjectionWorkspace,
+)
+    acquire_projection_output,
-    all_to_all_transpose,
diff -- test/runtime/models/test_muse_spark.py
@@ -1183,7 +1183,7 @@ def test_owned_attention_stores_prepared_rows_once(
-    attention.nccl_owned_rows = None
+    attention.owned_projections = None
@@ -1487,7 +1487,7 @@ def test_communication_fallback_frees_the_column_split_down_copy() -> None:
-            nccl_owned_rows=None,
+            owned_projections=None,
@@ -1508,7 +1508,7 @@ def test_decode_monokernels_without_iris_fail_startup_with_the_cause() -> None:
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -157,7 +157,7 @@ def _prepare_muse_backend(world_size, projection, moe, *, expert_tp_size):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +129/-157
  - tests: `test/runtime/models/test_muse_spark.py` modified +3/-3; `test/runtime/models/test_muse_spark_iris.py` modified +1/-1; `test/runtime/distributed/test_muse_owned_projections.py` added +212/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/distributed/test_muse_owned_projections.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3662 - perf(comm): fuse scatter projections' GEMM with their reduce-scatter

- Link: https://github.com/lightseekorg/tokenspeed/pull/3662
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `68c66eabef34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +2454/-21, 2658 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-7 (11 lines); hunks: -86,14 +86,13; -242,11 +241,9 @@ def matmul_reduce_scatter(; symbols: matmul_reduce_scatter, matmul_to_owners, touching `matmul_reduce_scatter, matmul_to_owners`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-7 (11 lines); hunks: -86,14 +86,13; -242,11 +241,9 @@ def matmul_reduce_scatter(; symbols: matmul_reduce_scatter, matmul_to_owners
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -86,14 +86,13 @@
-    acquire_projection_output,
-    projection_reduce_scatter,
+    projection_mm_reduce_scatter,
@@ -242,11 +241,9 @@ def matmul_reduce_scatter(
-        local_rows = self.local_rows(rows)
-        partial = acquire_projection_output(local_rows, self.output, None)
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-7
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3675 - perf(muse-spark): gfx950 decode gates its output in the kernel; TP4 Lamport two-shot

- Link: https://github.com/lightseekorg/tokenspeed/pull/3675
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `507cf7839bc9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 27 files, +1563/-148, 2763 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +109/-0 (109 lines); hunks: -116,6 +116,33 @@ def _communication_worker(rank, world_size, port, check, ba...; -135,10 +162,16 @@ def _prepare_muse_backend(world_size, projection, moe, *,...; symbols: _communication_worker, _muse_boundary_norms, _prepare_muse_backend, check, touching `_communication_worker, _muse_boundary_norms, _prepare_muse_backend`; `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-23 (77 lines); hunks: -1072,6 +1072,7 @@ def forward(; -1087,35 +1088,52 @@ def forward(; symbols: forward, prepare_communication_runtime, touching `forward, prepare_communication_runtime`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +107/-8 (115 lines); hunks: -299,9 +299,11 @@ def __init__(; -362,7 +364,7 @@ def __init__(; symbols: __init__, all_reduce_symmetric_boundary, warmup_symmetric_boundary, _launch_lamport_boundary, touching `__init__, all_reduce_symmetric_boundary, warmup_symmetric_boundary`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mha/__init__.py` modified +98/-9 (107 lines); hunks: -24,6 +24,7; -452,6 +453,12 @@ def mha_extend_with_kvcache(; symbols: mha_extend_with_kvcache, mha_decode_with_kvcache, touching `mha_extend_with_kvcache, mha_decode_with_kvcache`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +109/-0 (109 lines); hunks: -116,6 +116,33 @@ def _communication_worker(rank, world_size, port, check, ba...; -135,10 +162,16 @@ def _prepare_muse_backend(world_size, projection, moe, *,...; symbols: _communication_worker, _muse_boundary_norms, _prepare_muse_backend, check
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-23 (77 lines); hunks: -1072,6 +1072,7 @@ def forward(; -1087,35 +1088,52 @@ def forward(; symbols: forward, prepare_communication_runtime
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +107/-8 (115 lines); hunks: -299,9 +299,11 @@ def __init__(; -362,7 +364,7 @@ def __init__(; symbols: __init__, all_reduce_symmetric_boundary, warmup_symmetric_boundary, _launch_lamport_boundary
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mha/__init__.py` modified +98/-9 (107 lines); hunks: -24,6 +24,7; -452,6 +453,12 @@ def mha_extend_with_kvcache(; symbols: mha_extend_with_kvcache, mha_decode_with_kvcache
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +56/-16 (72 lines); hunks: -2323,7 +2323,7 @@ def _muse_decode_step_lamport_worker(rank, world_size, dev...; -2571,16 +2571,12 @@ def _muse_lamport_payload_worker(rank, world_size, device):; symbols: _muse_decode_step_lamport_worker, two_shot_programs, _muse_lamport_payload_worker, check
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -116,6 +116,33 @@ def _communication_worker(rank, world_size, port, check, backend, error_dict):
+def _muse_boundary_norms(device):
+    """A Muse layer's post-attention norm (no weight) and pre-feedforward norm,
+    with the model's zero-centered gain, on device in BF16."""
+    from tokenspeed.runtime.models.muse_spark import (
+        ZERO_CENTERED_GAIN_OFFSET,
+        MuseSparkRMSNorm,
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1072,6 +1072,7 @@ def forward(
+            gated = False
@@ -1087,35 +1088,52 @@ def forward(
-            output = self.attn(q, k, v, positions, ctx)
-        output = output.contiguous()
-        # One row normalizes and gates inside the output projection's GEMV.
-        projection_out = (
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -299,9 +299,11 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +109/-0; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +56/-16
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +54/-23; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +107/-8; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/mha/__init__.py` modified +98/-9; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3678 - perf(muse-spark): wide MXFP4 MoE prefill tiles and regrouped decode route tiles on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3678
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `24039357eb0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +2437/-375, 3573 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-1 (9 lines); hunks: -3114,7 +3114,14 @@ def sorted_routes(rows):; symbols: sorted_routes, touching `sorted_routes`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +792/-0 (792 lines); hunks: -2519,6 +2519,716 @@ def gluon_mxfp4_moe_stage1_kernel(; -2554,10 +3264,17 @@ def invoke_gluon_mxfp4_moe_stage1(; symbols: gluon_mxfp4_moe_stage1_kernel, _load_a_scale_words, _regroup_scale_words, _b_scale_operand, touching `gluon_mxfp4_moe_stage1_kernel, _load_a_scale_words, _regroup_scale_words`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +289/-93 (382 lines); hunks: -69,18 +69,18; -158,6 +158,29 @@ def _load_a_to_shared(; symbols: _load_a_to_shared, _xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel, _stage2_wide_launch_metadata, touching `_load_a_to_shared, _xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +184/-29 (213 lines); hunks: -34,15 +34,73; -52,18 +110,40 @@ class _GroupedMoEConfig(NamedTuple):; symbols: _GroupedMoEConfig, _stage1_wide_tile, _stage2_wide_tile, touching `_GroupedMoEConfig, _stage1_wide_tile, _stage2_wide_tile`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-1 (9 lines); hunks: -3114,7 +3114,14 @@ def sorted_routes(rows):; symbols: sorted_routes
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +792/-0 (792 lines); hunks: -2519,6 +2519,716 @@ def gluon_mxfp4_moe_stage1_kernel(; -2554,10 +3264,17 @@ def invoke_gluon_mxfp4_moe_stage1(; symbols: gluon_mxfp4_moe_stage1_kernel, _load_a_scale_words, _regroup_scale_words, _b_scale_operand
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +289/-93 (382 lines); hunks: -69,18 +69,18; -158,6 +158,29 @@ def _load_a_to_shared(; symbols: _load_a_to_shared, _xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel, _stage2_wide_launch_metadata
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +184/-29 (213 lines); hunks: -34,15 +34,73; -52,18 +110,40 @@ class _GroupedMoEConfig(NamedTuple):; symbols: _GroupedMoEConfig, _stage1_wide_tile, _stage2_wide_tile
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/decode_stage1.py` modified +108/-56 (164 lines); hunks: -202,6 +202,7 @@ def _stage1_mxfp4_direct_mfma_gluon(; -376,6 +377,28 @@ def invoke_stage1_mxfp4_mfma_decode_gluon(; symbols: _stage1_mxfp4_direct_mfma_gluon, invoke_stage1_mxfp4_mfma_decode_gluon, _store_route_map, _store_group
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -3114,7 +3114,14 @@ def sorted_routes(rows):
-            sorted_ids, sorted_weights, expert_ids, valid, block, rows, 8
+            sorted_ids,
+            sorted_weights,
+            expert_ids,
+            valid,
+            block,
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py
@@ -2519,6 +2519,716 @@ def gluon_mxfp4_moe_stage1_kernel(
+@gluon.jit
+def _load_a_scale_words(
+    a_scales_ptr,
+    a_scale_base_offsets,
+    GROUP_IDX: gl.constexpr,
+    tile_k,
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py
@@ -69,18 +69,18 @@
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +8/-1
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +792/-0; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +289/-93; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +184/-29; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/decode_stage1.py` modified +108/-56; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py` modified +93/-65; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/moe_sorting.py` modified +0/-64
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3679 - fix(amd): MXFP4 MoE GEMMs compile once across token counts; scale reader in the Iris tests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3679
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `b66a61509b63`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +68/-8, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +15/-3 (18 lines); hunks: -192,7 +192,13 @@ def _logical_cdna4_scales(; -203,7 +209,11 @@ def _logical_cdna4_scales(; symbols: _logical_cdna4_scales, _check_all_reduce_routed_rmsnorm_sum, raw, touching `_logical_cdna4_scales, _check_all_reduce_routed_rmsnorm_sum, raw`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +3/-2 (5 lines); hunks: -522,7 +522,8 @@ def package_prefill_row_families(; -548,7 +549,7 @@ def package_prefill_row_families(; symbols: package_prefill_row_families, touching `package_prefill_row_families`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +4/-1 (5 lines); hunks: -979,7 +979,10 @@ def gluon_mxfp4_moe_stage1_e4m3_async_kernel(; symbols: gluon_mxfp4_moe_stage1_e4m3_async_kernel, gluon_mxfp4_moe_stage1_kernel, touching `gluon_mxfp4_moe_stage1_e4m3_async_kernel, gluon_mxfp4_moe_stage1_kernel`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +4/-1 (5 lines); hunks: -186,7 +186,10 @@ def _xcd_m_fast_tile(flat_tile, valid_pid_m, num_pid_m, num...; symbols: _xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel, touching `_xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +15/-3 (18 lines); hunks: -192,7 +192,13 @@ def _logical_cdna4_scales(; -203,7 +209,11 @@ def _logical_cdna4_scales(; symbols: _logical_cdna4_scales, _check_all_reduce_routed_rmsnorm_sum, raw
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +3/-2 (5 lines); hunks: -522,7 +522,8 @@ def package_prefill_row_families(; -548,7 +549,7 @@ def package_prefill_row_families(; symbols: package_prefill_row_families
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +4/-1 (5 lines); hunks: -979,7 +979,10 @@ def gluon_mxfp4_moe_stage1_e4m3_async_kernel(; symbols: gluon_mxfp4_moe_stage1_e4m3_async_kernel, gluon_mxfp4_moe_stage1_kernel
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +4/-1 (5 lines); hunks: -186,7 +186,10 @@ def _xcd_m_fast_tile(flat_tile, valid_pid_m, num_pid_m, num...; symbols: _xcd_m_fast_tile, gluon_mxfp4_moe_stage2_1x2_kernel
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/scale.py` modified +4/-1 (5 lines); hunks: -50,7 +50,10; symbols: _gather_package_cdna4_scale_kernel
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -192,7 +192,13 @@ def _logical_cdna4_scales(
-    """Read the logical values from a padded CDNA4 scale allocation."""
+    """Read the logical values from a padded CDNA4 scale allocation.
+    Allocations are panel-major (one ``cols * 32``-byte panel per 32 rows) and
+    may be returned as the transposed ``[cols * 32, panels]`` view, so offsets
+    index storage order, not the view's logical order: a padded last panel's
+    unwritten bytes would otherwise be read as real rows.
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py
@@ -522,7 +522,8 @@ def package_prefill_row_families(
-    by 16 that Triton keys on for the runtime token and route counts.
+    by 16 that Triton keys on for the runtime route count. The token count
+    is not specialized on, so it does not split the families.
@@ -548,7 +549,7 @@ def package_prefill_row_families(
-        key = (config, route_tile, rows % 16 == 0, rows * top_k % 16 == 0)
+        key = (config, route_tile, rows * top_k % 16 == 0)
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py
@@ -979,7 +979,10 @@ def gluon_mxfp4_moe_stage1_e4m3_async_kernel(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +15/-3
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/tuning.py` modified +3/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage1.py` modified +4/-1; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/prefill_stage2.py` modified +4/-1; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/scale.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3683 - perf(muse-spark): fused pre-expert gather serves up to 320 rows on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3683
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `a434b73d240e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +82/-53, 344 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +32/-24 (56 lines); hunks: -160,14 +160,18; -545,7 +549,7 @@ def forward_rmsnorm(self, x: torch.Tensor, norm: MuseSparkRM...; symbols: forward_rmsnorm, _route_and_quantize_inputs, touching `forward_rmsnorm, _route_and_quantize_inputs`; `test/runtime/models/test_muse_spark_iris.py` modified +3/-5 (8 lines); hunks: -709,12 +709,10 @@ def _muse_tp_owned_forward_worker(; -731,7 +729,7 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker, touching `_muse_tp_owned_forward_worker`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +18/-8 (26 lines); hunks: -310,6 +310,13 @@ def _lamport_gather_rmsnorm_worker(rank, world_size, device):; -1628,16 +1635,17 @@ def raw():; symbols: _lamport_gather_rmsnorm_worker, raw, _muse_lamport_gather_mxfp4_topk_worker, update, touching `_lamport_gather_rmsnorm_worker, raw, _muse_lamport_gather_mxfp4_topk_worker`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +13/-8 (21 lines); hunks: -1826,7 +1826,7 @@ def gemv_all_gather_boundary(; -1860,7 +1860,7 @@ def gemv_all_gather_boundary(; symbols: gemv_all_gather_boundary, all_reduce_routed_rmsnorm_sum, _launch_route_sum_gather, _lamport_gathers_rmsnorm_mxfp4, touching `gemv_all_gather_boundary, all_reduce_routed_rmsnorm_sum, _launch_route_sum_gather`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +32/-24 (56 lines); hunks: -160,14 +160,18; -545,7 +549,7 @@ def forward_rmsnorm(self, x: torch.Tensor, norm: MuseSparkRM...; symbols: forward_rmsnorm, _route_and_quantize_inputs
  - `test/runtime/models/test_muse_spark_iris.py` modified +3/-5 (8 lines); hunks: -709,12 +709,10 @@ def _muse_tp_owned_forward_worker(; -731,7 +729,7 @@ def _muse_tp_owned_forward_worker(; symbols: _muse_tp_owned_forward_worker
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +18/-8 (26 lines); hunks: -310,6 +310,13 @@ def _lamport_gather_rmsnorm_worker(rank, world_size, device):; -1628,16 +1635,17 @@ def raw():; symbols: _lamport_gather_rmsnorm_worker, raw, _muse_lamport_gather_mxfp4_topk_worker, update
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +13/-8 (21 lines); hunks: -1826,7 +1826,7 @@ def gemv_all_gather_boundary(; -1860,7 +1860,7 @@ def gemv_all_gather_boundary(; symbols: gemv_all_gather_boundary, all_reduce_routed_rmsnorm_sum, _launch_route_sum_gather, _lamport_gathers_rmsnorm_mxfp4
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -160,14 +160,18 @@
-# Row limit of the fused gather + RMSNorm + MXFP4 pre-expert path. It is the
-# TP4 Lamport mailbox capacity (43 * 4096 elements, i.e. 172 rows of a
-# 1024-wide shard), and TP8 uses the same limit. In measurements the fused
-# path was faster than the column gather plus a separate quantize at every
-# row count tested above 64, up to 191 rows at TP8 and 172 at TP4. Pre-expert
-# workspace rows past 64 serve only as the fused path's placeholder for the
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -709,12 +709,10 @@ def _muse_tp_owned_forward_worker(
-            expected_rows, _, _ = moe(
-                full, full.float(), rows, rows, None, project=True
-            )
+            expected_rows, _ = moe(full, full.float(), rows, rows, None, project=True)
-            actual, _, _ = moe(local, local.float(), rows, rows, rows, project=True)
+            actual, _ = moe(local, local.float(), rows, rows, rows, project=True)
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -310,6 +310,13 @@ def _lamport_gather_rmsnorm_worker(rank, world_size, device):
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +32/-24; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +13/-8
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +3/-5; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +18/-8
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3690 - perf(amd): gfx950 router launches and the Iris column gather compile their variants at startup

- Link: https://github.com/lightseekorg/tokenspeed/pull/3690
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `76f149a9c587`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +537/-100, 853 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +14/-0 (14 lines); hunks: -3417,6 +3417,20 @@ def prepare_communication_runtime(self, max_num_tokens: i...; symbols: prepare_communication_runtime, touching `prepare_communication_runtime`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +14/-0 (14 lines); hunks: -3417,6 +3417,20 @@ def prepare_communication_runtime(self, max_num_tokens: i...; symbols: prepare_communication_runtime
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -3417,6 +3417,20 @@ def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
+        # A gathered projection takes the column gather only past what its
+        # fused paths serve (rows past _GATHER_MXFP4_MAX_ROWS when the
+        # owned-row layout is not taken, such as a mixed round), which startup
+        # warm forwards and capture may never reach.
+        widths = set()
+        for layer in self.model.layers:
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +14/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3685 - feat(muse-spark): int8-block16 payloads for the owned-row prefill collectives

- Link: https://github.com/lightseekorg/tokenspeed/pull/3685
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` and 7 files; associated commits `eb7ed712f432`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +827/-82, 1685 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +72/-15 (87 lines); hunks: -308,7 +308,9 @@ def run(item):; -334,13 +336,19 @@ def run(item):; symbols: run, _muse_tp_owned_forward_worker, touching `run, _muse_tp_owned_forward_worker`; `python/tokenspeed/runtime/models/muse_spark.py` modified +74/-7 (81 lines); hunks: -98,6 +98,7; -1070,6 +1071,7 @@ def forward(; symbols: forward, _project, _payload_refusal, _collective_payload, touching `forward, _project, _payload_refusal`; `test/runtime/models/test_muse_spark.py` modified +69/-2 (71 lines); hunks: -579,7 +579,13 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defaul...; -1186,7 +1192,7 @@ def test_owned_attention_stores_prepared_rows_once(; symbols: test_muse_spark_moe_matches_torch_reference, test_owned_attention_stores_prepared_rows_once, combine, test_decode_monokernels_without_iris_fail_startup_with_the_cause, touching `test_muse_spark_moe_matches_torch_reference, test_owned_attention_stores_prepared_rows_once, combine`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +213/-3 (216 lines); hunks: -375,6 +375,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):; -736,7 +737,7 @@ def update(item, step):; symbols: _muse_state, update, one, step, touching `_muse_state, update, one`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +72/-15 (87 lines); hunks: -308,7 +308,9 @@ def run(item):; -334,13 +336,19 @@ def run(item):; symbols: run, _muse_tp_owned_forward_worker
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +74/-7 (81 lines); hunks: -98,6 +98,7; -1070,6 +1071,7 @@ def forward(; symbols: forward, _project, _payload_refusal, _collective_payload
  - `test/runtime/models/test_muse_spark.py` modified +69/-2 (71 lines); hunks: -579,7 +579,13 @@ def test_muse_spark_moe_matches_torch_reference(bf16_defaul...; -1186,7 +1192,7 @@ def test_owned_attention_stores_prepared_rows_once(; symbols: test_muse_spark_moe_matches_torch_reference, test_owned_attention_stores_prepared_rows_once, combine, test_decode_monokernels_without_iris_fail_startup_with_the_cause
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +213/-3 (216 lines); hunks: -375,6 +375,7 @@ def _muse_state(rank, device, max_rows, enable_lamport):; -736,7 +737,7 @@ def update(item, step):; symbols: _muse_state, update, one, step
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +151/-33 (184 lines); hunks: -73,6 +73,10; -109,6 +113,15; symbols: heap_bytes, _int8_payload_buffers, _attntail_supported
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -308,7 +308,9 @@ def run(item):
-            output = state.all_to_all_transpose_qkvg(projected, full.shape[0])
+            output = state.all_to_all_transpose_qkvg(
+                projected, full.shape[0], payload="bf16"
+            )
@@ -334,13 +336,19 @@ def run(item):
-                projected, full.shape[0], positions, table, eps, q_scale
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -98,6 +98,7 @@
+from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
@@ -1070,6 +1071,7 @@ def forward(
+                payload=_collective_payload(ctx.forward_mode),
@@ -1081,7 +1083,11 @@ def forward(
-                qkv_gate = iris.all_to_all_transpose_qkvg(projected, owned_global_rows)
+                qkv_gate = iris.all_to_all_transpose_qkvg(
diff -- test/runtime/models/test_muse_spark.py
@@ -579,7 +579,13 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +72/-15; `test/runtime/models/test_muse_spark.py` modified +69/-2; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +213/-3
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +74/-7; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +151/-33; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +52/-14; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +35/-4
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3686 - feat(muse-spark): owned rows follow the prefill chunk size on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3686
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`; associated commits `b482b77d40a1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +365/-10, 475 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +262/-3 (265 lines); hunks: -143,7 +143,9 @@ def _muse_boundary_norms(device):; -193,9 +195,10 @@ def _prepare_muse_backend(world_size, projection, moe, *, e...; symbols: _muse_boundary_norms, _prepare_muse_backend, _muse_tp_owned_forward_worker, touching `_muse_boundary_norms, _prepare_muse_backend, _muse_tp_owned_forward_worker`; `python/tokenspeed/runtime/models/muse_spark.py` modified +51/-3 (54 lines); hunks: -144,7 +144,7; -154,6 +154,8; symbols: _project, _owned_rows_max_tokens, _payload_refusal, prepare_communication_runtime, touching `_project, _owned_rows_max_tokens, _payload_refusal`; `test/runtime/models/test_muse_spark.py` modified +41/-0 (41 lines); hunks: -20,6 +20,7; -2059,6 +2060,46 @@ def test_prefill_collective_payload_applies_to_extend_for...; symbols: test_prefill_collective_payload_applies_to_extend_forwards_only, test_owned_rows_follow_the_prefill_chunk_size, test_prefill_collective_payload_is_refused_for_other_checkpoints, test_prefill_collective_payload_choices_match_the_iris_state, touching `test_prefill_collective_payload_applies_to_extend_forwards_only, test_owned_rows_follow_the_prefill_chunk_size, test_prefill_collective_payload_is_refused_for_other_checkpoints`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +10/-3 (13 lines); hunks: -400,9 +400,6 @@ def __init__(; -2663,6 +2660,16 @@ def prepare_muse_communication(; symbols: __init__, prepare_muse_communication, touching `__init__, prepare_muse_communication`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +262/-3 (265 lines); hunks: -143,7 +143,9 @@ def _muse_boundary_norms(device):; -193,9 +195,10 @@ def _prepare_muse_backend(world_size, projection, moe, *, e...; symbols: _muse_boundary_norms, _prepare_muse_backend, _muse_tp_owned_forward_worker
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +51/-3 (54 lines); hunks: -144,7 +144,7; -154,6 +154,8; symbols: _project, _owned_rows_max_tokens, _payload_refusal, prepare_communication_runtime
  - `test/runtime/models/test_muse_spark.py` modified +41/-0 (41 lines); hunks: -20,6 +20,7; -2059,6 +2060,46 @@ def test_prefill_collective_payload_applies_to_extend_for...; symbols: test_prefill_collective_payload_applies_to_extend_forwards_only, test_owned_rows_follow_the_prefill_chunk_size, test_prefill_collective_payload_is_refused_for_other_checkpoints, test_prefill_collective_payload_choices_match_the_iris_state
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +10/-3 (13 lines); hunks: -400,9 +400,6 @@ def __init__(; -2663,6 +2660,16 @@ def prepare_muse_communication(; symbols: __init__, prepare_muse_communication
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -143,7 +143,9 @@ def _muse_boundary_norms(device):
-def _prepare_muse_backend(world_size, projection, moe, *, expert_tp_size):
+def _prepare_muse_backend(
+    world_size, projection, moe, *, expert_tp_size, max_num_tokens=8192
+):
@@ -193,9 +195,10 @@ def _prepare_muse_backend(world_size, projection, moe, *, expert_tp_size):
-    assert MuseSparkForConditionalGeneration.prepare_communication_runtime(owner, 8192)
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -144,7 +144,7 @@
-from tokenspeed.runtime.utils import add_prefix
+from tokenspeed.runtime.utils import add_prefix, get_colorful_logger
@@ -154,6 +154,8 @@
+logger = get_colorful_logger(__name__)
@@ -1227,6 +1229,34 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Tensor, int | None, int]
+# The owned-row layout serves forwards up to the prefill chunk the server is
diff -- test/runtime/models/test_muse_spark.py
@@ -20,6 +20,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +262/-3; `test/runtime/models/test_muse_spark.py` modified +41/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +51/-3; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +10/-3
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3693 - feat(muse-spark): owned attention output via heads all-to-all

- Link: https://github.com/lightseekorg/tokenspeed/pull/3693
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py`; associated commits `78eb073f3548`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +618/-47, 1012 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +149/-23 (172 lines); hunks: -1119,7 +1119,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_pr...; -1129,13 +1129,16 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_...; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, attend, touching `test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, attend`; `test/runtime/models/test_muse_spark_iris.py` modified +146/-15 (161 lines); hunks: -170,7 +170,9 @@ def _prepare_muse_backend(; -216,6 +218,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _prepare_muse_backend, _muse_owned_qkvg_worker, make_inputs, check_owned_heads, touching `_prepare_muse_backend, _muse_owned_qkvg_worker, make_inputs`; `python/tokenspeed/runtime/models/muse_spark.py` modified +144/-4 (148 lines); hunks: -107,6 +107,7; -998,6 +999,13 @@ def __init__(; symbols: __init__, forward, project_owned_heads, touching `__init__, forward, project_owned_heads`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +68/-0 (68 lines); hunks: -116,6 +116,74 @@ def iris_a2a_transpose_qkvg(; symbols: iris_a2a_transpose_qkvg, iris_a2a_heads_to_owners, iris_fused_a2a_transpose_qkvg_norm_rope, touching `iris_a2a_transpose_qkvg, iris_a2a_heads_to_owners, iris_fused_a2a_transpose_qkvg_norm_rope`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +149/-23 (172 lines); hunks: -1119,7 +1119,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_pr...; -1129,13 +1129,16 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_...; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, attend
  - `test/runtime/models/test_muse_spark_iris.py` modified +146/-15 (161 lines); hunks: -170,7 +170,9 @@ def _prepare_muse_backend(; -216,6 +218,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _prepare_muse_backend, _muse_owned_qkvg_worker, make_inputs, check_owned_heads
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +144/-4 (148 lines); hunks: -107,6 +107,7; -998,6 +999,13 @@ def __init__(; symbols: __init__, forward, project_owned_heads
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +68/-0 (68 lines); hunks: -116,6 +116,74 @@ def iris_a2a_transpose_qkvg(; symbols: iris_a2a_transpose_qkvg, iris_a2a_heads_to_owners, iris_fused_a2a_transpose_qkvg_norm_rope
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +56/-0 (56 lines); hunks: -50,6 +50,7; -666,6 +667,61 @@ def all_to_all_transpose_qkvg(; symbols: all_to_all_transpose_qkvg, all_to_all_heads_to_owners, all_to_all_transpose_qkvg_norm_rope
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -1119,7 +1119,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prologue(
-    attention(positions, torch.zeros(3, attention.hidden_size), ctx, None)
+    attention(positions, torch.zeros(3, attention.hidden_size), ctx, None, True)
@@ -1129,13 +1129,16 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prologue(
+@pytest.mark.parametrize("project", [False, True])
-    monkeypatch: pytest.MonkeyPatch, with_rope: bool, world_size: int
+    monkeypatch: pytest.MonkeyPatch, with_rope: bool, world_size: int, project: bool
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -170,7 +170,9 @@ def _prepare_muse_backend(
-        self_attn=SimpleNamespace(iris_state=None, qkv_proj=projection),
+        self_attn=SimpleNamespace(
+            iris_state=None, qkv_proj=projection, owned_heads_to_owners=False
+        ),
@@ -216,6 +218,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):
+        iris_a2a_heads_to_owners,
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -107,6 +107,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +149/-23; `test/runtime/models/test_muse_spark_iris.py` modified +146/-15
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +144/-4; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +68/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +56/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3704 - perf(amd): one compiled binary per KV-arena kernel; no compile on the first decode graph replay

- Link: https://github.com/lightseekorg/tokenspeed/pull/3704
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `3d4fa79742b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +497/-54, 902 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +4/-1 (5 lines); hunks: -33,10 +33,12 @@ runner:; -68,6 +70,7 @@ server:; `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -11,6 +11,8 @@ env:; -36,6 +38,7 @@ server:; `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -18,6 +18,8 @@ env:; -44,6 +46,7 @@ server:; `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -11,6 +11,8 @@ env:; -36,6 +38,7 @@ server:.
- Code diff details:
  - `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +4/-1 (5 lines); hunks: -33,10 +33,12 @@ runner:; -68,6 +70,7 @@ server:
  - `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -11,6 +11,8 @@ env:; -36,6 +38,7 @@ server:
  - `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -18,6 +18,8 @@ env:; -44,6 +46,7 @@ server:
  - `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +3/-0 (3 lines); hunks: -11,6 +11,8 @@ env:; -36,6 +38,7 @@ server:
  - `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +32/-16 (48 lines); hunks: -797,21 +797,7 @@ def refresh_decode_metadata(; -831,6 +817,34 @@ def refresh_decode_metadata(; symbols: refresh_decode_metadata, _fill_decode_stacks, init_forward_metadata_capture_cuda_graph
- Key code excerpts:

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -33,10 +33,12 @@ runner:
-  # main compiles kernels while serving under this recipe (gaps in the startup warmups); set this to error once those warmups cover them.
+  # Set this to error once a run of this recipe shows no compile while serving.
+# Serve the engine's own startup requests before readiness, so the kernels only
+# a live request reaches compile before the first client request.
@@ -68,6 +70,7 @@ server:
+    --enable-startup-requests
diff -- test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml
@@ -11,6 +11,8 @@ env:
+# Serve the engine's own startup requests before readiness, so the kernels only
+# a live request reaches compile before the first client request.
@@ -36,6 +38,7 @@ server:
+    --enable-startup-requests
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -18,6 +18,8 @@ env:
+# Serve the engine's own startup requests before readiness, so the kernels only
+# a live request reaches compile before the first client request.
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +4/-1; `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` modified +3/-0; `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +3/-0; `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +3/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +32/-16; `tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/triton.py` modified +53/-10; `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py` modified +31/-9; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/mha/extend.py` modified +30/-4
- Risk and verification: The selected diff files include tests in `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`, `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3694 - feat: add cache recovery observations and bounded debug retractions

- Link: https://github.com/lightseekorg/tokenspeed/pull/3694
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/distributed/test_muse_owned_projections.py`; associated commits `237c1ec78a40`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 75 files, +5618/-121, 7271 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/distributed/test_muse_owned_projections.py` modified +42/-2 (44 lines); hunks: -20,13 +20,20; -37,6 +44,7; symbols: _project, _worker, _run_worker, touching `_project, _worker, _run_worker`; `python/tokenspeed/runtime/entrypoints/engine.py` modified +2/-2 (4 lines); hunks: -360,8 +360,8 @@ def launch_scheduler_headless(server_args: ServerArgs) -> None:; symbols: launch_scheduler_headless, _terminate_schedulers, touching `launch_scheduler_headless, _terminate_schedulers`; `tokenspeed-engine/crates/ts-host/src/cache_events.rs` added +453/-0 (453 lines); hunks: -0,0 +1,453; `python/tokenspeed/runtime/cache/transfer/observations.py` added +219/-0 (219 lines); hunks: -0,0 +1,219; symbols: cache_observation_capacity_from_env, CopyCounts, count_owned_rows, CopyObservation, touching `cache_observation_capacity_from_env, CopyCounts, count_owned_rows`.
- Code diff details:
  - `test/runtime/distributed/test_muse_owned_projections.py` modified +42/-2 (44 lines); hunks: -20,13 +20,20; -37,6 +44,7; symbols: _project, _worker, _run_worker
  - `python/tokenspeed/runtime/entrypoints/engine.py` modified +2/-2 (4 lines); hunks: -360,8 +360,8 @@ def launch_scheduler_headless(server_args: ServerArgs) -> None:; symbols: launch_scheduler_headless, _terminate_schedulers
  - `tokenspeed-engine/crates/ts-host/src/cache_events.rs` added +453/-0 (453 lines); hunks: -0,0 +1,453
  - `python/tokenspeed/runtime/cache/transfer/observations.py` added +219/-0 (219 lines); hunks: -0,0 +1,219; symbols: cache_observation_capacity_from_env, CopyCounts, count_owned_rows, CopyObservation
  - `tokenspeed-engine/crates/ts-scheduler/src/cache_events.rs` added +138/-0 (138 lines); hunks: -0,0 +1,138
- Key code excerpts:

```diff
diff -- test/runtime/distributed/test_muse_owned_projections.py
@@ -20,13 +20,20 @@
+Workers record rank/PID/phase logs and Python stack snapshots every five minutes.
+Failures retain these under .ci-artifacts for the existing upload. The suite
+timeout is unchanged.
+import shutil
+import tempfile
+from collections.abc import Callable
diff -- python/tokenspeed/runtime/entrypoints/engine.py
@@ -360,8 +360,8 @@ def launch_scheduler_headless(server_args: ServerArgs) -> None:
-        if signum is not None:
-            logger.info(f"received signal {signum!s}; terminating scheduler(s)")
+        # A signal can interrupt a buffered log write. Logging here can raise
+        # reentrantly before we record the failure or request any shutdown.
diff -- tokenspeed-engine/crates/ts-host/src/cache_events.rs
@@ -0,0 +1,453 @@
+// Copyright (c) 2026 LightSeek Foundation
+//
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/distributed/test_muse_owned_projections.py` modified +42/-2
  - runtime: `python/tokenspeed/runtime/entrypoints/engine.py` modified +2/-2; `tokenspeed-engine/crates/ts-host/src/cache_events.rs` added +453/-0; `python/tokenspeed/runtime/cache/transfer/observations.py` added +219/-0; `tokenspeed-engine/crates/ts-scheduler/src/cache_events.rs` added +138/-0; `python/tokenspeed/runtime/cache/l2/executor.py` modified +118/-9; `python/tokenspeed/runtime/engine/scheduler_utils.py` modified +103/-9
- Risk and verification: The selected diff files include tests in `test/runtime/distributed/test_muse_owned_projections.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3668 - perf(comm): store transpose projections' outputs in their owners' rows

- Link: https://github.com/lightseekorg/tokenspeed/pull/3668
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `6e1a8be84f57`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +305/-42, 523 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-11 (19 lines); hunks: -90,9 +90,9; -248,16 +248,13 @@ def matmul_reduce_scatter(; symbols: matmul_reduce_scatter, matmul_to_owners, gather_rows, _prepare_owned_projections, touching `matmul_reduce_scatter, matmul_to_owners, gather_rows`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-11 (19 lines); hunks: -90,9 +90,9; -248,16 +248,13 @@ def matmul_reduce_scatter(; symbols: matmul_reduce_scatter, matmul_to_owners, gather_rows, _prepare_owned_projections
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -90,9 +90,9 @@
-    projection_all_to_all,
+    projection_mm_to_owners,
@@ -248,16 +248,13 @@ def matmul_reduce_scatter(
-        """Project all rows through this rank's columns; return its ``[L, world_size * N]`` rows."""
-        local_rows = self.local_rows(rows)
-        local = x.new_empty((self.world_size * local_rows, weight.shape[0]))
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-11
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3711 - perf(amd): BF16 Gluon GEMMs for the Muse Spark pre-expert projection at 9-128 rows on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3711
- Status/date: merged / 2026-11-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `8e1f4baf7ca6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +2047/-194, 3065 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +130/-0 (130 lines); hunks: -2248,5 +2248,135 @@ def test_prefill_collective_payload_is_validated_in_serv...; symbols: test_prefill_collective_payload_is_validated_in_server_args, test_gathered_projection_warmup_covers_its_gemms, project, test_router_with_mm_warmup_covers_every_shared_row_count, touching `test_prefill_collective_payload_is_validated_in_server_args, test_gathered_projection_warmup_covers_its_gemms, project`; `python/tokenspeed/runtime/models/muse_spark.py` modified +76/-0 (76 lines); hunks: -72,6 +72,7; -429,6 +430,18 @@ def _project(; symbols: _project, warm_local_gemm, _local_weight, forward_with_mm, touching `_project, warm_local_gemm, _local_weight`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +130/-0 (130 lines); hunks: -2248,5 +2248,135 @@ def test_prefill_collective_payload_is_validated_in_serv...; symbols: test_prefill_collective_payload_is_validated_in_server_args, test_gathered_projection_warmup_covers_its_gemms, project, test_router_with_mm_warmup_covers_every_shared_row_count
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +76/-0 (76 lines); hunks: -72,6 +72,7; -429,6 +430,18 @@ def _project(; symbols: _project, warm_local_gemm, _local_weight, forward_with_mm
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -2248,5 +2248,135 @@ def test_prefill_collective_payload_is_validated_in_server_args() -> None:
+@pytest.mark.skipif(
+    not current_platform().is_cdna4, reason="the skinny BF16 GEMM is gfx950-only"
+)
+@pytest.mark.parametrize("ranks", [4, 8])
+def test_gathered_projection_warmup_covers_its_gemms(
+    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype, ranks: int
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -72,6 +72,7 @@
+from tokenspeed_kernel.ops.tuning import kernel_warmup
@@ -429,6 +430,18 @@ def _project(
+    def warm_local_gemm(self) -> None:
+        """Run one two-row local-columns GEMM inside the warm-up scope.
+        Two rows is the fewest that take the GEMM rather than the one-row
+        GEMV; kernels that compile their binaries when a warm-up GEMM meets
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +130/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +76/-0
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3712 - feat(muse-spark): FP8 QKV projection in decode on gfx950 (--dense-fp8-small-m qkv)

- Link: https://github.com/lightseekorg/tokenspeed/pull/3712
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/test_muse_spark_monokernel_seam.py`; associated commits `96dfdee340a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +3286/-55, 3883 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +612/-12 (624 lines); hunks: -239,6 +239,27 @@ def _tiny_model() -> MuseSparkForConditionalGeneration:; -316,13 +337,19 @@ def forward(; symbols: _tiny_model, _forward_context, _stub, forward, touching `_tiny_model, _forward_context, _stub`; `python/tokenspeed/runtime/models/muse_spark.py` modified +372/-30 (402 lines); hunks: -38,9 +38,11; -65,11 +67,16; symbols: _dense_fp8_qkv, _fp8_projections, _row_fp8_probe, _quantize_rows_fp8, touching `_dense_fp8_qkv, _fp8_projections, _row_fp8_probe`; `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +24/-10 (34 lines); hunks: -52,8 +52,12; -619,23 +623,33 @@ def _decode(; symbols: _decode, enable_decode_monokernels, touching `_decode, enable_decode_monokernels`; `test/runtime/test_muse_spark_monokernel_seam.py` modified +55/-0 (55 lines); hunks: -46,6 +46,7; -421,3 +422,57 @@ def test_other_baked_in_values_keep_the_regular_path(overri...; symbols: test_other_baked_in_values_keep_the_regular_path, _fp8_projection, test_no_launch_has_rows_that_the_dense_fp8_projections_take, test_a_launch_refuses_an_fp8_copy_of_its_input_rows, touching `test_other_baked_in_values_keep_the_regular_path, _fp8_projection, test_no_launch_has_rows_that_the_dense_fp8_projections_take`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +612/-12 (624 lines); hunks: -239,6 +239,27 @@ def _tiny_model() -> MuseSparkForConditionalGeneration:; -316,13 +337,19 @@ def forward(; symbols: _tiny_model, _forward_context, _stub, forward
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +372/-30 (402 lines); hunks: -38,9 +38,11; -65,11 +67,16; symbols: _dense_fp8_qkv, _fp8_projections, _row_fp8_probe, _quantize_rows_fp8
  - `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +24/-10 (34 lines); hunks: -52,8 +52,12; -619,23 +623,33 @@ def _decode(; symbols: _decode, enable_decode_monokernels
  - `test/runtime/test_muse_spark_monokernel_seam.py` modified +55/-0 (55 lines); hunks: -46,6 +46,7; -421,3 +422,57 @@ def test_other_baked_in_values_keep_the_regular_path(overri...; symbols: test_other_baked_in_values_keep_the_regular_path, _fp8_projection, test_no_launch_has_rows_that_the_dense_fp8_projections_take, test_a_launch_refuses_an_fp8_copy_of_its_input_rows
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -239,6 +239,27 @@ def _tiny_model() -> MuseSparkForConditionalGeneration:
+def _forward_context(mode: str, rows: int) -> "ForwardContext":
+    """A one-request ForwardContext of ``rows`` rows in ``mode`` (DECODE or
+    EXTEND); the attention backend and KV pool are left to the test."""
+    from tokenspeed.runtime.execution.context import ForwardContext
+    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
+    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -38,9 +38,11 @@
+    mm_has_kernel_with_features,
+    prepare_fp8_channel_weight,
@@ -65,11 +67,16 @@
-from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant, rmsnorm_nvfp4_quant
+from tokenspeed_kernel.ops.quantization import (
+    quantize_fp8,
diff -- python/tokenspeed/runtime/models/muse_spark_monokernel.py
@@ -52,8 +52,12 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +612/-12; `test/runtime/test_muse_spark_monokernel_seam.py` modified +55/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +372/-30; `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +24/-10
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`, `test/runtime/test_muse_spark_monokernel_seam.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3527 - feat: enable projection TP for Kimi-K3.1 DSA

- Link: https://github.com/lightseekorg/tokenspeed/pull/3527
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `6fbe272a763b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +4910/-1047, 3416 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0 (1 lines); hunks: -294,6 +294,7 @@ def _prepare_owned_projections(; symbols: _prepare_owned_projections, touching `_prepare_owned_projections`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0 (1 lines); hunks: -294,6 +294,7 @@ def _prepare_owned_projections(; symbols: _prepare_owned_projections
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -294,6 +294,7 @@ def _prepare_owned_projections(
+            weight_dtype=weight.dtype,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3730 - fix(attention): hold the output gate without pinning it in prefill graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/3730
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `0f3257b08002`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +135/-24, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-1 (3 lines); hunks: -124,6 +124,7; -1322,7 +1323,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-1 (3 lines); hunks: -124,6 +124,7; -1322,7 +1323,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -124,6 +124,7 @@
+    RMSNormOutputGate,
@@ -1322,7 +1323,7 @@ def forward(
-                    (output_gate, self.rms_norm_eps) if gated else None
+                    RMSNormOutputGate(output_gate, self.rms_norm_eps) if gated else None
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3749 - perf(muse-spark): own NVIDIA forward rows from 2048 tokens

- Link: https://github.com/lightseekorg/tokenspeed/pull/3749
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `5e2716fad1f2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-4, 29 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-4 (8 lines); hunks: -1499,8 +1499,8 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Te...; -3321,7 +3321,7 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardConte...; symbols: _project, _can_use_owned_rows, prepare_communication_runtime, touching `_project, _can_use_owned_rows, prepare_communication_runtime`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-4 (8 lines); hunks: -1499,8 +1499,8 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Te...; -3321,7 +3321,7 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardConte...; symbols: _project, _can_use_owned_rows, prepare_communication_runtime
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1499,8 +1499,8 @@ def _project(self, output: torch.Tensor) -> tuple[torch.Tensor, int | None, int]
-# NVIDIA owns rows over NCCL from here; below it the split collectives cost more than they save.
-MUSE_NCCL_OWNED_ROWS_MIN_TOKENS = 4096
+# NVIDIA owns rows from here; below it the split collectives cost more than they save.
+MUSE_OWNED_PROJECTIONS_MIN_TOKENS = 2048
@@ -3321,7 +3321,7 @@ def _can_use_owned_rows(self, rows: int, ctx: ForwardContext) -> bool:
-                rows >= MUSE_NCCL_OWNED_ROWS_MIN_TOKENS
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3751 - fix(client): close local streams on explicit cancellation

- Link: https://github.com/lightseekorg/tokenspeed/pull/3751
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/distributed/test_muse_owned_projections.py`; associated commits `9766c233e34c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 18 files, +817/-60, 1285 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/distributed/test_muse_owned_projections.py` modified +5/-3 (8 lines); hunks: -22,7 +22,8; -87,19 +88,20 @@ def _run_worker(; symbols: _run_worker, touching `_run_worker`; `tokenspeed-engine/crates/ts-py/src/tests.rs` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: exercise, touching `exercise`; `tokenspeed-engine/crates/ts-client/src/client.rs` modified +75/-26 (101 lines); hunks: -204,7 +204,7 @@ type StreamItem = std::result::Result ;; -333,13 +333,18 @@ impl Shared {; `tokenspeed-engine/crates/ts-py/src/lib.rs` modified +43/-8 (51 lines); hunks: -40,6 +40,9; -64,6 +67,13 @@ create_exception!(.
- Code diff details:
  - `test/runtime/distributed/test_muse_owned_projections.py` modified +5/-3 (8 lines); hunks: -22,7 +22,8; -87,19 +88,20 @@ def _run_worker(; symbols: _run_worker
  - `tokenspeed-engine/crates/ts-py/src/tests.rs` added +143/-0 (143 lines); hunks: -0,0 +1,143; symbols: exercise
  - `tokenspeed-engine/crates/ts-client/src/client.rs` modified +75/-26 (101 lines); hunks: -204,7 +204,7 @@ type StreamItem = std::result::Result ;; -333,13 +333,18 @@ impl Shared {
  - `tokenspeed-engine/crates/ts-py/src/lib.rs` modified +43/-8 (51 lines); hunks: -40,6 +40,9; -64,6 +67,13 @@ create_exception!(
  - `tokenspeed-engine/README.md` modified +20/-1 (21 lines); hunks: -32,11 +32,30 @@ and the host launcher remains `ts-host`, backed by the `_hos...
- Key code excerpts:

```diff
diff -- test/runtime/distributed/test_muse_owned_projections.py
@@ -22,7 +22,8 @@
-timeout is unchanged.
+timeout is unchanged. Like serving, workers bind the NCCL group to their CUDA
+device during initialization, before preparing symmetric-memory buffers.
@@ -87,19 +88,20 @@ def _run_worker(
-    torch.cuda.set_device(rank)
+    device = torch.device("cuda", rank)
diff -- tokenspeed-engine/crates/ts-py/src/tests.rs
@@ -0,0 +1,143 @@
+// Copyright (c) 2026 LightSeek Foundation
+//
+// Permission is hereby granted, free of charge, to any person obtaining a copy
+// of this software and associated documentation files (the "Software"), to deal
+// in the Software without restriction, including without limitation the rights
+// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- tokenspeed-engine/crates/ts-client/src/client.rs
@@ -204,7 +204,7 @@ type StreamItem = std::result::Result<OutputChunk, StreamError>;
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/distributed/test_muse_owned_projections.py` modified +5/-3
  - runtime: `tokenspeed-engine/crates/ts-py/src/tests.rs` added +143/-0; `tokenspeed-engine/crates/ts-client/src/client.rs` modified +75/-26; `tokenspeed-engine/crates/ts-py/src/lib.rs` modified +43/-8; `tokenspeed-engine/README.md` modified +20/-1; `python/tokenspeed/runtime/epd/encode_host.py` modified +7/-0; `tokenspeed-engine/crates/ts-client/src/error.rs` modified +5/-0
- Risk and verification: The selected diff files include tests in `test/runtime/distributed/test_muse_owned_projections.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3667 - feat(ascend): suspend and resume ACL graphs with torch-npu-memory-saver

- Link: https://github.com/lightseekorg/tokenspeed/pull/3667
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `382da4455144`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 107 files, +5702/-568, 9083 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +1/-1 (2 lines); hunks: -2776,7 +2776,7 @@ def recording_convert(weight: torch.Tensor):; symbols: recording_convert, touching `recording_convert`; `python/tokenspeed/runtime/models/qwen3.py` modified +60/-0 (60 lines); hunks: -232,6 +232,66 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str...; symbols: get_stacked_params_mapping, supports_weight_discard, required_weight_update_names, weight_discard_redundant_checkpoint_names, touching `get_stacked_params_mapping, supports_weight_discard, required_weight_update_names`; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +30/-3 (33 lines); hunks: -209,6 +209,7 @@ def routed_experts_weights_of_layer(self) -> dict[int, list[...; -241,6 +242,7 @@ def __init__(; symbols: routed_experts_weights_of_layer, __init__, weight_discard_preserved_tensors, weight_discard_redundant_checkpoint_names, touching `routed_experts_weights_of_layer, __init__, weight_discard_preserved_tensors`; `python/tokenspeed/runtime/execution/model_executor.py` modified +19/-7 (26 lines); hunks: -419,6 +419,7 @@ class ModelExecutorConfig:; -593,6 +594,7 @@ def from_server_args(; symbols: ModelExecutorConfig, from_server_args, __init__, capture_graphs, touching `ModelExecutorConfig, from_server_args, __init__`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +1/-1 (2 lines); hunks: -2776,7 +2776,7 @@ def recording_convert(weight: torch.Tensor):; symbols: recording_convert
  - `python/tokenspeed/runtime/models/qwen3.py` modified +60/-0 (60 lines); hunks: -232,6 +232,66 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str...; symbols: get_stacked_params_mapping, supports_weight_discard, required_weight_update_names, weight_discard_redundant_checkpoint_names
  - `python/tokenspeed/runtime/models/base/causal_lm.py` modified +30/-3 (33 lines); hunks: -209,6 +209,7 @@ def routed_experts_weights_of_layer(self) -> dict[int, list[...; -241,6 +242,7 @@ def __init__(; symbols: routed_experts_weights_of_layer, __init__, weight_discard_preserved_tensors, weight_discard_redundant_checkpoint_names
  - `python/tokenspeed/runtime/execution/model_executor.py` modified +19/-7 (26 lines); hunks: -419,6 +419,7 @@ class ModelExecutorConfig:; -593,6 +594,7 @@ def from_server_args(; symbols: ModelExecutorConfig, from_server_args, __init__, capture_graphs
  - `python/tokenspeed/runtime/layers/attention/kv_cache/arena.py` modified +17/-7 (24 lines); hunks: -134,6 +134,7 @@ def __init__(; -142,6 +143,15 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -2776,7 +2776,7 @@ def recording_convert(weight: torch.Tensor):
-    saver = saver_module.TorchMemorySaverAdapter.create(enable=True)
+    saver = saver_module.TorchMemorySaverAdapter.create(enable=True, device="cuda")
diff -- python/tokenspeed/runtime/models/qwen3.py
@@ -232,6 +232,66 @@ def get_stacked_params_mapping(self) -> list[tuple[str, str, int | str]]:
+    @property
+    def supports_weight_discard(self) -> bool:
+        # Enable the new recovery contract on NPU without changing GPU support.
+        return all(parameter.device.type == "npu" for parameter in self.parameters())
+    def required_weight_update_names(self) -> set[str]:
+        stacked = self.get_stacked_params_mapping()
diff -- python/tokenspeed/runtime/models/base/causal_lm.py
@@ -209,6 +209,7 @@ def routed_experts_weights_of_layer(self) -> dict[int, list[torch.Tensor]]:
+    _weight_update_redundant_names: frozenset[str] = frozenset()
@@ -241,6 +242,7 @@ def __init__(
+        self._weight_update_redundant_names = frozenset()
@@ -546,14 +548,31 @@ def weight_discard_preserved_tensors(self) -> tuple[torch.Tensor, ...]:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +1/-1
  - runtime: `python/tokenspeed/runtime/models/qwen3.py` modified +60/-0; `python/tokenspeed/runtime/models/base/causal_lm.py` modified +30/-3; `python/tokenspeed/runtime/execution/model_executor.py` modified +19/-7; `python/tokenspeed/runtime/layers/attention/kv_cache/arena.py` modified +17/-7; `python/tokenspeed/runtime/models/llama_eagle3.py` modified +6/-2; `python/tokenspeed/runtime/layers/moe/expert.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3908 - test(amd): trim low-value AMD kernel tests

- Link: https://github.com/lightseekorg/tokenspeed/pull/3908
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_qkvg_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_slots_gfx950.py` and 6 files; associated commits `674a1660443b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +2397/-1638, 6584 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-62 (115 lines); hunks: -1563,7 +1563,7 @@ def test_moetail_lamport_codegen(block_m):; -3517,57 +3517,62 @@ def one(item):; symbols: test_moetail_lamport_codegen, test_moetail_column_senders_push_whole_lines, one, test_muse_collective_replay, touching `test_moetail_lamport_codegen, test_moetail_column_senders_push_whole_lines, one`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +67/-43 (110 lines); hunks: -477,8 +477,14 @@ def test_the_kernel_boundary_refuses_experts_of_another_lay...; -503,36 +509,14 @@ def test_the_kernel_boundary_packs_a_layer_for_its_launche...; symbols: test_the_kernel_boundary_refuses_experts_of_another_layout, test_the_kernel_boundary_packs_a_layer_for_its_launches, test_the_kernel_boundary_refuses_a_kernel_name_as_its_solution, test_one_binary_serves_every_layer_step_and_length, touching `test_the_kernel_boundary_refuses_experts_of_another_layout, test_the_kernel_boundary_packs_a_layer_for_its_launches, test_the_kernel_boundary_refuses_a_kernel_name_as_its_solution`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py` modified +39/-13 (52 lines); hunks: -117,20 +117,46 @@ def _plan(splits: int, rows: int, chain: int) -> Plan:; symbols: _plan, _attention_cases, test_attention_matches_the_regular_path_math, touching `_plan, _attention_cases, test_attention_matches_the_regular_path_math`; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +8/-3 (11 lines); hunks: -349,15 +349,18 @@ def _spawn(rows: int, source_rows: int, out, present) -> N...; -374,7 +377,9 @@ def test_moe_tail_combines_projects_and_closes_the_layer_on_...; symbols: _spawn, test_moe_tail_combines_projects_and_closes_the_layer, test_moe_tail_combines_projects_and_closes_the_layer_on_two_gpus, test_ffn_words_past_8_rows_match_the_tagged_pairs, touching `_spawn, test_moe_tail_combines_projects_and_closes_the_layer, test_moe_tail_combines_projects_and_closes_the_layer_on_two_gpus`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-62 (115 lines); hunks: -1563,7 +1563,7 @@ def test_moetail_lamport_codegen(block_m):; -3517,57 +3517,62 @@ def one(item):; symbols: test_moetail_lamport_codegen, test_moetail_column_senders_push_whole_lines, one, test_muse_collective_replay
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +67/-43 (110 lines); hunks: -477,8 +477,14 @@ def test_the_kernel_boundary_refuses_experts_of_another_lay...; -503,36 +509,14 @@ def test_the_kernel_boundary_packs_a_layer_for_its_launche...; symbols: test_the_kernel_boundary_refuses_experts_of_another_layout, test_the_kernel_boundary_packs_a_layer_for_its_launches, test_the_kernel_boundary_refuses_a_kernel_name_as_its_solution, test_one_binary_serves_every_layer_step_and_length
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py` modified +39/-13 (52 lines); hunks: -117,20 +117,46 @@ def _plan(splits: int, rows: int, chain: int) -> Plan:; symbols: _plan, _attention_cases, test_attention_matches_the_regular_path_math
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +8/-3 (11 lines); hunks: -349,15 +349,18 @@ def _spawn(rows: int, source_rows: int, out, present) -> N...; -374,7 +377,9 @@ def test_moe_tail_combines_projects_and_closes_the_layer_on_...; symbols: _spawn, test_moe_tail_combines_projects_and_closes_the_layer, test_moe_tail_combines_projects_and_closes_the_layer_on_two_gpus, test_ffn_words_past_8_rows_match_the_tagged_pairs
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_qkvg_gfx950.py` modified +8/-3 (11 lines); hunks: -93,9 +93,14 @@ def _inputs(rows: int):; symbols: _inputs, test_qkvg_halves_sum_to_the_bf16_rounded_fp32_projection
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1563,7 +1563,7 @@ def test_moetail_lamport_codegen(block_m):
-@pytest.mark.parametrize("rows", [9, 12, 16])
+@pytest.mark.parametrize("rows", [9, 16])
@@ -3517,57 +3517,62 @@ def one(item):
+_MUSE_REPLAY_CHECKS = (
+    pytest.param(
+        partial(_muse_boundary_worker, sharded=False), "nccl", id="boundary_push"
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py
@@ -477,8 +477,14 @@ def test_the_kernel_boundary_refuses_experts_of_another_layout():
-@pytest.mark.parametrize("solution", [None, "gluon"])
-@pytest.mark.parametrize("full", [False, True])
+# Each kind of layer and each way of selecting the solution, once.
+@pytest.mark.parametrize(
+    "full, solution",
+    [
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py
@@ -117,20 +117,46 @@ def _plan(splits: int, rows: int, chain: int) -> Plan:
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +53/-62; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +67/-43; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py` modified +39/-13; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +8/-3; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_qkvg_gfx950.py` modified +8/-3; `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_slots_gfx950.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attention_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3933 - ci(amd-kernel): Retune Muse Spark gfx950 benchmarks to AgentX shapes

- Link: https://github.com/lightseekorg/tokenspeed/pull/3933
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/layernorm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` and 6 files; associated commits `12e1a9959918`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +1334/-941, 3246 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` modified +287/-83 (370 lines); hunks: -4,26 +4,26; -34,118 +34,322; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` modified +272/-51 (323 lines); hunks: -2,66 +2,57; -74,41 +65,146; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` modified +119/-15 (134 lines); hunks: -12,17 +12,35; -36,15 +54,35; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` modified +64/-67 (131 lines); hunks: -6,17 +6,14; -32,15 +29,38.
- Code diff details:
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` modified +287/-83 (370 lines); hunks: -4,26 +4,26; -34,118 +34,322
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` modified +272/-51 (323 lines); hunks: -2,66 +2,57; -74,41 +65,146
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` modified +119/-15 (134 lines); hunks: -12,17 +12,35; -36,15 +54,35
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` modified +64/-67 (131 lines); hunks: -6,17 +6,14; -32,15 +29,38
  - `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/README.md` added +65/-0 (65 lines); hunks: -0,0 +1,65
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json
@@ -4,26 +4,26 @@
-    "dtype": "bfloat16"
+    "dtype": "bfloat16",
+    "kv_cache_dtype": "float8_e4m3fn"
-      "id": "muse_spark.attention.mha_decode_with_kvcache/tp8-sliding-bfloat16",
+      "id": "muse_spark.attention.mha_decode_with_kvcache/tp8-verify-t8-217k-sliding-float8",
-          "batch": [
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json
@@ -2,66 +2,57 @@
-      "id": "muse_spark.gemm.mv/tp8-qkv_gate-n2304-k8192-bfloat16",
+      "id": "muse_spark.gemm.mv/tp8-o_proj-decode-n8192-k1024-bfloat16",
-          "M": [
-            1,
-            16
-          ],
diff -- tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json
@@ -12,17 +12,35 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json` modified +287/-83; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json` modified +272/-51; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json` modified +119/-15; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/moe.json` modified +64/-67; `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/README.md` added +65/-0; `tokenspeed-kernel/benchmarks/amd/gfx950/beam/moe.json` removed +0/-50
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/attention.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/gemm.json`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/residual.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #3940 - ci(amd): tighten the gfx950 monokernel perf gates

- Link: https://github.com/lightseekorg/tokenspeed/pull/3940
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `05d41b920514`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +22/-19, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +13/-10 (23 lines); hunks: -98,16 +98,19 @@ perf:.
- Code diff details:
  - `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +13/-10 (23 lines); hunks: -98,16 +98,19 @@ perf:
- Key code excerpts:

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -98,16 +98,19 @@ perf:
-perf_threshold: 0.9
+perf_threshold: 0.95
-# 1: rounded down from the median of three runs on this runner (771.7 tok/s
-# per request, 79.4 tok/s per GPU, 125 / 128 correct). The regular path
-# decodes about 20% slower on this recipe, below 0.9 of the reference.
-# 2: rounded down from the median of three runs on this runner (558.3 tok/s
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +13/-10
- Risk and verification: The selected diff files include tests in `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3947 - refactor(amd): drop dead gfx950 and gfx1250 kernel code

- Link: https://github.com/lightseekorg/tokenspeed/pull/3947
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py`; associated commits `e265aa1bc247`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +25/-227, 468 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py` modified +4/-10 (14 lines); hunks: -30,7 +30,6; -239,16 +238,11 @@ def attention_z(qkvg, k_cache, v_cache, table, length, win...; symbols: attention_z, expert_partials, expert_partials_of, touching `attention_z, expert_partials, expert_partials_of`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/weight_preprocess.py` modified +6/-45 (51 lines); hunks: -50,26 +50,10; -92,12 +76,11 @@ def _make_k_packed_mxfp4_weight(quant_tensor: torch.Tensor)...; symbols: InFlexData, FlexCtx, PrecisionConfig, _make_k_packed_mxfp4_weight, touching `InFlexData, FlexCtx, PrecisionConfig`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/projection.py` modified +0/-40 (40 lines); hunks: -578,43 +578,3 @@ def scatter_fold_stage(; symbols: scatter_fold_stage, reduce_columns, reduce_stage, touching `scatter_fold_stage, reduce_columns, reduce_stage`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/mx.py` modified +0/-28 (28 lines); hunks: -402,15 +402,6 @@ def _scale_operand(scale, i: gl.constexpr, SPLIT: gl.conste...; -615,25 +606,6 @@ def pack_bytes(data):; symbols: _scale_operand, gemv_template, _a_tile, pack_bytes, touching `_scale_operand, gemv_template, _a_tile`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py` modified +4/-10 (14 lines); hunks: -30,7 +30,6; -239,16 +238,11 @@ def attention_z(qkvg, k_cache, v_cache, table, length, win...; symbols: attention_z, expert_partials, expert_partials_of
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/weight_preprocess.py` modified +6/-45 (51 lines); hunks: -50,26 +50,10; -92,12 +76,11 @@ def _make_k_packed_mxfp4_weight(quant_tensor: torch.Tensor)...; symbols: InFlexData, FlexCtx, PrecisionConfig, _make_k_packed_mxfp4_weight
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/projection.py` modified +0/-40 (40 lines); hunks: -578,43 +578,3 @@ def scatter_fold_stage(; symbols: scatter_fold_stage, reduce_columns, reduce_stage
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/mx.py` modified +0/-28 (28 lines); hunks: -402,15 +402,6 @@ def _scale_operand(scale, i: gl.constexpr, SPLIT: gl.conste...; -615,25 +606,6 @@ def pack_bytes(data):; symbols: _scale_operand, gemv_template, _a_tile, pack_bytes
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/mailbox.py` modified +4/-19 (23 lines); hunks: -514,18 +514,12 @@ def poll(scratch, offsets, tag, plan: gl.constexpr):; -541,13 +535,6 @@ def _poll_many_waves(; symbols: poll, poll_waves, poll_many_waves, _poll_many_waves
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py
@@ -30,7 +30,6 @@
-    raw_experts,
@@ -239,16 +238,11 @@ def attention_z(qkvg, k_cache, v_cache, table, length, window, cs):
-def expert_partials(rank: int, experts: int, pooled, gain, ids) -> torch.Tensor:
-    """Rank ``rank``'s BF16 route partials ``[rows, 8, 4096]`` of each row's
-    picks ``ids [rows, 8]`` (``pooled [rows, 4096]``), on ``pooled``'s device.
-    Each picked expert is dequantized once."""
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/weight_preprocess.py
@@ -50,26 +50,10 @@
-@dataclass
-class InFlexData:
-    dtype: torch.dtype | None = None
-    scale: torch.Tensor | None = None
-@dataclass
-class FlexCtx:
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/projection.py
@@ -578,43 +578,3 @@ def scatter_fold_stage(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py` modified +4/-10
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/weight_preprocess.py` modified +6/-45; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/projection.py` modified +0/-40; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/mx.py` modified +0/-28; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/mailbox.py` modified +4/-19; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/weights.py` modified +3/-20; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/preprocess.py` modified +1/-5
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/muse_spark_reference.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3986 - refactor(cache): use int64 token write slots across backends

- Link: https://github.com/lightseekorg/tokenspeed/pull/3986
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`; associated commits `d41c0b3927fb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 67 files, +1125/-375, 3078 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +10/-10 (20 lines); hunks: -334,7 +334,7 @@ def launch(; -551,7 +551,7 @@ def compile_launch(; symbols: launch, compile_launch, _tap_context_worker, _zero_shard_worker, touching `launch, compile_launch, _tap_context_worker`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +6/-5 (11 lines); hunks: -897,8 +897,8 @@ def launch_gluon_muse_spark_layer_gfx950(; -972,9 +972,10 @@ def launch_gluon_muse_spark_layer_gfx950(; symbols: launch_gluon_muse_spark_layer_gfx950, touching `launch_gluon_muse_spark_layer_gfx950`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py` modified +3/-3 (6 lines); hunks: -187,9 +187,9 @@ def muse_spark_layer_decode(; symbols: muse_spark_layer_decode, touching `muse_spark_layer_decode`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +2/-2 (4 lines); hunks: -948,7 +948,7 @@ def launch_gluon_qwen4_exp_qsa_layer_gfx950(; -1001,7 +1001,7 @@ def launch_gluon_qwen4_exp_qsa_layer_gfx950(; symbols: launch_gluon_qwen4_exp_qsa_layer_gfx950, touching `launch_gluon_qwen4_exp_qsa_layer_gfx950`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +10/-10 (20 lines); hunks: -334,7 +334,7 @@ def launch(; -551,7 +551,7 @@ def compile_launch(; symbols: launch, compile_launch, _tap_context_worker, _zero_shard_worker
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +6/-5 (11 lines); hunks: -897,8 +897,8 @@ def launch_gluon_muse_spark_layer_gfx950(; -972,9 +972,10 @@ def launch_gluon_muse_spark_layer_gfx950(; symbols: launch_gluon_muse_spark_layer_gfx950
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py` modified +3/-3 (6 lines); hunks: -187,9 +187,9 @@ def muse_spark_layer_decode(; symbols: muse_spark_layer_decode
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +2/-2 (4 lines); hunks: -948,7 +948,7 @@ def launch_gluon_qwen4_exp_qsa_layer_gfx950(; -1001,7 +1001,7 @@ def launch_gluon_qwen4_exp_qsa_layer_gfx950(; symbols: launch_gluon_qwen4_exp_qsa_layer_gfx950
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +1/-1 (2 lines); hunks: -208,7 +208,7 @@ def head_stage(; symbols: head_stage
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py
@@ -334,7 +334,7 @@ def launch(
-                slot=slots.to(torch.int32).to(dev),
+                slot=slots.to(dev),
@@ -551,7 +551,7 @@ def compile_launch(
-            slot=slots.to(torch.int32).to(dev),
+            slot=slots.to(dev),
@@ -660,7 +660,7 @@ def _tap_context_worker(rank: int, port: int) -> None:
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py
@@ -897,8 +897,8 @@ def launch_gluon_muse_spark_layer_gfx950(
-        seq_len, slot: int32 ``[rows]``: each row's length including its
-            token, and the KV cache slot of the token.
+        seq_len: int32 ``[rows]``: each row's length including its token.
+        slot: int32 or int64 ``[rows]``: the token's KV cache slot.
@@ -972,9 +972,10 @@ def launch_gluon_muse_spark_layer_gfx950(
-    for name, t in (("seq_len", seq_len), ("slot", slot)):
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py
@@ -187,9 +187,9 @@ def muse_spark_layer_decode(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +10/-10
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +6/-5; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/__init__.py` modified +3/-3; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/layer.py` modified +2/-2; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +1/-1; `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/inkling2/monokernel/__init__.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3800 - perf(muse-spark): the TP4 attention two-shot all-reduce runs the layer boundary in the same launch

- Link: https://github.com/lightseekorg/tokenspeed/pull/3800
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `5cf4824424a0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +878/-20, 1053 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-0 (4 lines); hunks: -3022,6 +3022,10 @@ def forward(; symbols: forward, touching `forward`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +351/-0 (351 lines); hunks: -30,6 +30,8; -507,6 +509,355 @@ def iris_fused_lamport_allreduce_muse_attntail(; symbols: iris_fused_lamport_allreduce_muse_attntail, _iris_muse_twoshot_send_tiles, _iris_muse_twoshot_finish_row, iris_fused_lamport_twoshot_muse_attntail, touching `iris_fused_lamport_allreduce_muse_attntail, _iris_muse_twoshot_send_tiles, _iris_muse_twoshot_finish_row`; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +260/-0 (260 lines); hunks: -664,6 +664,266 @@ def sequence():; symbols: sequence, _muse_twoshot_boundary_worker, admitted, partial_rows, touching `sequence, _muse_twoshot_boundary_worker, admitted`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +218/-4 (222 lines); hunks: -56,6 +56,7; -230,8 +231,44 @@ def heap_bytes(; symbols: heap_bytes, _twoshot_boundary_max_rows, _twoshot_boundary_region_shape, _int8_payload_buffers, touching `heap_bytes, _twoshot_boundary_max_rows, _twoshot_boundary_region_shape`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-0 (4 lines); hunks: -3022,6 +3022,10 @@ def forward(; symbols: forward
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +351/-0 (351 lines); hunks: -30,6 +30,8; -507,6 +509,355 @@ def iris_fused_lamport_allreduce_muse_attntail(; symbols: iris_fused_lamport_allreduce_muse_attntail, _iris_muse_twoshot_send_tiles, _iris_muse_twoshot_finish_row, iris_fused_lamport_twoshot_muse_attntail
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +260/-0 (260 lines); hunks: -664,6 +664,266 @@ def sequence():; symbols: sequence, _muse_twoshot_boundary_worker, admitted, partial_rows
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +218/-4 (222 lines); hunks: -56,6 +56,7; -230,8 +231,44 @@ def heap_bytes(; symbols: heap_bytes, _twoshot_boundary_max_rows, _twoshot_boundary_region_shape, _int8_payload_buffers
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -3022,6 +3022,10 @@ def forward(
+                # Not a registry dispatch: the fused all-reduce + boundary
+                # kernels exchange through mailboxes on the Iris symmetric
+                # heap, which only the prepared state sizes and owns, so the
+                # state picks the kernel.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -30,6 +30,8 @@
+    iris_lamport_twoshot_clear_phase,
+    iris_lamport_twoshot_rs_push,
@@ -507,6 +509,355 @@ def iris_fused_lamport_allreduce_muse_attntail(
+# ---------------------------------------------------------------------------
+# TP4 Lamport two-shot all-reduce + boundary, past the one-shot boundary's rows
+# ---------------------------------------------------------------------------
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -664,6 +664,266 @@ def sequence():
+def _muse_twoshot_boundary_worker(rank, world_size, device):
+    """The fused TP4 two-shot boundary equals the unfused path bit for bit.
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +4/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +351/-0; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +218/-4
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +260/-0
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4209 - fix(muse): read a vocab-sharded LM head over its group under attention DP

- Link: https://github.com/lightseekorg/tokenspeed/pull/4209
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `aa1d60858c2f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +94/-6, 118 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +79/-0 (79 lines); hunks: -2163,6 +2163,85 @@ def test_gathered_projection_reads_a_square_weight_as_out...; symbols: test_gathered_projection_reads_a_square_weight_as_out_by_in, _lm_head_tp_under_attention_dp_worker, test_lm_head_tp_under_attention_dp_returns_the_whole_vocabulary, _gathered_mxfp4_workspace_worker, touching `test_gathered_projection_reads_a_square_weight_as_out_by_in, _lm_head_tp_under_attention_dp_worker, test_lm_head_tp_under_attention_dp_returns_the_whole_vocabulary`; `python/tokenspeed/runtime/models/muse_spark.py` modified +15/-6 (21 lines); hunks: -4210,16 +4210,25 @@ def get_input_embeddings(self) -> nn.Module:; symbols: get_input_embeddings, resolve_logits_processor, _log_dense_fp8_memory, touching `get_input_embeddings, resolve_logits_processor, _log_dense_fp8_memory`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +79/-0 (79 lines); hunks: -2163,6 +2163,85 @@ def test_gathered_projection_reads_a_square_weight_as_out...; symbols: test_gathered_projection_reads_a_square_weight_as_out_by_in, _lm_head_tp_under_attention_dp_worker, test_lm_head_tp_under_attention_dp_returns_the_whole_vocabulary, _gathered_mxfp4_workspace_worker
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +15/-6 (21 lines); hunks: -4210,16 +4210,25 @@ def get_input_embeddings(self) -> nn.Module:; symbols: get_input_embeddings, resolve_logits_processor, _log_dense_fp8_memory
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -2163,6 +2163,85 @@ def test_gathered_projection_reads_a_square_weight_as_out_by_in(
+def _lm_head_tp_under_attention_dp_worker(rank: int, port: int) -> None:
+    """One of two ``mp.spawn`` ranks checking Muse's logits under attention DP.
+    Attention DP 2 with ``--lm-head-tp-size 2`` on CPU over gloo: each rank's
+    rows must come back with logits over the whole vocabulary.
+    """
+    from tokenspeed.runtime.distributed.process_group_manager import (
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -4210,16 +4210,25 @@ def get_input_embeddings(self) -> nn.Module:
+        """The processor over the head's group.
+        Under attention DP the head is replicated and read over the attention
+        TP group, where DP sampling splits its rows, unless
+        ``--lm-head-tp-size`` vocab-shards it over the LM-head group.
+        """
+        mapping = self.mapping
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +79/-0
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +15/-6
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4122 - perf(muse-spark): owners keep the attention output gate in the QKVG all-to-all

- Link: https://github.com/lightseekorg/tokenspeed/pull/4122
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` and 6 files; associated commits `4bc0c9a41201`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +471/-111, 1027 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +125/-7 (132 lines); hunks: -243,6 +243,18 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; -326,6 +338,35 @@ def check_owned_heads(heads, owned_heads):; symbols: _muse_owned_qkvg_worker, check_owned_heads, check_local_gate, run, touching `_muse_owned_qkvg_worker, check_owned_heads, check_local_gate`; `python/tokenspeed/runtime/models/muse_spark.py` modified +78/-28 (106 lines); hunks: -1244,25 +1244,33 @@ def forward(; -1286,9 +1294,12 @@ def forward(; symbols: forward, touching `forward`; `test/runtime/models/test_muse_spark.py` modified +51/-20 (71 lines); hunks: -1167,7 +1167,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_pr...; -1177,16 +1177,19 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_...; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, transpose, touching `test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, transpose`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +71/-11 (82 lines); hunks: -401,6 +401,10 @@ def __init__(; -628,13 +632,16 @@ def acquire_owned_qkvg_output(self, rows: int) -> torch.Te...; symbols: __init__, acquire_owned_qkvg_output, all_to_all_transpose_qkvg, touching `__init__, acquire_owned_qkvg_output, all_to_all_transpose_qkvg`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +125/-7 (132 lines); hunks: -243,6 +243,18 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; -326,6 +338,35 @@ def check_owned_heads(heads, owned_heads):; symbols: _muse_owned_qkvg_worker, check_owned_heads, check_local_gate, run
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +78/-28 (106 lines); hunks: -1244,25 +1244,33 @@ def forward(; -1286,9 +1294,12 @@ def forward(; symbols: forward
  - `test/runtime/models/test_muse_spark.py` modified +51/-20 (71 lines); hunks: -1167,7 +1167,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_pr...; -1177,16 +1177,19 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_...; symbols: test_attention_leaves_norm_rope_and_kv_write_to_the_prologue, test_owned_attention_stores_prepared_rows_once, transpose
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +71/-11 (82 lines); hunks: -401,6 +401,10 @@ def __init__(; -628,13 +632,16 @@ def acquire_owned_qkvg_output(self, rows: int) -> torch.Te...; symbols: __init__, acquire_owned_qkvg_output, all_to_all_transpose_qkvg
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +42/-22 (64 lines); hunks: -2656,32 +2656,52 @@ def check(rows):; symbols: check
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -243,6 +243,18 @@ def _muse_owned_qkvg_worker(rank, world_size, device):
+    # The owners' gate buffer: sized once from the owned-row limit, and every
+    # acquisition (every layer, every row count) reuses its storage.
+    state.prepare_owned_gate()
+    storage = state.owned_gate
+    limit = state.all_reduce.producer_direct_max_numel // 8192
+    assert storage.shape == ((limit + world_size - 1) // world_size, 8192)
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1244,25 +1244,33 @@ def forward(
-        project: bool,
+        heads_to_owners_rows: int | None,
-        Without ``project`` the gated heads [rows, heads * head_dim] come back
-        unprojected, for the owner-side output projection
-        (``project_owned_heads``).
+        ``heads_to_owners_rows``: the global row count when the attention
diff -- test/runtime/models/test_muse_spark.py
@@ -1167,7 +1167,7 @@ def test_attention_leaves_norm_rope_and_kv_write_to_the_prologue(
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +125/-7; `test/runtime/models/test_muse_spark.py` modified +51/-20; `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +42/-22
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +78/-28; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +71/-11; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +26/-16
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2930 - feat(iris): Lamport all-reduces, producer-direct and column gathers on gfx1250

- Link: https://github.com/lightseekorg/tokenspeed/pull/2930
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `0a2dd1893177`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +990/-347, 2204 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +13/-46 (59 lines); hunks: -22,14 +22,13; -38,38 +37,6; symbols: _get_open_port, _skip_if_unsupported, _spawn_and_collect, _communication_worker, touching `_get_open_port, _skip_if_unsupported, _spawn_and_collect`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +13/-14 (27 lines); hunks: -382,7 +382,7 @@ def __init__(; -551,7 +551,7 @@ def reduce_moe(; symbols: __init__, reduce_moe, _run_lamport_topk, _reduce_attention_lamport, touching `__init__, reduce_moe, _run_lamport_topk`; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +3/-3 (6 lines); hunks: -3009,11 +3009,11 @@ def prepare_muse_communication(; symbols: prepare_muse_communication, touching `prepare_muse_communication`.
- Code diff details:
  - `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +13/-46 (59 lines); hunks: -22,14 +22,13; -38,38 +37,6; symbols: _get_open_port, _skip_if_unsupported, _spawn_and_collect, _communication_worker
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +13/-14 (27 lines); hunks: -382,7 +382,7 @@ def __init__(; -551,7 +551,7 @@ def reduce_moe(; symbols: __init__, reduce_moe, _run_lamport_topk, _reduce_attention_lamport
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +3/-3 (6 lines); hunks: -3009,11 +3009,11 @@ def prepare_muse_communication(; symbols: prepare_muse_communication
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -22,14 +22,13 @@
-import socket
-import torch.multiprocessing as mp
+from iris_dist_utils import get_open_port, skip_if_unsupported, spawn_and_collect
@@ -38,38 +37,6 @@
-def _get_open_port() -> int:
-    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py
@@ -382,7 +382,7 @@ def __init__(
-                all_reduce.producer,
+                all_reduce.peers,
@@ -551,7 +551,7 @@ def reduce_moe(
-                self.lamport.run(output)
+                self.lamport.run(self.all_reduce.producer.data, output)
@@ -660,13 +660,13 @@ def _run_lamport_topk(
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -3009,11 +3009,11 @@ def prepare_muse_communication(
```

- Extracted files (not manually reviewed):
  - tests: `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +13/-46
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/kimi_k3/__init__.py` modified +13/-14; `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3772 - feat(amd): Gluon draft-tree decode over BF16 and FP8 E4M3 KV on gfx950

- Link: https://github.com/lightseekorg/tokenspeed/pull/3772
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; associated commits `d96fefbbde09`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1357/-96, 1992 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +1/-0 (1 lines); hunks: -957,6 +957,7 @@ def muse_attntail_attention(; symbols: muse_attntail_attention, touching `muse_attntail_attention`.
- Code diff details:
  - `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +1/-0 (1 lines); hunks: -957,6 +957,7 @@ def muse_attntail_attention(; symbols: muse_attntail_attention
- Key code excerpts:

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -957,6 +957,7 @@ def muse_attntail_attention(
+        cache_seqlens_ptr,
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4264 - ci: move Muse Spark benchmark to the MI350 8-GPU bench runner

- Link: https://github.com/lightseekorg/tokenspeed/pull/4264
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `0777d67c8fcc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1 (2 lines); hunks: -30,7 +30,7 @@ model_sources:.
- Code diff details:
  - `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1 (2 lines); hunks: -30,7 +30,7 @@ model_sources:
- Key code excerpts:

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -30,7 +30,7 @@ model_sources:
-    - amd-mi35x-8gpu-test
+    - amd-mi350-8gpu-bench
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4278 - docs: refactor user guides and navigation

- Link: https://github.com/lightseekorg/tokenspeed/pull/4278
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `ceb785fa68af`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 115 files, +13110/-7197, 21077 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/recipes/muse-spark-open.md` added +222/-0 (222 lines); hunks: -0,0 +1,222.
- Code diff details:
  - `docs/recipes/muse-spark-open.md` added +222/-0 (222 lines); hunks: -0,0 +1,222
- Key code excerpts:

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -0,0 +1,222 @@
+<a id="muse-spark-open"></a>
+# Serve Muse Spark Open
+Serve [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
+with MXFP4 on eight AMD MI355X GPUs or NVFP4 on four NVIDIA B300 GPUs, and
+tune the serving configuration for your workload.
+## Prerequisites
```

- Extracted files (not manually reviewed):
  - docs: `docs/recipes/muse-spark-open.md` added +222/-0
- Risk and verification: The matched documentation or recipe is in `docs/recipes/muse-spark-open.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #4298 - docs: select hardware in each model recipe to generate its launch command

- Link: https://github.com/lightseekorg/tokenspeed/pull/4298
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `82ee387c1597`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +810/-1708, 3743 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/recipes/muse-spark-open.md` modified +19/-81 (100 lines); hunks: -1,5 +1,5; -25,6 +25,20 @@ Before you start, complete the following prerequisites:.
- Code diff details:
  - `docs/recipes/muse-spark-open.md` modified +19/-81 (100 lines); hunks: -1,5 +1,5; -25,6 +25,20 @@ Before you start, complete the following prerequisites:
- Key code excerpts:

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -1,5 +1,5 @@
-# Serve Muse Spark Open
+# Muse Spark Open
@@ -25,6 +25,20 @@ Before you start, complete the following prerequisites:
+## Launch the server
+Select your hardware. On MI355X, also select the concurrency of your agentic
+workload. The builder prints the launch command and the request that verifies the
```

- Extracted files (not manually reviewed):
  - docs: `docs/recipes/muse-spark-open.md` modified +19/-81
- Risk and verification: The matched documentation or recipe is in `docs/recipes/muse-spark-open.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #4071 - perf(amd): size Gluon Petit's per-rank token capacity from the server

- Status/date: merged / 2026-12-07T20:06:24Z

The AMD Gluon Petit MoE buffer is sized per rank, while the server previously chose chunked prefill independently. Default chunk sizing now respects the model/backend capacity and explicit oversized prefill or decode limits are rejected. Verify attention-DP and EP settings and the effective per-rank token cap on the intended GPU.

`else min(DEFAULT_CHUNKED_PREFILL_SIZE, capacity.max_tokens_per_rank)` · [Changed source: `python/tokenspeed/runtime/engine/rank_setup.py`](https://github.com/lightseekorg/tokenspeed/blob/a04b90128124e148a9db1896fa934c53bc62090b/python/tokenspeed/runtime/engine/rank_setup.py) · [Full patch, 1,858 lines, 34 files, +864/−167](https://github.com/lightseekorg/tokenspeed/pull/4071/files)

### PR #4334 - ci: run multi-process runtime tests one at a time

- Status/date: merged / 2026-12-07T21:12:38Z

Concurrent multi-process tests could share GPUs and collide on rendezvous or collectives. Runtime suites now register an exclusive group so the scheduler runs those tests one at a time, and a pre-commit check enforces registration. Validate grouped tests and independent tests in the same suite; this change affects CI scheduling.

`exclusive_group="process-groups"` · [Changed source: `test/runtime/distributed/test_block_draft_shared_head.py`](https://github.com/lightseekorg/tokenspeed/blob/c06b55c91c9871b48557f4f83e9d776066ba3c2a/test/runtime/distributed/test_block_draft_shared_head.py) · [Full patch, 908 lines, 56 files, +142/−59](https://github.com/lightseekorg/tokenspeed/pull/4334/files)

### PR #3894 - perf(dsv41,moe): add gated BF16 MegaGate routing, MegaMHC staging, and Triton expert load recording

- Link: https://github.com/lightseekorg/tokenspeed/pull/3894
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `a6e01eda441d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 87 files, +4525/-283, 6994 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -2202,6 +2202,7 @@ def _experts_combined(; -2715,6 +2716,7 @@ def _gathered_expert_partial(; symbols: _experts_combined, _gathered_expert_partial, forward_rank_local, touching `_experts_combined, _gathered_expert_partial, forward_rank_local`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +3/-0 (3 lines); hunks: -2202,6 +2202,7 @@ def _experts_combined(; -2715,6 +2716,7 @@ def _gathered_expert_partial(; symbols: _experts_combined, _gathered_expert_partial, forward_rank_local
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2202,6 +2202,7 @@ def _experts_combined(
+            routing_staged=False,
@@ -2715,6 +2716,7 @@ def _gathered_expert_partial(
+            routing_staged=False,
@@ -2777,6 +2779,7 @@ def forward_rank_local(
+                routing_staged=False,
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/tokenspeed/runtime/models/muse_spark.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4411 - feat(cache): a sliding block draft keeps its window in a group of its own

- Link: https://github.com/lightseekorg/tokenspeed/pull/4411
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`; associated commits `8548452e08b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +311/-38, 500 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark.py` modified +228/-0 (228 lines); hunks: -25,6 +25,7; -33,6 +34,7; symbols: test_muse_spark_config_groups_the_attention_pattern_into_caches, _ModelMetadata, _LaunchMetadata, _mha_attn_config, touching `test_muse_spark_config_groups_the_attention_pattern_into_caches, _ModelMetadata, _LaunchMetadata`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/ordinary.py` modified +38/-5 (43 lines); hunks: -55,8 +55,10; -88,6 +90,8 @@ def group_ids(self) -> tuple[str, ...]:; symbols: group_ids, layer_types, sliding_window_tokens, groups, touching `group_ids, layer_types, sliding_window_tokens`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +3/-30 (33 lines); hunks: -79,14 +79,14; -195,33 +195,6 @@ def target_group_ids(self) -> tuple[str, ...]:; symbols: target_group_ids, num_target_layers, draft_window_tokens, group_ids, touching `target_group_ids, num_target_layers, draft_window_tokens`; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +29/-0 (29 lines); hunks: -31,6 +31,9; -340,6 +343,32 @@ def num_draft_layers(self) -> int:; symbols: num_draft_layers, draft_window_tokens, layer_kv_head_counts, touching `num_draft_layers, draft_window_tokens, layer_kv_head_counts`.
- Code diff details:
  - `test/runtime/models/test_muse_spark.py` modified +228/-0 (228 lines); hunks: -25,6 +25,7; -33,6 +34,7; symbols: test_muse_spark_config_groups_the_attention_pattern_into_caches, _ModelMetadata, _LaunchMetadata, _mha_attn_config
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/ordinary.py` modified +38/-5 (43 lines); hunks: -55,8 +55,10; -88,6 +90,8 @@ def group_ids(self) -> tuple[str, ...]:; symbols: group_ids, layer_types, sliding_window_tokens, groups
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +3/-30 (33 lines); hunks: -79,14 +79,14; -195,33 +195,6 @@ def target_group_ids(self) -> tuple[str, ...]:; symbols: target_group_ids, num_target_layers, draft_window_tokens, group_ids
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +29/-0 (29 lines); hunks: -31,6 +31,9; -340,6 +343,32 @@ def num_draft_layers(self) -> int:; symbols: num_draft_layers, draft_window_tokens, layer_kv_head_counts
  - `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py` modified +7/-1 (8 lines); hunks: -199,12 +199,18 @@ def _ceil_div(dividend: int, divisor: int) -> int:; symbols: _ceil_div
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -25,6 +25,7 @@
+from dataclasses import dataclass
@@ -33,6 +34,7 @@
+from transformers import PretrainedConfig
@@ -53,7 +55,12 @@
+from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
+from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/ordinary.py
@@ -55,8 +55,10 @@
+    DRAFT_SLIDING_ATTENTION,
+    SLIDING_ATTENTION,
@@ -88,6 +90,8 @@ def group_ids(self) -> tuple[str, ...]:
+        if self.draft_window_tokens is not None:
+            return ids + (DRAFT_SLIDING_ATTENTION,) * self.num_draft_layers
@@ -105,6 +109,8 @@ def layer_types(self) -> tuple[str, ...]:
diff -- python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py
@@ -79,14 +79,14 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark.py` modified +228/-0
  - runtime: `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/ordinary.py` modified +38/-5; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/kimi_k3.py` modified +3/-30; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/base.py` modified +29/-0; `python/tokenspeed/runtime/layers/attention/kv_cache/recipes/spec.py` modified +7/-1; `python/tokenspeed/runtime/layers/attention/configs/base.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4303 - feat(moe): add an opt-in SM107 NVFP4 CuTe FC1

- Link: https://github.com/lightseekorg/tokenspeed/pull/4303
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `1dc6f27113d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +1986/-73, 2323 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/muse_spark.py` modified +25/-14 (39 lines); hunks: -26,7 +26,7; -51,7 +51,6; symbols: __init__, _PreparedExpertRouting, routing, MuseSparkMoE, touching `__init__, _PreparedExpertRouting, routing`; `test/runtime/models/test_muse_spark.py` modified +19/-6 (25 lines); hunks: -1783,10 +1783,11 @@ def test_reloaded_gates_refresh_the_cached_coefficients_...; -1799,18 +1800,30 @@ def test_experts_combined_prepares_routing_once_per_toke...; symbols: test_reloaded_gates_refresh_the_cached_coefficients_in_place, test_experts_combined_prepares_routing_once_per_token_count, experts, experts_forward, touching `test_reloaded_gates_refresh_the_cached_coefficients_in_place, test_experts_combined_prepares_routing_once_per_token_count, experts`.
- Code diff details:
  - `python/tokenspeed/runtime/models/muse_spark.py` modified +25/-14 (39 lines); hunks: -26,7 +26,7; -51,7 +51,6; symbols: __init__, _PreparedExpertRouting, routing, MuseSparkMoE
  - `test/runtime/models/test_muse_spark.py` modified +19/-6 (25 lines); hunks: -1783,10 +1783,11 @@ def test_reloaded_gates_refresh_the_cached_coefficients_...; -1799,18 +1800,30 @@ def test_experts_combined_prepares_routing_once_per_toke...; symbols: test_reloaded_gates_refresh_the_cached_coefficients_in_place, test_experts_combined_prepares_routing_once_per_token_count, experts, experts_forward
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -26,7 +26,7 @@
-from typing import TYPE_CHECKING
+from typing import TYPE_CHECKING, Protocol, cast
@@ -51,7 +51,6 @@
-    PreparedNvfp4Routing,
@@ -1754,6 +1753,13 @@ def __init__(
+class _PreparedExpertRouting(Protocol):
diff -- test/runtime/models/test_muse_spark.py
@@ -1783,10 +1783,11 @@ def test_reloaded_gates_refresh_the_cached_coefficients_in_place() -> None:
+@pytest.mark.parametrize("use_generic_prepare", [False, True])
-    monkeypatch: pytest.MonkeyPatch,
+    monkeypatch: pytest.MonkeyPatch, use_generic_prepare: bool
-    """The experts get the prepared routing when it exists; otherwise one is prepared for next time."""
+    """A selected generic hook replaces the native prepare without changing caching."""
@@ -1799,18 +1800,30 @@ def test_experts_combined_prepares_routing_once_per_token_count(
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/muse_spark.py` modified +25/-14
  - tests: `test/runtime/models/test_muse_spark.py` modified +19/-6
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4507 - ci: run the AMD MI350 model performance tests in a perf-test stage

- Link: https://github.com/lightseekorg/tokenspeed/pull/4507
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `90ba7cfb9066`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +105/-30, 325 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ api_version: ci.tokenspeed.io/v1.
- Code diff details:
  - `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1 (2 lines); hunks: -18,7 +18,7 @@ api_version: ci.tokenspeed.io/v1
- Key code excerpts:

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -18,7 +18,7 @@ api_version: ci.tokenspeed.io/v1
-workflow_stage: model-test
+workflow_stage: perf-test
```

- Extracted files (not manually reviewed):
  - tests: `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4519 - fix: preserve batch invariance in speculative sampling

- Link: https://github.com/lightseekorg/tokenspeed/pull/4519
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark_iris.py`; associated commits `17827c10441e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +246/-53, 580 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -284,6 +284,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _muse_owned_qkvg_worker, make_inputs, touching `_muse_owned_qkvg_worker, make_inputs`; `python/tokenspeed/runtime/layers/paged_attention.py` modified +3/-0 (3 lines); hunks: -52,6 +52,7; -65,6 +66,7; symbols: head_norm, touching `head_norm`; `python/tokenspeed/runtime/models/inkling2_mtp.py` modified +1/-0 (1 lines); hunks: -194,6 +194,7 @@ def __init__(; symbols: __init__, touching `__init__`; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/flashinfer_softmax.py` modified +20/-18 (38 lines); hunks: -103,31 +103,33 @@ def softmax(; symbols: softmax, softmax_independent_steps, softmax_batch_invariant, touching `softmax, softmax_independent_steps, softmax_batch_invariant`.
- Code diff details:
  - `test/runtime/models/test_muse_spark_iris.py` modified +1/-0 (1 lines); hunks: -284,6 +284,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):; symbols: _muse_owned_qkvg_worker, make_inputs
  - `python/tokenspeed/runtime/layers/paged_attention.py` modified +3/-0 (3 lines); hunks: -52,6 +52,7; -65,6 +66,7; symbols: head_norm
  - `python/tokenspeed/runtime/models/inkling2_mtp.py` modified +1/-0 (1 lines); hunks: -194,6 +194,7 @@ def __init__(; symbols: __init__
  - `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/flashinfer_softmax.py` modified +20/-18 (38 lines); hunks: -103,31 +103,33 @@ def softmax(; symbols: softmax, softmax_independent_steps, softmax_batch_invariant
  - `tokenspeed-scheduler/csrc/scheduler/capacity_model.cpp` modified +18/-2 (20 lines); hunks: -124,9 +124,15 @@ std::int64_t CapacityModel::copyInReserveBlocks(std::size_t...; -270,11 +276,21 @@ std::int32_t CapacityModel::MaxRequestTokenLimit(const Sch...
- Key code excerpts:

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -284,6 +284,7 @@ def _muse_owned_qkvg_worker(rank, world_size, device):
+        batch_invariant=False,
diff -- python/tokenspeed/runtime/layers/paged_attention.py
@@ -52,6 +52,7 @@
+from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
@@ -65,6 +66,7 @@
+from tokenspeed.runtime.utils.env import global_server_args_dict
@@ -146,6 +148,7 @@ def head_norm(q_norm: HeadRMSNorm, k_norm: HeadRMSNorm) -> HeadNorm:
+        batch_invariant=global_server_args_dict["numerics"] in BITWISE_ENVELOPES,
diff -- python/tokenspeed/runtime/models/inkling2_mtp.py
@@ -194,6 +194,7 @@ def __init__(
+                batch_invariant=False,
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/flashinfer_softmax.py
@@ -103,31 +103,33 @@ def softmax(
-def softmax_independent_steps(
+def softmax_batch_invariant(
-    temperature: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_muse_spark_iris.py` modified +1/-0
  - runtime: `python/tokenspeed/runtime/layers/paged_attention.py` modified +3/-0; `python/tokenspeed/runtime/models/inkling2_mtp.py` modified +1/-0; `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/flashinfer_softmax.py` modified +20/-18; `tokenspeed-scheduler/csrc/scheduler/capacity_model.cpp` modified +18/-2; `python/tokenspeed/runtime/sampling/backends/flashinfer.py` modified +12/-1; `tokenspeed-scheduler/csrc/scheduler/operations/forward.cpp` modified +5/-6
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_muse_spark_iris.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4539 - refactor(kernel): use gl.amd.cdna4.async_copy directly

- Link: https://github.com/lightseekorg/tokenspeed/pull/4539
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py`; associated commits `17fa3c618dab`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +308/-270, 1809 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py` modified +34/-26 (60 lines); hunks: -74,9 +74,7; -218,9 +216,13 @@ def _issue_split(cache, k_buf, v_buf, task, CHAIN: gl.const...; symbols: _issue_split, _attention_task, attention_stage, _full_issue, touching `_issue_split, _attention_task, attention_stage`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +10/-10 (20 lines); hunks: -65,7 +65,7; -317,9 +317,9 @@ def _issue_kv(; symbols: _issue_kv, _issue_chunk, _group_keys, _ring_keys, touching `_issue_kv, _issue_chunk, _group_keys`; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +5/-5 (10 lines); hunks: -94,7 +94,7; -928,15 +928,15 @@ def ex1_prefetch(PLAN: gl.constexpr, task, active, table,...; symbols: ex1_prefetch, ex1_finish, touching `ex1_prefetch, ex1_finish`.
- Code diff details:
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py` modified +34/-26 (60 lines); hunks: -74,9 +74,7; -218,9 +216,13 @@ def _issue_split(cache, k_buf, v_buf, task, CHAIN: gl.const...; symbols: _issue_split, _attention_task, attention_stage, _full_issue
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +10/-10 (20 lines); hunks: -65,7 +65,7; -317,9 +317,9 @@ def _issue_kv(; symbols: _issue_kv, _issue_chunk, _group_keys, _ring_keys
  - `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +5/-5 (10 lines); hunks: -94,7 +94,7; -928,15 +928,15 @@ def ex1_prefetch(PLAN: gl.constexpr, task, active, table,...; symbols: ex1_prefetch, ex1_finish
- Key code excerpts:

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py
@@ -74,9 +74,7 @@
-from tokenspeed_kernel_amd._triton import aggregate
-from tokenspeed_kernel_amd._triton import cdna4_async_copy as async_copy
-from tokenspeed_kernel_amd._triton import gl, gluon, triton
+from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
@@ -218,9 +216,13 @@ def _issue_split(cache, k_buf, v_buf, task, CHAIN: gl.constexpr, plan: gl.conste
-    async_copy.global_load_to_shared(k_buf, cache.k_cache + at_kv, mask=cached[:, None])
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py
@@ -65,7 +65,7 @@
-from tokenspeed_kernel_amd._triton import cdna4_async_copy, gl, gluon, triton
+from tokenspeed_kernel_amd._triton import gl, gluon, triton
@@ -317,9 +317,9 @@ def _issue_kv(
-    cdna4_async_copy.global_load_to_shared(k_ring.index(slot), k_cache + at)
-    cdna4_async_copy.global_load_to_shared(v_ring.index(slot), v_cache + at)
-    cdna4_async_copy.commit_group()
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py
@@ -94,7 +94,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py` modified +34/-26; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +10/-10; `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #4450 - feat(model): serve Amazon Ergo MXFP4, BF16, and DSpark

- Link: https://github.com/lightseekorg/tokenspeed/pull/4450
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/distributed/test_muse_owned_projections.py`; associated commits `d0301812a2ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 48 files, +3244/-181, 4117 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/distributed/test_muse_owned_projections.py` modified +18/-22 (40 lines); hunks: -20,18 +20,17; -75,7 +74,7 @@ def _project(x, weight):; symbols: _project, _run_worker, expected, _worker, touching `_project, _run_worker, expected`; `python/tokenspeed/runtime/models/ergo.py` added +518/-0 (518 lines); hunks: -0,0 +1,518; symbols: ErgoRMSNorm, __init__, forward, ErgoResidualGate, touching `ErgoRMSNorm, __init__, forward`; `python/tokenspeed/runtime/models/ergo_moe.py` added +236/-0 (236 lines); hunks: -0,0 +1,236; symbols: _load_gate, ErgoExpertNorm, __init__, ErgoRoutedExperts, touching `_load_gate, ErgoExpertNorm, __init__`; `python/tokenspeed/runtime/configs/ergo_config.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: ErgoConfig, __init__, sliding_window, layer_types, touching `ErgoConfig, __init__, sliding_window`.
- Code diff details:
  - `test/runtime/distributed/test_muse_owned_projections.py` modified +18/-22 (40 lines); hunks: -20,18 +20,17; -75,7 +74,7 @@ def _project(x, weight):; symbols: _project, _run_worker, expected, _worker
  - `python/tokenspeed/runtime/models/ergo.py` added +518/-0 (518 lines); hunks: -0,0 +1,518; symbols: ErgoRMSNorm, __init__, forward, ErgoResidualGate
  - `python/tokenspeed/runtime/models/ergo_moe.py` added +236/-0 (236 lines); hunks: -0,0 +1,236; symbols: _load_gate, ErgoExpertNorm, __init__, ErgoRoutedExperts
  - `python/tokenspeed/runtime/configs/ergo_config.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: ErgoConfig, __init__, sliding_window, layer_types
  - `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +25/-34 (59 lines); hunks: -121,13 +121,10 @@ def __init__(self, config: AttnConfig, spec: MHAConfig, *,...; -274,26 +271,22 @@ def _uniform_cu_seqlens(self, bs: int, stride: int) -> tor...; symbols: __init__, _uniform_cu_seqlens, block_decode_expansion, _decode_views
- Key code excerpts:

```diff
diff -- test/runtime/distributed/test_muse_owned_projections.py
@@ -20,18 +20,17 @@
-Workers record rank/PID/phase logs and Python stack snapshots every five minutes.
-Failures retain these under .ci-artifacts for the existing upload. The suite
-timeout is unchanged. Like serving, workers bind the NCCL group to their CUDA
-device during initialization, before preparing symmetric-memory buffers.
+Workers use a fresh, node-local rendezvous file and record rank/PID/phase logs
+and Python stack snapshots every five minutes. Failures retain the logs under
diff -- python/tokenspeed/runtime/models/ergo.py
@@ -0,0 +1,518 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/ergo_moe.py
@@ -0,0 +1,236 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/distributed/test_muse_owned_projections.py` modified +18/-22
  - runtime: `python/tokenspeed/runtime/models/ergo.py` added +518/-0; `python/tokenspeed/runtime/models/ergo_moe.py` added +236/-0; `python/tokenspeed/runtime/configs/ergo_config.py` added +82/-0; `python/tokenspeed/runtime/layers/attention/backends/paged/trtllm.py` modified +25/-34; `python/tokenspeed/runtime/grammar/reasoning_structural_tag.py` modified +25/-18; `python/tokenspeed/runtime/models/dflash.py` modified +29/-9
- Risk and verification: The selected diff files include tests in `test/runtime/distributed/test_muse_owned_projections.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4556 - ci(amd): run the 8-GPU evals and perf gates on the MI355X 8-GPU pool

- Link: https://github.com/lightseekorg/tokenspeed/pull/4556
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`, `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `b227ca5cb80e`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +22/-20, 161 patch lines available.

- `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +6/-7 (13 lines); hunks: -1,18 +1,17; -30,7 +29,7 @@ model_sources:
- `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -13,7 +13,7 @@ model_sources:
- `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -6,7 +6,7 @@ triggers:

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -1,18 +1,17 @@
-# EP1) of an MI35x 8-GPU runner, which already serves this checkpoint for its
-# AIME26 eval.
+# EP1) of an MI355X 8-GPU runner.
-# either falls below --min-accuracy, and perf_reference (set from this
-# runner's runs) gates each run's decode rate. A one-request run whose decode
-# steps leave the monokernels falls below it; at two requests it catches gross
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -13,7 +13,7 @@ model_sources:
-    - amd-mi35x-8gpu-test
+    - amd-mi355-8gpu
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -6,7 +6,7 @@ triggers:
-    - amd-mi35x-8gpu-test
+    - amd-mi355-8gpu
```

### PR #4595 - ci(amd): run AMD performance jobs on MI355X and 8-GPU evals on MI350X

- Link: https://github.com/lightseekorg/tokenspeed/pull/4595
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`; associated commits `f1a8c6c3e561`
- Generated inventory (not a manual audit): GitHub files API, 9 files, +9/-12, 84 patch lines available.

- `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -13,7 +13,7 @@ model_sources:
- `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -6,7 +6,7 @@ triggers:

```diff
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -13,7 +13,7 @@ model_sources:
-    - amd-mi355-8gpu
+    - amd-mi35x-8gpu-test
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -6,7 +6,7 @@ triggers:
-    - amd-mi355-8gpu
+    - amd-mi35x-8gpu-test
```

### PR #4597 - perf(amd): iris row copies issue every peer load before the first store

- Link: https://github.com/lightseekorg/tokenspeed/pull/4597
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `8ea4a098e0ff`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +105/-6, 154 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +76/-0 (76 lines); hunks: -1214,6 +1214,82 @@ def test_routed_pull_stores_reach_l2_before_release():; symbols: test_routed_pull_stores_reach_l2_before_release, _row_copy_kernels, test_row_copies_issue_every_peer_load_before_a_store, test_route_sum_gather_lamport_polling_codegen
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +12/-3 (15 lines); hunks: -435,13 +435,22 @@ def iris_pull_allgather_rows(; symbols: iris_pull_allgather_rows
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` modified +10/-2 (12 lines); hunks: -154,12 +154,20 @@ def iris_pull_allgather_moe_inputs(; symbols: iris_pull_allgather_moe_inputs
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_to_all.py` modified +7/-1 (8 lines); hunks: -85,6 +85,8 @@ def iris_a2a_transpose_qkvg(; -103,7 +105,11 @@ def iris_a2a_transpose_qkvg(; symbols: iris_a2a_transpose_qkvg

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1214,6 +1214,82 @@ def test_routed_pull_stores_reach_l2_before_release():
+def _row_copy_kernels(world_size):
+    """Yield each row-copy kernel with its signature types and launch constexprs
+    for world_size."""
+    from tokenspeed_kernel.ops.communication._iris.all_gather import (
+        iris_pull_allgather_rows,
+    )
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py
@@ -435,13 +435,22 @@ def iris_pull_allgather_rows(
+        # Issue every peer load before the first store: the stores may alias the
+        # loads, so a load-store pair per peer would serialize the WORLD_SIZE
+        # remote reads.
+        loaded = ()
-            values = gl.amd.cdna4.buffer_load(
-                peers[(RANK + step) % WORLD_SIZE], offsets, mask, 0, cache=".cg"
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py
@@ -154,12 +154,20 @@ def iris_pull_allgather_moe_inputs(
```

### PR #4598 - perf(amd): iris two-shot pull all-reduce gathers every peer before storing

- Link: https://github.com/lightseekorg/tokenspeed/pull/4598
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `a7fc15a57fb0`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +62/-3, 82 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +51/-0 (51 lines); hunks: -1290,6 +1290,57 @@ def test_row_copies_issue_every_peer_load_before_a_store(...; symbols: test_row_copies_issue_every_peer_load_before_a_store, test_pull_twoshot_gather_issues_every_peer_load_before_a_store, test_route_sum_gather_lamport_polling_codegen
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_reduce.py` modified +11/-3 (14 lines); hunks: -3430,12 +3430,20 @@ def iris_pull_twoshot_allreduce(; symbols: iris_pull_twoshot_allreduce

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1290,6 +1290,57 @@ def test_row_copies_issue_every_peer_load_before_a_store(world_size):
+@pytest.mark.parametrize("world_size", [4, 8])
+def test_pull_twoshot_gather_issues_every_peer_load_before_a_store(world_size):
+    """The two-shot pull reads every peer's reduced partition before storing.
+    Its gather copies each peer's partition to the output. The compiler must
+    assume a store may alias a later peer's buffer, so a load-store pair per
+    peer waits for every remote read in turn. Each run of buffer loads that a
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_reduce.py
@@ -3430,12 +3430,20 @@ def iris_pull_twoshot_allreduce(
+        # Issue every peer load before the first store: the stores may alias the
+        # loads, so a load-store pair per peer would serialize the remote reads.
+        loaded = ()
+        for step in gl.static_range(WORLD_SIZE):
+            loaded += (
+                gl.amd.cdna4.buffer_load(
```

### PR #4578 - perf(dsv41): fuse the gfx950 decode MoE preparation, shared expert and wo_a launches

- Link: https://github.com/lightseekorg/tokenspeed/pull/4578
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `384479fb427f`
- Generated inventory (not a manual audit): GitHub files API, 19 files, +1171/-43, 1934 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -3529,6 +3529,7 @@ def sorted_routes(rows):; symbols: sorted_routes
- `python/tokenspeed/runtime/models/deepseek_v41_moe.py` modified +90/-6 (96 lines); hunks: -25,7 +25,7; -42,6 +42,8; symbols: forward, _is_group32_fp8_projection, _deepseek_v4_routed_expert_quant_config, _forward_shared_experts
- `python/tokenspeed/runtime/models/deepseek_v41.py` modified +52/-2 (54 lines); hunks: -1342,6 +1342,20 @@ def prepare_v41_all_reduce_buffers(; -4279,6 +4293,12 @@ def forward(; symbols: prepare_v41_all_reduce_buffers, _v41_shared_takes_fp8, _v41_hc_input_fp8, forward
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py` modified +218/-14 (232 lines); hunks: -282,6 +282,18 @@ def _mma_tile(; -313,6 +325,14 @@ def gluon_mm_mxfp8_decode_gfx950(; symbols: _mma_tile, _swiglu_weight_rows, gluon_mm_mxfp8_decode_gfx950
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/quantize.py` modified +231/-0 (231 lines); hunks: -351,6 +351,237 @@ def _mxfp4_quantize_cdna4_scale_tiled_kernel(; symbols: _mxfp4_quantize_cdna4_scale_tiled_kernel, _sorted_scale_launch_metadata, _mxfp4_quantize_sorted_scale_kernel, quantize_mxfp4_sorted_scale
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/moe_sorting.py` modified +86/-15 (101 lines); hunks: -65,6 +65,8; -319,6 +321,7 @@ def _moe_sorting_stage4_kernel(; symbols: _small_sort_launch_metadata, _moe_sorting_stage4_kernel
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/fused/moe.py` modified +89/-4 (93 lines); hunks: -56,6 +56,7; -105,6 +106,9; symbols: gluon_mxfp4_fp8_precomputed_situ, _package_prefill_reduces, _package_fused_scale_routes, _package_single_chunk_sort
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py` modified +62/-0 (62 lines); hunks: -219,9 +219,18; -804,6 +813,59 @@ def gluon_grouped_bf16_projection_fp8_gfx950(; symbols: gluon_grouped_bf16_projection_fp8_gfx950, gluon_mm_mxfp8_decode_swiglu_gfx950, _gemv_a16w16_filter

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -3529,6 +3529,7 @@ def sorted_routes(rows):
+            single_chunk=False,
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
```

### PR #4601 - refactor(models): run the Qwen3.5 and Qwen3-Omni backbones on the base loop

- Link: https://github.com/lightseekorg/tokenspeed/pull/4601
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `920e6af6a177`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +105/-254, 657 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark.py` modified +8/-6 (14 lines); hunks: -3315,12 +3315,6 @@ def __init__(; -3332,6 +3326,14 @@ def __init__(; symbols: __init__, resolve_norm, resolve_layers

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -3315,12 +3315,6 @@ def __init__(
-        self.norm = MuseSparkRMSNorm(
-            hidden_size=config.hidden_size,
-            eps=config.rms_norm_eps,
-            has_weight=True,
-            weight_offset=OUTPUT_GAIN_OFFSET,
-        )
```

### PR #4651 - fix(muse): gather the final draft capture by the last layer's layout

- Link: https://github.com/lightseekorg/tokenspeed/pull/4651
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`; associated commits `b552d3c37733`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +55/-22, 135 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark.py` modified +11/-7 (18 lines); hunks: -3570,16 +3570,20 @@ def _capture(; symbols: _capture
- `test/runtime/models/test_muse_spark.py` modified +2/-0 (2 lines); hunks: -557,6 +557,8 @@ def __init__(self, value: float) -> None:; symbols: __init__, forward

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -3570,16 +3570,20 @@ def _capture(
-            # The final capture (index num_layers + 1) gathers like the last layer's.
-            layer = self.layers[min(layer_index, len(self.layers) - 1)]
+            if layer_index < len(self.layers):
+                comm = self.layers[layer_index].comm_manager
+                scattered = comm.needs_pre_attn_all_gather()
+                gather = comm.gather_residual
diff -- test/runtime/models/test_muse_spark.py
@@ -557,6 +557,8 @@ def __init__(self, value: float) -> None:
+            gather_final_residual=lambda rows, ctx: rows,
+            needs_final_all_gather=lambda: False,
```

### PR #4687 - ci(amd): run the MI350 perf tests in model-test again

- Link: https://github.com/lightseekorg/tokenspeed/pull/4687
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml`; associated commits `7a45f86b5232`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +30/-105, 325 patch lines available.

- `test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml` modified +1/-1 (2 lines); hunks: -17,7 +17,7 @@ api_version: ci.tokenspeed.io/v1

```diff
diff -- test/ci/perf/muse-spark-mxfp4-monokernel-gsm8k-single-request-mi35x.yaml
@@ -17,7 +17,7 @@ api_version: ci.tokenspeed.io/v1
-workflow_stage: perf-test
+workflow_stage: model-test
```

### PR #4676 - perf(dsv41): overlap the MoE shared expert with routing under HIP graphs

- Link: https://github.com/lightseekorg/tokenspeed/pull/4676
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `bb3cf34aa8e4`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +105/-52, 506 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark.py` modified +6/-2 (8 lines); hunks: -2531,7 +2531,9 @@ def forward(; -2767,7 +2769,9 @@ def forward_rank_local(; symbols: forward, forward_rank_local

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2531,7 +2531,9 @@ def forward(
-                enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
+                enable=get_is_cuda_graph_phase(),
+                overlap=get_is_capture_mode(),
+                hip_graph=False,
@@ -2767,7 +2769,9 @@ def forward_rank_local(
-                enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
```

### PR #4706 - Revert "perf(dsv41): overlap the MoE shared expert with routing under HIP graphs"

- Link: https://github.com/lightseekorg/tokenspeed/pull/4706
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `28f7fd59add6`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +52/-105, 506 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-6 (8 lines); hunks: -2531,9 +2531,7 @@ def forward(; -2769,9 +2767,7 @@ def forward_rank_local(; symbols: forward, forward_rank_local

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2531,9 +2531,7 @@ def forward(
-                enable=get_is_cuda_graph_phase(),
-                overlap=get_is_capture_mode(),
-                hip_graph=False,
+                enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
@@ -2769,9 +2767,7 @@ def forward_rank_local(
-                enable=get_is_cuda_graph_phase(),
```

### PR #4736 - perf(amd): sliding decode split merge without a per-split L2 write-back

- Link: https://github.com/lightseekorg/tokenspeed/pull/4736
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py`; associated commits `317334aca87b`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +57/-42, 207 patch lines available.

- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py` modified +1/-1 (2 lines); hunks: -986,7 +986,7 @@ def muse_attntail_attention(; symbols: muse_attntail_attention

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/attntail.py
@@ -986,7 +986,7 @@ def muse_attntail_attention(
-    program.store_split(acc, l_i, m_i)
+    program.store_split(acc, l_i, m_i, CACHE=".wt")
```

### PR #4794 - build(deps): pin tokenspeed-smg 1.18.0.post20261217 and matching gRPC packages

- Link: https://github.com/lightseekorg/tokenspeed/pull/4794
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `18fe1573f3dd`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +105/-49, 299 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +1/-1 (2 lines); hunks: -56,7 +56,7 @@ The gateway loads the checkpoint's `chat_template.jinja`; pass
- `python/tokenspeed/runtime/grammar/reasoning_structural_tag.py` modified +3/-3 (6 lines); hunks: -64,9 +64,9
- `python/tokenspeed/cli/serve_smg.py` modified +56/-19 (75 lines); hunks: -39,8 +39,8; -187,18 +187,11 @@ def _gateway_args_with_default_port(gateway_args: list[str...; symbols: _gateway_args_with_default_port, _gateway_args_with_default_reasoning_parser, _smg_parser_args
- `python/pyproject.toml` modified +3/-3 (6 lines); hunks: -76,9 +76,9 @@ dependencies = [

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -56,7 +56,7 @@ The gateway loads the checkpoint's `chat_template.jinja`; pass
-with its Symphony parser, which `ts serve` selects with `--parser symphony`.
+with the `muse_spark` Symphony format selected by `ts serve`.
diff -- python/tokenspeed/runtime/grammar/reasoning_structural_tag.py
@@ -64,9 +64,9 @@
-# smg reasoning_parser name → xgrammar builtin model template. Keys
-# must match ``smg::get_available_reasoning_parsers()`` exactly. Unmapped
-# parsers fall through to the unwrapped json_schema constraint.
+# Engine reasoning_parser name → xgrammar builtin model template. ts serve
+# translates these names only for the gateway. Unmapped parsers fall through
+# to the unwrapped json_schema constraint.
diff -- python/tokenspeed/cli/serve_smg.py
@@ -39,8 +39,8 @@
-get the gateway's Symphony parser (``--parser symphony``) and the engine's xgrammar
-backend (``--grammar-backend xgrammar``), so forced tool calls and JSON answers
+get the engine's xgrammar backend (``--grammar-backend xgrammar``), so
+forced tool calls and JSON answers
```

### PR #4816 - refactor(amd): drop Iris waits that release atomics now cover

- Link: https://github.com/lightseekorg/tokenspeed/pull/4816
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `065db8e47d3a`
- Generated inventory (not a manual audit): GitHub files API, 7 files, +77/-54, 293 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +6/-11 (17 lines); hunks: -1167,14 +1167,13 @@ def test_routed_lamport_polling_codegen(rank):; -1202,7 +1201,6 @@ def test_routed_pull_stores_reach_l2_before_release():; symbols: test_routed_lamport_polling_codegen, test_routed_pull_stores_reach_l2_before_release, run, _muse_decode_step_lamport_worker
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py` modified +2/-6 (8 lines); hunks: -56,7 +56,6 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; -100,14 +99,11 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(; symbols: iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +0/-2 (2 lines); hunks: -2450,7 +2450,6 @@ def all_reduce_routed_rmsnorm_sum(; -2951,7 +2950,6 @@ def all_gather_rmsnorm_mxfp4_quant(; symbols: all_reduce_routed_rmsnorm_sum, all_gather_rmsnorm_mxfp4_quant

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -1167,14 +1167,13 @@ def test_routed_lamport_polling_codegen(rank):
-    All eight subgroups store the token sum into the symmetric input, and the
-    release run by one thread waits only for its own subgroup's stores.
-    Compile without launching and check that, on every path, each subgroup
-    runs s_waitcnt vmcnt(0) before the barrier preceding the release. The
-    later completion release only reports returned peer reads, so it needs
-    just a barrier after them.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/routed_moe.py
@@ -56,7 +56,6 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(
-    WAIT_STORES: gl.constexpr,
@@ -100,14 +99,11 @@ def iris_fused_pull_oneshot_allreduce_routed_rmsnorm_sum(
-    # The barrier the compiler inserts before the one-thread release does not
-    # wait for memory, and the releasing thread's buffer_wbl2 and s_waitcnt
-    # vmcnt(0) cover only its own subgroup's stores. So each subgroup first
-    # waits until its stores reach L2 (s_waitcnt vmcnt(0) on gfx950).
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py
@@ -2450,7 +2450,6 @@ def all_reduce_routed_rmsnorm_sum(
```

### PR #4825 - docs(recipes): follow the InferenceX recipes for MI355X launch commands

- Link: https://github.com/lightseekorg/tokenspeed/pull/4825
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `edb85f2e2b83`
- Generated inventory (not a manual audit): GitHub files API, 11 files, +1028/-404, 1775 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +59/-35 (94 lines); hunks: -2,7 +2,7; -19,16 +19,16 @@ Before you start, complete the following prerequisites:

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -2,7 +2,7 @@
-with MXFP4 on eight AMD MI355X GPUs or NVFP4 on four NVIDIA B300 GPUs, and
+with MXFP4 on four or eight AMD MI355X GPUs or NVFP4 on four NVIDIA B300 GPUs, and
@@ -19,16 +19,16 @@ Before you start, complete the following prerequisites:
-  - Eight MI355X GPUs (gfx950), the
+  - Four or eight MI355X GPUs (gfx950), the
-Select your hardware. On MI355X, also select the concurrency of your agentic
```

### PR #4829 - docs(recipes): state shared builder and MI355X guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4829
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `f9ac72de89a3`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +168/-444, 1022 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +18/-38 (56 lines); hunks: -10,7 +10,7 @@ tune the serving configuration for your workload.; -28,17 +28,10 @@ Before you start, complete the following prerequisites:

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -10,7 +10,7 @@ tune the serving configuration for your workload.
-  `ts` command is available. Install `curl` for the verification steps.
+  `ts` command is available.
@@ -28,17 +28,10 @@ Before you start, complete the following prerequisites:
-of your agentic workload. The builder prints the launch command and the request that verifies the
-server. Hardware without a command for this model is unavailable.
+of your agentic workload.
```

### PR #4685 - ci(amd): move MI350X tasks to amd-mi350- gpu labels

- Link: https://github.com/lightseekorg/tokenspeed/pull/4685
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml`, `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml`; associated commits `43566bab12bf`
- Generated inventory (not a manual audit): GitHub files API, 24 files, +62/-47, 414 patch lines available.

- `test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -6,7 +6,7 @@ triggers:
- `test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -13,7 +13,7 @@ model_sources:
- `test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml` modified +1/-1 (2 lines); hunks: -6,7 +6,7 @@ triggers:

```diff
diff -- test/ci/eval/muse-spark-mxfp4-tp4ep4-evalscope-aime26-amd.yaml
@@ -6,7 +6,7 @@ triggers:
-    - amd-mi35x-4gpu-test
+    - amd-mi350-4gpu
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep1-evalscope-aime26-amd.yaml
@@ -13,7 +13,7 @@ model_sources:
-    - amd-mi35x-8gpu-test
+    - amd-mi350-8gpu
diff -- test/ci/eval/muse-spark-mxfp4-tp8ep8-evalscope-aime26-amd.yaml
@@ -6,7 +6,7 @@ triggers:
-    - amd-mi35x-8gpu-test
+    - amd-mi350-8gpu
```

### PR #4846 - docs(recipes): restructure the model recipes and state shared guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4846
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `6960df73ab3f`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1340/-1829, 3770 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +99/-142 (241 lines); hunks: -1,116 +1,91; -121,44 +96,26 @@ following table:

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -1,116 +1,91 @@
-<a id="muse-spark-open"></a>
-Serve [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
-with MXFP4 on four or eight AMD MI355X GPUs or NVFP4 on four NVIDIA B300 GPUs, and
-tune the serving configuration for your workload.
-## Prerequisites
-Before you start, complete the following prerequisites:
```

### PR #4735 - perf(muse-spark): owned decode collectives skip their exit waits

- Link: https://github.com/lightseekorg/tokenspeed/pull/4735
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_iris.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` and 6 files; associated commits `0e5e801aee99`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +1452/-154, 2507 patch lines available.

- `test/runtime/models/test_muse_spark_iris.py` modified +153/-20 (173 lines); hunks: -440,11 +440,17 @@ def run(item):; -595,7 +601,9 @@ def sequence():; symbols: run, sequence
- `python/tokenspeed/runtime/models/muse_spark.py` modified +138/-17 (155 lines); hunks: -1637,6 +1637,60 @@ def _collective_payload(forward_mode: ForwardMode) -> str:; -1961,11 +2015,13 @@ def _reduce_expert_routes(; symbols: _collective_payload, _owned_exit_wait, _warm_exit_free_boundaries, PreparedFP32RouterGEMV
- `test/runtime/models/test_muse_spark.py` modified +11/-2 (13 lines); hunks: -752,15 +752,22 @@ class _TwoRankGather:; -849,6 +856,7 @@ def test_muse_spark_moe_matches_torch_reference(bf16_default...; symbols: _TwoRankGather, all_gather_owned_rows, all_gather_owned_stream_bf16, test_owned_row_taps_gather_full_rows
- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +482/-27 (509 lines); hunks: -964,8 +964,10 @@ def update(item, step):; -977,17 +979,19 @@ def one(item):; symbols: update, one, _row_copy_kernels, _muse_moetail_reference
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/__init__.py` modified +442/-50 (492 lines); hunks: -171,6 +171,52 @@ class MuseIrisState:; -591,6 +637,11 @@ def __init__(; symbols: MuseIrisState, __init__, reduce, reduce_outputs
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/all_gather.py` modified +19/-14 (33 lines); hunks: -412,6 +412,7 @@ def iris_pull_allgather_rows(; -421,8 +422,11 @@ def iris_pull_allgather_rows(; symbols: iris_pull_allgather_rows
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/muse_spark/all_gather.py` modified +16/-12 (28 lines); hunks: -120,6 +120,7 @@ def iris_pull_allgather_moe_inputs(; -130,7 +131,9 @@ def iris_pull_allgather_moe_inputs(; symbols: iris_pull_allgather_moe_inputs

```diff
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -440,11 +440,17 @@ def run(item):
-            normalized = state.all_gather_owned_rows(local, full.shape[0], True)
+            normalized = state.all_gather_owned_rows(
+                local, full.shape[0], True, exit_wait=True
+            )
-        reduced = state.reduce_scatter_owned_rows(poison, payload="bf16")
-        gathered = state.all_gather_owned_rows(reduced, full.shape[0], True)
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -1637,6 +1637,60 @@ def _collective_payload(forward_mode: ForwardMode) -> str:
+def _owned_exit_wait(
+    owned_global_rows: int, iris: MuseIrisState, forward_mode: ForwardMode
+) -> bool:
+    """Whether a layer's owned-row collectives wait at exit for peers' reads.
+    Decode (and verify) layers below the QKVG all-to-all's rows launch them
+    in the order "Owned-row exit waits" (MuseIrisState) covers, so they skip
diff -- test/runtime/models/test_muse_spark.py
@@ -752,15 +752,22 @@ class _TwoRankGather:
```

### PR #4871 - docs: align page titles and headings

- Link: https://github.com/lightseekorg/tokenspeed/pull/4871
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `982a635a2885`
- Generated inventory (not a manual audit): GitHub files API, 38 files, +68/-46, 460 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +1/-1 (2 lines); hunks: -8,7 +8,7 @@ GPUs.

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -8,7 +8,7 @@ GPUs.
-  [Getting started](../guides/getting-started.md).
+  [Get started with TokenSpeed](../guides/getting-started.md).
```

### PR #4807 - fix(sampling): preserve draft distributions across PD and unify chain rejection sampling

- Link: https://github.com/lightseekorg/tokenspeed/pull/4807
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/muse-spark-open.md`; associated commits `ad80e0c59ddc`
- Generated inventory (not a manual audit): GitHub files API, 179 files, +6355/-5841, 19412 patch lines available.

- `docs/recipes/muse-spark-open.md` modified +2/-3 (5 lines); hunks: -68,9 +68,8 @@ from the
- `python/tokenspeed/runtime/execution/model_executor.py` modified +124/-74 (198 lines); hunks: -163,6 +163,7; -490,11 +491,6 @@ class ModelExecutorConfig:; symbols: ModelExecutorConfig, from_server_args, __init__, _finish_decode_verify
- `python/tokenspeed/runtime/layers/attention/backends/paged/mha.py` modified +10/-14 (24 lines); hunks: -62,7 +62,7; -174,22 +174,18 @@ def resolve_kernel_page_size(; symbols: resolve_kernel_page_size, __init__
- `python/tokenspeed/runtime/layers/logits_processor.py` modified +19/-1 (20 lines); hunks: -514,7 +514,7 @@ def require_full_vocab_logits(self) -> None:; -1647,6 +1647,13 @@ def _finish_logits(; symbols: require_full_vocab_logits, _finish_logits
- `python/tokenspeed/runtime/models/dflash.py` modified +5/-8 (13 lines); hunks: -78,7 +78,7; -166,7 +166,7 @@ def __init__(; symbols: __init__, forward, _require_batch_invariant_draft
- `python/tokenspeed/runtime/layers/attention/backends/base.py` modified +6/-4 (10 lines); hunks: -232,6 +232,11 @@ def child_backends(self) -> tuple[CachePoolBinding, ...]:; -590,10 +595,7 @@ def stores_in_forward_state_checkpoints(self) -> bool:; symbols: child_backends, mask_draft_write_locations, replay_retirement_enabled, stores_in_forward_state_checkpoints
- `python/tokenspeed/runtime/layers/attention/backends/paged/router.py` modified +5/-1 (6 lines); hunks: -1017,6 +1017,10 @@ def publish_draft_step_locations(; -1238,7 +1242,7 @@ def supports_layer_window_sink(self) -> bool:; symbols: publish_draft_step_locations, mask_draft_write_locations, advance_draft_forward_metadata, supports_layer_window_sink
- `python/tokenspeed/runtime/layers/attention/backends/paged/base.py` modified +1/-4 (5 lines); hunks: -110,10 +110,7 @@ class PagedAttentionBackend(CachePoolBinding, ABC):; symbols: PagedAttentionBackend

```diff
diff -- docs/recipes/muse-spark-open.md
@@ -68,9 +68,8 @@ from the
-- The draft proposes seven tokens per step, and
-  `--enable-speculative-sampling` verifies them by rejection sampling, so
-  sampled requests keep the target model's output distribution.
+- The draft proposes seven tokens per step. Rejection sampling uses the recorded
+  proposal probabilities to preserve the target model's output distribution.
diff -- python/tokenspeed/runtime/execution/model_executor.py
@@ -163,6 +163,7 @@
+    DRAFT_REJECT_THRESHOLD,
@@ -490,11 +491,6 @@ class ModelExecutorConfig:
-    # Draft-prob rejection sampling: the drafter records its per-step
-    # proposal distributions in RuntimeStates.draft_probs and verify accepts
-    # with coin * q(x) < p(x) (see --enable-speculative-sampling). Selects
-    # the verify rule, so it is explicit.
diff -- python/tokenspeed/runtime/layers/attention/backends/paged/mha.py
@@ -62,7 +62,7 @@
-from tokenspeed.runtime.utils.env import global_server_args_dict
```

### PR #4896 - test(amd): trim excessive kernel test combinations to cut CI time

- Link: https://github.com/lightseekorg/tokenspeed/pull/4896
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py`; associated commits `50eecfdf3785`
- Generated inventory (not a manual audit): GitHub files API, 35 files, +807/-361, 1935 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +7/-2 (9 lines); hunks: -1575,8 +1575,13 @@ def test_graph_replays_match_eager_launches():; symbols: test_graph_replays_match_eager_launches, test_both_kinds_of_layer_lay_the_scratch_out_alike

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py
@@ -1575,8 +1575,13 @@ def test_graph_replays_match_eager_launches():
-@pytest.mark.parametrize("variants", _VARIANTS)
-@pytest.mark.parametrize("check_parity", [False, True])
+@pytest.mark.parametrize(
+    "variants, check_parity",
+    # The parity check appends one region to both kinds' regions, whatever
+    # their stages: one variant runs with it.
```

### PR #4923 - refactor(amd): drop dead code from the AMD kernels

- Link: https://github.com/lightseekorg/tokenspeed/pull/4923
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_head.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_mlp.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` and 7 files; associated commits `1e47d636bb8b`
- Generated inventory (not a manual audit): GitHub files API, 69 files, +99/-543, 2354 patch lines available.

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py` modified +0/-16 (16 lines); hunks: -688,22 +688,6 @@ def launch_gluon_deepseek_v41_ffn_gfx950(; symbols: launch_gluon_deepseek_v41_ffn_gfx950
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_mlp.py` modified +2/-4 (6 lines); hunks: -378,9 +378,7 @@ def _sum_norm(; -467,7 +465,7 @@ def proj_task(; symbols: _sum_norm, proj_issue, proj_task
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +2/-3 (5 lines); hunks: -340,7 +340,7 @@ def slot_table_stage(mb, STAGE: gl.constexpr):; -802,7 +802,7 @@ def ex1_poll_routes(mb, task, task2, active, STAGE: gl.const...; symbols: slot_table_stage, _table_layout, ex1_poll_routes, ex2_finish
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_head.py` modified +1/-1 (2 lines); hunks: -335,7 +335,7 @@ def hproj_stage(mb, task, x, w):; symbols: hproj_stage
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_layer.py` modified +1/-1 (2 lines); hunks: -517,7 +517,7 @@ def gluon_muse_spark_draft_layer_gfx950(; symbols: gluon_muse_spark_draft_layer_gfx950
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_mlp_gfx950.py` modified +1/-1 (2 lines); hunks: -178,7 +178,7 @@ def draft_mlp_kernel(; symbols: draft_mlp_kernel
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +0/-1 (1 lines); hunks: -619,7 +619,6 @@ def gluon_muse_spark_layer_gfx950(; symbols: gluon_muse_spark_layer_gfx950
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_experts_gfx950.py` modified +0/-1 (1 lines); hunks: -137,7 +137,6 @@ def experts_kernel(; symbols: experts_kernel

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/layer.py
@@ -688,22 +688,6 @@ def launch_gluon_deepseek_v41_ffn_gfx950(
-FRONT_ORDER = (
-    "qkv",
-    "qn",
-    "kv",
-    "iqw",
-    "cpj",
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_mlp.py
@@ -378,9 +378,7 @@ def _sum_norm(
-def proj_issue(
-    task, w, N: gl.constexpr, K: gl.constexpr, NR: gl.constexpr, KS: gl.constexpr
-):
+def proj_issue(task, w, K: gl.constexpr, NR: gl.constexpr, KS: gl.constexpr):
@@ -467,7 +465,7 @@ def proj_task(
-    tiles = proj_issue(task, w, N, K, NR, KS)
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py
@@ -340,7 +340,7 @@ def slot_table_stage(mb, STAGE: gl.constexpr):
```

### PR #4924 - docs(kernel): improve readability and consistency

- Link: https://github.com/lightseekorg/tokenspeed/pull/4924
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/README.md`, `tokenspeed-kernel/benchmarks/amd/gfx950/muse_spark/monokernel/README.md`, `tokenspeed-kernel/python/tokenspeed_kernel/ops/model/muse_spark/monokernel/README.md`; associated commits `c91df9fe98d2`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +639/-569, 3125 patch lines available.

- `tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/msa/cute/README.md` modified +76/-69 (145 lines); hunks: -1,15 +1,13; -23,12 +21,12 @@ For production sparse attention, the recommended flow is to...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/conv/README.md` modified +78/-53 (131 lines); hunks: -1,55 +1,80
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/README.md` modified +35/-44 (79 lines); hunks: -1,6 +1,7; -140,7 +141,7 @@ The mask and the one-replica counts are shared across the la...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/ple/README.md` modified +41/-37 (78 lines); hunks: -1,56 +1,60
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/README.md` modified +38/-31 (69 lines); hunks: -46,8 +46,8 @@ Short batches and packed workspaces over; -97,7 +97,7 @@ KVP. Explicit solution pins and kernel plans are preserved; use
- `tokenspeed-kernel/README.md` modified +31/-30 (61 lines); hunks: -1,15 +1,14; -43,7 +42,7 @@ from tokenspeed_kernel.selection import select_kernel, kernel_...
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/README.md` modified +31/-27 (58 lines); hunks: -19,20 +19,20 @@ honors the process PDL setting.; -44,7 +44,7 @@ the first samples above those cutovers remain C=32 and C=8.
- `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/qsa/README.md` modified +22/-20 (42 lines); hunks: -13,7 +13,8 @@ load failure, or missing `dsv4_persistent_topk` export. Explic...; -67,7 +68,7 @@ logical-ID boundary retain their synchronization contracts.

```diff
diff -- tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/msa/cute/README.md
@@ -1,15 +1,13 @@
-# MiniMax Sparse Attention (MSA) — CuTe-DSL kernel
+# MiniMax Sparse Attention (MSA) — CuTe DSL kernel
-This is the **CuTe-DSL** implementation of MSA, shipped inside the
-`fmha_sm100` Python package. For the package overview, install steps, and
-the dense csrc JIT path, see the
-[top-level README](../../../../README.md).
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/conv/README.md
@@ -1,55 +1,80 @@
-`inkling_ring_sconv` uses the same raw-input ring and checkpoint fields for static and dynamic weights.
-Prefill reads pre-chunk values from the input checkpoint.
-Decode and verification read pre-chunk values from the ring.
-The output multiplier never changes stored raw inputs.
-Callers explicitly supply `dynamic_weights` and `output_scale`.
-Static callers pass `None` and their selected scale.
diff -- tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/README.md
@@ -1,6 +1,7 @@
```

### PR #4931 - docs(amd): improve readability and consistency

- Link: https://github.com/lightseekorg/tokenspeed/pull/4931
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/README.md`; associated commits `aa3f0acde5f8`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +327/-259, 1050 patch lines available.

- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md` modified +131/-113 (244 lines); hunks: -1,103 +1,118; -485,9 +500,10 @@ the router's split-K GEMM and an independent BF16 decode GEMM
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md` modified +42/-35 (77 lines); hunks: -1,18 +1,19; -63,33 +64,39 @@ their launchers (`launch_gluon_deepseek_v41_ffn_gfx950`,
- `tokenspeed-kernel-amd/README.md` modified +48/-16 (64 lines); hunks: -1,30 +1,54; -41,19 +65,24 @@ tokenspeed-kernel-amd/
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/inkling2/README.md` modified +33/-24 (57 lines); hunks: -1,17 +1,19; -20,8 +22,9 @@ layers `6 k` (0, 6, .., 42) and the full attention layers `6 k...
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/README.md` modified +25/-24 (49 lines); hunks: -4,44 +4,45 @@ A decode monokernel runs one decoder layer's decode step as on...; -139,7 +140,7 @@ A `Plan` lists the stages in execution order and the mailbox...
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/README.md` modified +18/-19 (37 lines); hunks: -1,22 +1,21; -93,13 +92,13 @@ Organized by approach; every module states which regime owns...
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/README.md` modified +15/-14 (29 lines); hunks: -1,17 +1,18; -58,7 +59,7 @@ seam. The switch `--decode-monokernel` enables it.
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/qwen4_exp/README.md` modified +15/-14 (29 lines); hunks: -8,20 +8,21 @@ the rules for writing a stage.; -33,7 +34,7 @@ with a top 512 of 4-token blocks, 16 n-gram heads of `hidden /...

```diff
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md
@@ -1,103 +1,118 @@
+This document describes the contracts, algorithms, numerical behavior, and
+performance tradeoffs of TokenSpeed's AMD kernels. For package installation
+and an overview of the supported architectures, see the
+[package README](../../../README.md).
-Profilers show kernel names after the `def` that `@gluon.jit` decorates,
-so the kernel should carry the `tokenspeed-kernel` registration name verbatim
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md
@@ -1,18 +1,19 @@
-These kernels run one DeepSeek V4.1 Flash (`deepseek_v41`) decoder layer as
-persistent launches per rank of a TP group (attention TP = MoE TP, MoE EP
-1), for 1 to 48 token rows of a decode step: the FFN half as one launch,
-and for most layers the whole layer as two launches, the attention front,
-then the FFN launch from the rotated query (the attention core, the output
-projections, and the FFN half). They use the building blocks in
diff -- tokenspeed-kernel-amd/README.md
@@ -1,30 +1,54 @@
```

### PR #4974 - test(runtime): start spawned ranks from a file rendezvous instead of a probed port

- Link: https://github.com/lightseekorg/tokenspeed/pull/4974
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `test/runtime/models/test_muse_spark.py`, `test/runtime/models/test_muse_spark_attention_dp.py`, `test/runtime/models/test_muse_spark_iris.py`; associated commits `c035fa42c469`
- Generated inventory (not a manual audit): GitHub files API, 26 files, +204/-300, 1555 patch lines available.

- `test/runtime/models/test_muse_spark.py` modified +11/-13 (24 lines); hunks: -23,9 +23,9; -2446,7 +2446,7 @@ def test_gathered_projection_reads_a_square_weight_as_out_...; symbols: test_gathered_projection_reads_a_square_weight_as_out_by_in, _lm_head_tp_under_attention_dp_worker
- `test/runtime/models/test_muse_spark_iris.py` modified +5/-11 (16 lines); hunks: -23,10 +23,10; -66,12 +66,6 @@ def _kernel_test_utils():; symbols: _kernel_test_utils, _get_open_port, _skip_if_unsupported, _spawn_and_collect
- `test/runtime/models/test_muse_spark_attention_dp.py` modified +5/-7 (12 lines); hunks: -34,8 +34,8; -311,7 +311,7 @@ def _reference_output(; symbols: _reference_output, _attention_dp_worker, test_attention_dp_experts_match_reference

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -23,9 +23,9 @@
-import socket
+from test.runtime.rank_workers_test_utils import file_rendezvous
@@ -2446,7 +2446,7 @@ def test_gathered_projection_reads_a_square_weight_as_out_by_in(
-def _lm_head_tp_under_attention_dp_worker(rank: int, port: int) -> None:
+def _lm_head_tp_under_attention_dp_worker(rank: int, rendezvous: str) -> None:
@@ -2464,7 +2464,7 @@ def _lm_head_tp_under_attention_dp_worker(rank: int, port: int) -> None:
diff -- test/runtime/models/test_muse_spark_iris.py
@@ -23,10 +23,10 @@
-import socket
+from test.runtime.rank_workers_test_utils import file_rendezvous
@@ -66,12 +66,6 @@ def _kernel_test_utils():
-def _get_open_port() -> int:
-    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
-        sock.bind(("", 0))
diff -- test/runtime/models/test_muse_spark_attention_dp.py
@@ -34,8 +34,8 @@
```

### PR #4850 - feat(moe): add NemoChonk latent MoE, ClampedRelu2 experts and MXFP8/MXFP4 quantization

- Link: https://github.com/lightseekorg/tokenspeed/pull/4850
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`, `test/runtime/models/test_muse_spark.py`, `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py`; associated commits `736ca75afdb8`
- Generated inventory (not a manual audit): GitHub files API, 70 files, +4387/-121, 5886 patch lines available.

- `test/runtime/models/test_muse_spark.py` modified +2/-1 (3 lines); hunks: -2255,10 +2255,11 @@ def test_select_experts_routes_in_the_topk_kernel_when_p...; symbols: test_select_experts_routes_in_the_topk_kernel_when_prepared, fused
- `python/tokenspeed/runtime/models/muse_spark.py` modified +2/-0 (2 lines); hunks: -2540,6 +2540,7 @@ def _select_experts(; -2556,6 +2557,7 @@ def _select_experts(; symbols: _select_experts, forward
- `tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py` modified +1/-0 (1 lines); hunks: -2156,6 +2156,7 @@ def update(phase):; symbols: update

```diff
diff -- test/runtime/models/test_muse_spark.py
@@ -2255,10 +2255,11 @@ def test_select_experts_routes_in_the_topk_kernel_when_prepared(
-    def fused(*args):
+    def fused(*args, bias_space):
+        assert bias_space == "score"
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -2540,6 +2540,7 @@ def _select_experts(
+                bias_space="score",
@@ -2556,6 +2557,7 @@ def _select_experts(
+            bias_space="score",
diff -- tokenspeed-kernel/test/amd/gfx950/ops/test_iris_muse_spark.py
@@ -2156,6 +2156,7 @@ def update(phase):
+                bias_space="score",
```

### PR #4444 - refactor(models): share EAGLE3/DFLASH aux capture through a mixin with clearer capture-id errors

- Link: https://github.com/lightseekorg/tokenspeed/pull/4444
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark.py`; associated commits `344cf2183ae9`
- Generated inventory (not a manual audit): GitHub files API, 16 files, +782/-116, 1205 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark.py` modified +1/-1 (2 lines); hunks: -138,7 +138,7

```diff
diff -- python/tokenspeed/runtime/models/muse_spark.py
@@ -138,7 +138,7 @@
-from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
+from tokenspeed.runtime.models.base.aux_capture import notify_target_capture
```

### PR #5051 - feat(monokernel): fixed regions, zero-sentinel words and branch-free puts

- Link: https://github.com/lightseekorg/tokenspeed/pull/5051
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attn_tail_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_context_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_head_gfx950.py`, `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` and 8 files; associated commits `2e9b2d7692e0`
- Generated inventory (not a manual audit): GitHub files API, 25 files, +3221/-405, 5014 patch lines available.

- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py` modified +23/-22 (45 lines); hunks: -23,7 +23,6; -32,7 +31,7; symbols: _gather, _worker, test_draft_layer_in_one_launch_hands_the_attention_partial_to_the_mlp
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_pool_gfx950.py` modified +10/-13 (23 lines); hunks: -22,15 +22,14; -69,7 +68,7 @@ def pool_kernel(scratch, step, bases, w, PLAN: gl.constexpr, R...; symbols: pool_kernel, _worker
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_route_gfx950.py` modified +10/-13 (23 lines); hunks: -22,14 +22,13; -112,7 +111,7 @@ def _inputs(seed: int, rows: int, present):; symbols: _inputs, _worker
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_attn_gfx950.py` modified +9/-12 (21 lines); hunks: -22,7 +22,6; -31,7 +30,7; symbols: _close_chained, _half_worker, bf
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_attn_tail_gfx950.py` modified +7/-12 (19 lines); hunks: -22,14 +22,13; -160,15 +159,15 @@ def _reference_tail(launch: int, b: torch.Tensor, present):; symbols: _reference_tail, _worker, test_attention_tail_reduces_scatters_and_normalizes_across_ranks
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_context_gfx950.py` modified +7/-12 (19 lines); hunks: -25,14 +25,13; -81,7 +80,7 @@ def _reference(taps, fc, norm_w, qkv, k_norm, cos_sin, positio...; symbols: _reference, _worker, far_cache
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_head_gfx950.py` modified +7/-12 (19 lines); hunks: -24,15 +24,14; -96,7 +95,7 @@ def _reference_scores(x, hidden_proj, pred, succ, anchor, ids,...; symbols: _reference_scores, _worker, test_draft_head_in_one_launch_matches_the_vocab_parallel_top16_and_selector
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_mlp_gfx950.py` modified +7/-12 (19 lines); hunks: -22,7 +22,6; -31,7 +30,7; symbols: _plan, _worker, region, test_draft_mlp_half_matches_the_reference_stage_by_stage

```diff
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_draft_layer_gfx950.py
@@ -23,7 +23,6 @@
-import socket
@@ -32,7 +31,7 @@
-from utils import assert_no_triton_compile, is_cdna4
+from utils import assert_no_triton_compile, file_rendezvous, is_cdna4
@@ -105,7 +104,7 @@ def _gather(t: torch.Tensor, present) -> list[torch.Tensor]:
-def _worker(me: int, port: int, prefix: int, present) -> None:
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_pool_gfx950.py
@@ -22,15 +22,14 @@
-import socket
-from utils import is_cdna4
+from utils import file_rendezvous, is_cdna4
@@ -69,7 +68,7 @@ def pool_kernel(scratch, step, bases, w, PLAN: gl.constexpr, RANK: gl.constexpr)
-def _worker(me: int, port: int, rows: int, present) -> None:
+def _worker(me: int, init_method: str, rows: int, present) -> None:
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_route_gfx950.py
@@ -22,14 +22,13 @@
```

### PR #5052 - perf(monokernel): Muse Spark zero-sentinel handoffs and one-round attention

- Link: https://github.com/lightseekorg/tokenspeed/pull/5052
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/muse_spark_monokernel.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/README.md`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attn_tail.py`, `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/draft_attn.py` and 28 files; associated commits `4ed6820454a0`
- Generated inventory (not a manual audit): GitHub files API, 38 files, +7721/-1416, 8947 patch lines available.

- `python/tokenspeed/runtime/models/muse_spark_monokernel.py` modified +5/-3 (8 lines); hunks: -388,7 +388,7 @@ class MuseSparkMonokernelState(MonokernelState):; -415,8 +415,10 @@ def __init__(; symbols: MuseSparkMonokernelState, __init__
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_experts.py` modified +2221/-367 (2588 lines)
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py` modified +1421/-145 (1566 lines); hunks: -24,8 +24,11; -37,7 +40,7; symbols: raw_experts, _reference
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py` modified +594/-145 (739 lines); hunks: -34,7 +34,7; -49,24 +49,42; symbols: regions, fixed, zs_handoff, stages
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_experts_gfx950.py` modified +489/-176 (665 lines); hunks: -23,7 +23,6; -32,13 +31,13; symbols: experts_kernel, _picks
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/moe_tail.py` modified +438/-176 (614 lines); hunks: -25,46 +25,115; -73,7 +142,11; symbols: ffn_words, rank_blocks, zs_cmb, fixed
- `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/layer.py` modified +388/-126 (514 lines); hunks: -73,17 +73,38; -95,14 +116,17; symbols: _paired_splits, attn_splits, _bases, _head_after_attn
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_moe_tail_gfx950.py` modified +330/-116 (446 lines); hunks: -23,21 +23,20; -46,6 +45,9; symbols: moe_tail_kernel, _inputs, _crafted_inputs, _check_crafted

```diff
diff -- python/tokenspeed/runtime/models/muse_spark_monokernel.py
@@ -388,7 +388,7 @@ class MuseSparkMonokernelState(MonokernelState):
-    heap bases of the TP8 group, the q | k | v hand-off between launches, the
+    heap bases of the TP8 group, the q | k | v handoff between launches, the
@@ -415,8 +415,10 @@ def __init__(
-        # The scratch is on the Iris heap. Nothing clears it: the tags make old
-        # pairs stale.
+        # The scratch is on the Iris heap, zero when made: a zero-sentinel
diff -- tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_muse_spark_layer_gfx950.py
@@ -24,8 +24,11 @@
+import itertools
-import socket
+import subprocess
+import sys
+import textwrap
@@ -37,7 +40,7 @@
diff -- tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/muse_spark/attention.py
@@ -34,7 +34,7 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
