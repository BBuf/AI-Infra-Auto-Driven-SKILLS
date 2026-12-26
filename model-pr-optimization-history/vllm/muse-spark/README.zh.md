# vLLM Muse Spark 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62132](https://github.com/vllm-project/vllm/pull/62132), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63440](https://github.com/vllm-project/vllm/pull/63440), [#66203](https://github.com/vllm-project/vllm/pull/66203), [#67071](https://github.com/vllm-project/vllm/pull/67071), [#67269](https://github.com/vllm-project/vllm/pull/67269), [#68110](https://github.com/vllm-project/vllm/pull/68110), [#73273](https://github.com/vllm-project/vllm/pull/73273) |
| `rust/src/chat/src/multimodal/models/muse_spark.rs` | [#59854](https://github.com/vllm-project/vllm/pull/59854), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63651](https://github.com/vllm-project/vllm/pull/63651), [#63661](https://github.com/vllm-project/vllm/pull/63661), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67670](https://github.com/vllm-project/vllm/pull/67670), [#72174](https://github.com/vllm-project/vllm/pull/72174), [#75217](https://github.com/vllm-project/vllm/pull/75217), [#77059](https://github.com/vllm-project/vllm/pull/77059) |
| `rust/src/chat/src/multimodal/models/muse_spark/audio.rs` | [#59854](https://github.com/vllm-project/vllm/pull/59854), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#75217](https://github.com/vllm-project/vllm/pull/75217) |
| `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` | [#59854](https://github.com/vllm-project/vllm/pull/59854), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67670](https://github.com/vllm-project/vllm/pull/67670), [#72275](https://github.com/vllm-project/vllm/pull/72275), [#75217](https://github.com/vllm-project/vllm/pull/75217), [#77059](https://github.com/vllm-project/vllm/pull/77059) |
| `rust/src/chat/src/multimodal/models/muse_spark/resample.rs` | [#62622](https://github.com/vllm-project/vllm/pull/62622) |
| `rust/src/chat/src/multimodal/models/muse_spark/transform.rs` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `rust/src/chat/tests/grammar_replay/Muse-Spark-Open-816B-A42B-Quark-MXFP4.txt` | [#76246](https://github.com/vllm-project/vllm/pull/76246) |
| `tests/distributed/test_muse_spark_decode_moe.py` | [#67306](https://github.com/vllm-project/vllm/pull/67306) |
| `tests/distributed/test_muse_spark_drafter_fp8_kv.py` | [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `tests/distributed/test_muse_spark_token_shard.py` | [#63085](https://github.com/vllm-project/vllm/pull/63085) |
| `tests/kernels/core/test_muse_spark_norms.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/kernels/core/test_muse_spark_rocm_rmsnorm_expand.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/kernels/models/amd/test_muse_spark_fused_markov.py` | [#66051](https://github.com/vllm-project/vllm/pull/66051) |
| `tests/kernels/moe/muse_spark_utils.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#64552](https://github.com/vllm-project/vllm/pull/64552), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66139](https://github.com/vllm-project/vllm/pull/66139), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/kernels/moe/test_muse_spark_fp8_moe.py` | [#66139](https://github.com/vllm-project/vllm/pull/66139) |
| `tests/kernels/moe/test_muse_spark_hopper_marlin_moe.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/kernels/moe/test_muse_spark_moe_deployment.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/kernels/moe/test_muse_spark_moe_finalize.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63085](https://github.com/vllm-project/vllm/pull/63085), [#63204](https://github.com/vllm-project/vllm/pull/63204), [#63729](https://github.com/vllm-project/vllm/pull/63729), [#65517](https://github.com/vllm-project/vllm/pull/65517), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67191](https://github.com/vllm-project/vllm/pull/67191), [#67380](https://github.com/vllm-project/vllm/pull/67380), [#67392](https://github.com/vllm-project/vllm/pull/67392) |
| `tests/kernels/moe/test_muse_spark_router.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#64553](https://github.com/vllm-project/vllm/pull/64553), [#64955](https://github.com/vllm-project/vllm/pull/64955), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67380](https://github.com/vllm-project/vllm/pull/67380) |
| `tests/kernels/moe/test_muse_spark_trtllm_moe.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#64525](https://github.com/vllm-project/vllm/pull/64525), [#64552](https://github.com/vllm-project/vllm/pull/64552), [#64638](https://github.com/vllm-project/vllm/pull/64638), [#64692](https://github.com/vllm-project/vllm/pull/64692), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#69037](https://github.com/vllm-project/vllm/pull/69037), [#69187](https://github.com/vllm-project/vllm/pull/69187) |
| `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62132](https://github.com/vllm-project/vllm/pull/62132), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#62951](https://github.com/vllm-project/vllm/pull/62951), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#72370](https://github.com/vllm-project/vllm/pull/72370) |
| `tests/kernels/test_muse_spark_fp8_kv_decode.py` | [#67067](https://github.com/vllm-project/vllm/pull/67067) |
| `tests/kernels/test_muse_spark_markov.py` | [#66764](https://github.com/vllm-project/vllm/pull/66764) |
| `tests/kernels/test_muse_spark_rocm_decode_moe.py` | [#67306](https://github.com/vllm-project/vllm/pull/67306), [#67380](https://github.com/vllm-project/vllm/pull/67380), [#67392](https://github.com/vllm-project/vllm/pull/67392), [#72322](https://github.com/vllm-project/vllm/pull/72322) |
| `tests/kernels/test_muse_spark_router_bf16x3.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#71458](https://github.com/vllm-project/vllm/pull/71458) |
| `tests/models/test_muse_spark_fp32_rope.py` | [#63078](https://github.com/vllm-project/vllm/pull/63078) |
| `tests/models/test_muse_spark_logits_local.py` | [#62756](https://github.com/vllm-project/vllm/pull/62756), [#63440](https://github.com/vllm-project/vllm/pull/63440), [#64692](https://github.com/vllm-project/vllm/pull/64692), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/models/test_muse_spark_nvidia_shared_rope.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#65206](https://github.com/vllm-project/vllm/pull/65206), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/models/test_muse_spark_rocm_draft_fp8.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#67340](https://github.com/vllm-project/vllm/pull/67340), [#69574](https://github.com/vllm-project/vllm/pull/69574) |
| `tests/models/test_muse_spark_rocm_drafter.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#65985](https://github.com/vllm-project/vllm/pull/65985), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `tests/models/test_muse_spark_rocm_fp8_dense.py` | [#67381](https://github.com/vllm-project/vllm/pull/67381), [#68505](https://github.com/vllm-project/vllm/pull/68505), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` | [#62891](https://github.com/vllm-project/vllm/pull/62891), [#67382](https://github.com/vllm-project/vllm/pull/67382) |
| `tests/models/test_muse_spark_rocm_loading.py` | [#49459](https://github.com/vllm-project/vllm/pull/49459), [#61452](https://github.com/vllm-project/vllm/pull/61452), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#62891](https://github.com/vllm-project/vllm/pull/62891), [#63085](https://github.com/vllm-project/vllm/pull/63085), [#63725](https://github.com/vllm-project/vllm/pull/63725), [#63729](https://github.com/vllm-project/vllm/pull/63729), [#65716](https://github.com/vllm-project/vllm/pull/65716), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67133](https://github.com/vllm-project/vllm/pull/67133), [#67145](https://github.com/vllm-project/vllm/pull/67145), [#67191](https://github.com/vllm-project/vllm/pull/67191), ... (13 total) |
| `tests/models/test_muse_spark_rocm_mono.py` | [#61452](https://github.com/vllm-project/vllm/pull/61452), [#62891](https://github.com/vllm-project/vllm/pull/62891), [#63440](https://github.com/vllm-project/vllm/pull/63440), [#63725](https://github.com/vllm-project/vllm/pull/63725), [#64096](https://github.com/vllm-project/vllm/pull/64096), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `tests/models/test_muse_spark_rocm_mono_fp8.py` | [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `tests/models/test_muse_spark_rocm_shared_rope.py` | [#62757](https://github.com/vllm-project/vllm/pull/62757), [#62891](https://github.com/vllm-project/vllm/pull/62891), [#65140](https://github.com/vllm-project/vllm/pull/65140), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `tests/models/test_muse_spark_rocm_ulysses_sp.py` | [#67380](https://github.com/vllm-project/vllm/pull/67380), [#67381](https://github.com/vllm-project/vllm/pull/67381), [#70963](https://github.com/vllm-project/vllm/pull/70963) |
| `tests/transformers_utils/test_muse_spark_config.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63373](https://github.com/vllm-project/vllm/pull/63373), [#65125](https://github.com/vllm-project/vllm/pull/65125), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#66764](https://github.com/vllm-project/vllm/pull/66764) |
| `vllm/model_executor/layers/fused_moe/router/muse_spark_routing.py` | [#71718](https://github.com/vllm-project/vllm/pull/71718) |
| `vllm/models/muse_spark/__init__.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#66764](https://github.com/vllm-project/vllm/pull/66764), [#67691](https://github.com/vllm-project/vllm/pull/67691) |
| `vllm/models/muse_spark/amd/__init__.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `vllm/models/muse_spark/amd/decode_moe.py` | [#67306](https://github.com/vllm-project/vllm/pull/67306), [#67380](https://github.com/vllm-project/vllm/pull/67380), [#67381](https://github.com/vllm-project/vllm/pull/67381), [#67392](https://github.com/vllm-project/vllm/pull/67392), [#71117](https://github.com/vllm-project/vllm/pull/71117) |
| `vllm/models/muse_spark/amd/dspark.py` | [#63078](https://github.com/vllm-project/vllm/pull/63078), [#65985](https://github.com/vllm-project/vllm/pull/65985), [#66051](https://github.com/vllm-project/vllm/pull/66051), [#66764](https://github.com/vllm-project/vllm/pull/66764), [#67315](https://github.com/vllm-project/vllm/pull/67315), [#67340](https://github.com/vllm-project/vllm/pull/67340), [#67382](https://github.com/vllm-project/vllm/pull/67382), [#69574](https://github.com/vllm-project/vllm/pull/69574), [#72092](https://github.com/vllm-project/vllm/pull/72092) |
| `vllm/models/muse_spark/amd/fp8_dense.py` | [#67381](https://github.com/vllm-project/vllm/pull/67381), [#68505](https://github.com/vllm-project/vllm/pull/68505), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/model.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#62756](https://github.com/vllm-project/vllm/pull/62756), [#62757](https://github.com/vllm-project/vllm/pull/62757), [#63085](https://github.com/vllm-project/vllm/pull/63085), [#63440](https://github.com/vllm-project/vllm/pull/63440), [#63724](https://github.com/vllm-project/vllm/pull/63724), [#63725](https://github.com/vllm-project/vllm/pull/63725), [#63729](https://github.com/vllm-project/vllm/pull/63729), [#64357](https://github.com/vllm-project/vllm/pull/64357), [#65080](https://github.com/vllm-project/vllm/pull/65080), [#65158](https://github.com/vllm-project/vllm/pull/65158), ... (20 total) |
| `vllm/models/muse_spark/amd/mono/README.md` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/__init__.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/decoder.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65985](https://github.com/vllm-project/vllm/pull/65985), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/drafter.py` | [#65985](https://github.com/vllm-project/vllm/pull/65985), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/__init__.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#71778](https://github.com/vllm-project/vllm/pull/71778) |
| `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65157](https://github.com/vllm-project/vllm/pull/65157), [#65985](https://github.com/vllm-project/vllm/pull/65985), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/dev.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/draft.py` | [#65985](https://github.com/vllm-project/vllm/pull/65985), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/k3.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#64528](https://github.com/vllm-project/vllm/pull/64528), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/k5.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#71778](https://github.com/vllm-project/vllm/pull/71778), [#71788](https://github.com/vllm-project/vllm/pull/71788) |
| `vllm/models/muse_spark/amd/mono/kernels/k5m.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#71778](https://github.com/vllm-project/vllm/pull/71778) |
| `vllm/models/muse_spark/amd/mono/peer.py` | [#63440](https://github.com/vllm-project/vllm/pull/63440), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/muse_spark/amd/multimodal.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `vllm/models/muse_spark/amd/muse_moe_runner.py` | [#49459](https://github.com/vllm-project/vllm/pull/49459), [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63085](https://github.com/vllm-project/vllm/pull/63085), [#63204](https://github.com/vllm-project/vllm/pull/63204), [#63254](https://github.com/vllm-project/vllm/pull/63254), [#63729](https://github.com/vllm-project/vllm/pull/63729), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#65517](https://github.com/vllm-project/vllm/pull/65517), [#65716](https://github.com/vllm-project/vllm/pull/65716), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67191](https://github.com/vllm-project/vllm/pull/67191), ... (16 total) |
| `vllm/models/muse_spark/amd/ops/__init__.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622) |
| `vllm/models/muse_spark/amd/ops/compact_moe.py` | [#67306](https://github.com/vllm-project/vllm/pull/67306) |
| `vllm/models/muse_spark/amd/ops/decode_moe.py` | [#67306](https://github.com/vllm-project/vllm/pull/67306) |
| `vllm/models/muse_spark/amd/ops/fp8_a2a.py` | [#67380](https://github.com/vllm-project/vllm/pull/67380) |
| `vllm/models/muse_spark/amd/ops/fused_markov.py` | [#66051](https://github.com/vllm-project/vllm/pull/66051) |
| `vllm/models/muse_spark/amd/ops/fused_markov_sampling.py` | [#67382](https://github.com/vllm-project/vllm/pull/67382) |
| `vllm/models/muse_spark/amd/ops/fused_norm_expand.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/muse_spark/amd/ops/fused_qk_norm_rope_kv.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622) |
| `vllm/models/muse_spark/amd/ops/router_bf16x3.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63724](https://github.com/vllm-project/vllm/pull/63724), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67306](https://github.com/vllm-project/vllm/pull/67306), [#71458](https://github.com/vllm-project/vllm/pull/71458) |
| `vllm/models/muse_spark/amd/ulysses_sp.py` | [#62530](https://github.com/vllm-project/vllm/pull/62530), [#67380](https://github.com/vllm-project/vllm/pull/67380), [#67381](https://github.com/vllm-project/vllm/pull/67381) |
| `vllm/models/muse_spark/common/__init__.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622) |
| `vllm/models/muse_spark/common/audio.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#72092](https://github.com/vllm-project/vllm/pull/72092) |
| `vllm/models/muse_spark/common/layers.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#64692](https://github.com/vllm-project/vllm/pull/64692), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67340](https://github.com/vllm-project/vllm/pull/67340), [#70094](https://github.com/vllm-project/vllm/pull/70094) |
| `vllm/models/muse_spark/common/moe.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#63729](https://github.com/vllm-project/vllm/pull/63729), [#64955](https://github.com/vllm-project/vllm/pull/64955), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#67380](https://github.com/vllm-project/vllm/pull/67380), [#72092](https://github.com/vllm-project/vllm/pull/72092) |
| `vllm/models/muse_spark/common/omni.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#68479](https://github.com/vllm-project/vllm/pull/68479), [#70858](https://github.com/vllm-project/vllm/pull/70858), [#74909](https://github.com/vllm-project/vllm/pull/74909) |
| `vllm/models/muse_spark/common/ops/__init__.py` | [#62622](https://github.com/vllm-project/vllm/pull/62622), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `vllm/models/muse_spark/common/ops/fused_qk_norm_rope_kv.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334) |
| `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#66986](https://github.com/vllm-project/vllm/pull/66986), [#67381](https://github.com/vllm-project/vllm/pull/67381) |
| `vllm/models/muse_spark/common/ops/fused_routing.py` | [#61879](https://github.com/vllm-project/vllm/pull/61879), [#62622](https://github.com/vllm-project/vllm/pull/62622), [#64553](https://github.com/vllm-project/vllm/pull/64553), [#64955](https://github.com/vllm-project/vllm/pull/64955), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#66334](https://github.com/vllm-project/vllm/pull/66334), [#71718](https://github.com/vllm-project/vllm/pull/71718) |
| ... | 62 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 107
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 108
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-17 | [#62132](https://github.com/vllm-project/vllm/pull/62132) | merged | [Kernel]Add norm fused kernel for Step-5 Preview and Muse Spark Open | `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`, `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py`, `vllm/_custom_ops.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` |
| 2026-10-22 | [#62622](https://github.com/vllm-project/vllm/pull/62622) | merged | [Model][ROCm] Add Muse Spark Open support on ROCm | `vllm/models/muse_spark/amd/model.py`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`, `vllm/models/muse_spark/common/processor.py` |
| 2026-10-23 | [#62756](https://github.com/vllm-project/vllm/pull/62756) | merged | [Bugfix][ROCm] Muse Spark: apply output multiplier and softcap in compute_logits_local | `tests/models/test_muse_spark_logits_local.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-10-23 | [#59854](https://github.com/vllm-project/vllm/pull/59854) | merged | [Rust Frontend] Refactor rust frontend for latest `llm-multimodal` v1.14 crate | `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |
| 2026-10-23 | [#62757](https://github.com/vllm-project/vllm/pull/62757) | merged | [ROCm][Model] Muse Spark: share one RoPE cache sized by max_model_len | `tests/models/test_muse_spark_rocm_shared_rope.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-10-26 | [#61879](https://github.com/vllm-project/vllm/pull/61879) | merged | [Model] Add Muse Spark Open support | `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py` |
| 2026-10-26 | [#63651](https://github.com/vllm-project/vllm/pull/63651) | merged | [Doc] Update Muse Spark Open | `rust/src/chat/src/multimodal/models/muse_spark.rs` |
| 2026-10-26 | [#63661](https://github.com/vllm-project/vllm/pull/63661) | merged | [Rust Frontend] Update multimodal video frames sampling API | `rust/src/chat/src/multimodal/models/muse_spark.rs` |
| 2026-10-27 | [#63920](https://github.com/vllm-project/vllm/pull/63920) | merged | [Model] Add JIT warmup for Muse Spark NVFP4 MegaMoE input preparation | `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py`, `vllm/models/muse_spark/nvidia/model.py` |
| 2026-10-28 | [#63871](https://github.com/vllm-project/vllm/pull/63871) | merged | [Bugfix][Muse] Finalize dummy-loaded MegaMoE weights | `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py` |
| 2026-10-29 | [#64525](https://github.com/vllm-project/vllm/pull/64525) | merged | [Model] Support hybrid MegaMoE/TRT-LLM execution for Muse Spark NVFP4 | `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/mega_moe.py` |
| 2026-10-30 | [#64553](https://github.com/vllm-project/vllm/pull/64553) | merged | [Kernel] Add CUDA routing kernel for Muse Spark Open | `vllm/models/muse_spark/common/ops/fused_routing.py`, `tests/kernels/moe/test_muse_spark_router.py` |
| 2026-10-30 | [#64638](https://github.com/vllm-project/vllm/pull/64638) | merged | [Perf] Fuse all-gather and norm for Muse Spark hybrid MoE | `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/mega_moe.py` |
| 2026-10-30 | [#64357](https://github.com/vllm-project/vllm/pull/64357) | merged | [Model Loader] Run the model-level post-load hook once at the end of every load and reload | `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py` |
| 2026-11-01 | [#64955](https://github.com/vllm-project/vllm/pull/64955) | merged | [Perf][MoE] Fuse padding skipping in grouped and Muse prepared routing | `vllm/models/muse_spark/common/moe.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/common/ops/fused_routing.py` |
| 2026-11-02 | [#65045](https://github.com/vllm-project/vllm/pull/65045) | merged | [Model] Remove redundant Muse Spark configuration overrides | `vllm/models/muse_spark/nvidia/model.py` |
| 2026-11-02 | [#63440](https://github.com/vllm-project/vllm/pull/63440) | merged | [ROCm][Perf][Muse Spark] FlyDSL decode monokernel for DSpark verify steps on MI355X (--monokernel) | `vllm/models/muse_spark/amd/mono/kernels/k3.py`, `vllm/models/muse_spark/amd/mono/kernels/k5.py`, `vllm/models/muse_spark/amd/mono/decoder.py` |
| 2026-11-02 | [#65080](https://github.com/vllm-project/vllm/pull/65080) | merged | [Bugfix][ROCm] Muse Spark: merge the two process_weights_after_loading hooks | `vllm/models/muse_spark/amd/model.py` |
| 2026-11-02 | [#65140](https://github.com/vllm-project/vllm/pull/65140) | merged | [ROCm][CI] Fix Muse Spark RoPE cache leak between tests | `tests/models/test_muse_spark_rocm_shared_rope.py` |
| 2026-11-02 | [#65157](https://github.com/vllm-project/vllm/pull/65157) | merged | [Docs] Fix accidental cross-references in docstrings | `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` |
| 2026-11-02 | [#64692](https://github.com/vllm-project/vllm/pull/64692) | merged | [Model Loader] Refill weight-derived tensors in place on every post-load rerun | `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/deepseek_v4/amd/model.py`, `vllm/models/muse_spark/nvidia/model.py` |
| 2026-11-03 | [#64096](https://github.com/vllm-project/vllm/pull/64096) | merged | [KV Connector][Spec Decode] Support lookahead block hashes in KV connectors | `tests/models/test_muse_spark_rocm_mono.py`, `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`, `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` |
| 2026-11-03 | [#63204](https://github.com/vllm-project/vllm/pull/63204) | merged | [Refactor][ROCm][MoE] Let each AiterExperts subclass own its AITER call args | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` |
| 2026-11-03 | [#65206](https://github.com/vllm-project/vllm/pull/65206) | merged | [Bugfix][Model] Share one RoPE cache across Muse Spark NVIDIA layers | `tests/models/test_muse_spark_nvidia_shared_rope.py`, `vllm/models/muse_spark/nvidia/model.py` |
| 2026-11-03 | [#65125](https://github.com/vllm-project/vllm/pull/65125) | merged | [Bugfix][Spec Decode] Muse Spark DSpark: initialize _context_kv_proj so the draft loads | `tests/transformers_utils/test_muse_spark_config.py`, `vllm/models/muse_spark/common/dspark.py` |
| 2026-11-04 | [#64077](https://github.com/vllm-project/vllm/pull/64077) | merged | [Perf] Muse Spark Open Specialized Decode: Optimized GB300 Decode (1.5x) | `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` |
| 2026-11-04 | [#65438](https://github.com/vllm-project/vllm/pull/65438) | merged | [Model] Optimize Muse Spark GEMM and communication-norm fusion | `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py` |
| 2026-11-06 | [#65517](https://github.com/vllm-project/vllm/pull/65517) | merged | [Bugfix][ROCm][MoE] Fix tkw1 rejecting count-free expert metadata, rename AITER QuantMethod | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` |
| 2026-11-07 | [#64528](https://github.com/vllm-project/vllm/pull/64528) | merged | [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405 | `vllm/models/muse_spark/amd/mono/kernels/k3.py` |
| 2026-11-07 | [#49459](https://github.com/vllm-project/vllm/pull/49459) | merged | [Model Loader] Remove per-load completeness checks | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/models/test_muse_spark_rocm_loading.py` |
| 2026-11-07 | [#63373](https://github.com/vllm-project/vllm/pull/63373) | merged | [Core] Remove Model Runner V1 | `vllm/models/kimi_k3/amd/specialized_decode/runtime/__init__.py`, `vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py`, `vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py` |
| 2026-11-08 | [#66334](https://github.com/vllm-project/vllm/pull/66334) | merged | [Model] Muse Spark Open Cleanup | `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` |
| 2026-11-09 | [#66177](https://github.com/vllm-project/vllm/pull/66177) | merged | [Spec Decode][PP] Centralize auxiliary hidden-state relay | `vllm/models/kimi_k3/nvidia/model.py`, `vllm/models/minimax_m3/nvidia/model.py`, `vllm/models/deepseek_v4/nvidia/model.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-10 | [#66139](https://github.com/vllm-project/vllm/pull/66139) | merged | [Model][Quantization] Muse Spark: online FP8 routed experts (fp8_per_channel) on Hopper | `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/muse_spark/nvidia/model.py`, `tests/kernels/moe/test_muse_spark_fp8_moe.py` |
| 2026-11-11 | [#66203](https://github.com/vllm-project/vllm/pull/66203) | merged | [Doc][Recipe] Muse Spark Open: DSpark + specialized decode mode; gate Kimi-K3.1 low-latency decode off AMD | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` |
| 2026-11-11 | [#66764](https://github.com/vllm-project/vllm/pull/66764) | merged | [Perf][Muse Spark] Fuse DSpark draft norms and Markov sampling on NVIDIA | `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/nvidia/dspark.py`, `vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov_chain.py` |
| 2026-11-11 | [#66986](https://github.com/vllm-project/vllm/pull/66986) | merged | [Bugfix][Muse Spark] Avoid the FlashInfer Cake PDL race in gated_residual_rmsnorm | `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` |
| 2026-11-11 | [#63724](https://github.com/vllm-project/vllm/pull/63724) | merged | [ROCm][Perf][Muse Spark] Enable the bf16x3 router GEMM on gfx942 | `vllm/models/muse_spark/amd/ops/router_bf16x3.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-11-12 | [#67071](https://github.com/vllm-project/vllm/pull/67071) | merged | [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`, `vllm/entrypoints/llm.py`, `vllm/config/cache.py` |
| 2026-11-12 | [#67085](https://github.com/vllm-project/vllm/pull/67085) | merged | [Refactor] Remove dead code models | `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` |
| 2026-11-12 | [#67269](https://github.com/vllm-project/vllm/pull/67269) | merged | [Recipe] Enable Muse Spark MegaMoE and B300 specialized decode | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` |
| 2026-11-13 | [#61452](https://github.com/vllm-project/vllm/pull/61452) | merged | [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2) | `tests/models/test_muse_spark_rocm_mono.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/model_executor/layers/mamba/abstract.py` |
| 2026-11-13 | [#64822](https://github.com/vllm-project/vllm/pull/64822) | merged | [Perf][Model] Muse vision encoders: no GPU CPU syncs, build Glimmer's vision prep once per call | `vllm/models/muse_spark/common/vision.py` |
| 2026-11-13 | [#66051](https://github.com/vllm-project/vllm/pull/66051) | merged | [ROCm][Muse Spark] DSpark Markov sampling with one launch a round (--monokernel) | `vllm/models/muse_spark/amd/ops/fused_markov.py`, `tests/kernels/models/amd/test_muse_spark_fused_markov.py`, `vllm/models/muse_spark/amd/dspark.py` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `vllm/multimodal/processing/processor.py`, `tests/models/test_muse_spark_rocm_mono.py`, `vllm/models/muse_spark/amd/mono/decoder.py` |
| 2026-11-15 | [#67670](https://github.com/vllm-project/vllm/pull/67670) | merged | [Rust Frontend] Bump llm-multimodal version | `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/step3_vl/processor.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |
| 2026-11-15 | [#67691](https://github.com/vllm-project/vllm/pull/67691) | merged | [Bugfix][Muse Spark] Load the model classes lazily so importing the package doesn't initialize CUDA | `vllm/models/muse_spark/__init__.py` |
| 2026-11-16 | [#65985](https://github.com/vllm-project/vllm/pull/65985) | merged | [ROCm][Muse Spark] DSpark draft layers as one persistent FlyDSL launch (--monokernel) | `vllm/models/muse_spark/amd/mono/kernels/draft.py`, `tests/models/test_muse_spark_rocm_drafter.py`, `vllm/models/muse_spark/amd/mono/drafter.py` |
| 2026-11-16 | [#67315](https://github.com/vllm-project/vllm/pull/67315) | merged | [Config] Make --monokernel and decode_backend=latency_specialized one switch | `vllm/models/muse_spark/amd/dspark.py` |
| 2026-11-17 | [#67067](https://github.com/vllm-project/vllm/pull/67067) | merged | [Perf][Muse Spark] FP8 KV cache for the specialized decode | `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py` |
| 2026-11-17 | [#63085](https://github.com/vllm-project/vllm/pull/63085) | merged | [ROCm][Perf] Muse Spark Open Shard residual stream across TP | `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/models/test_muse_spark_rocm_loading.py` |
| 2026-11-17 | [#68110](https://github.com/vllm-project/vllm/pull/68110) | merged | [Recipe] Refresh nightly requirements after v0.34.0 | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` |
| 2026-11-17 | [#68011](https://github.com/vllm-project/vllm/pull/68011) | merged | [Doc] Remove stale install_deepgemm.sh references | `vllm/models/muse_spark/nvidia/mega_moe.py` |
| 2026-11-18 | [#63254](https://github.com/vllm-project/vllm/pull/63254) | merged | [ROCm][Perf] Muse Spark: finalize the token-sharded MoE reduction in one reduce-scatter | `vllm/models/muse_spark/amd/muse_moe_runner.py` |
| 2026-11-19 | [#67191](https://github.com/vllm-project/vllm/pull/67191) | merged | [ROCm][Muse Spark] Online MXFP4 target for the BF16 first/last-layer experts | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-11-19 | [#67133](https://github.com/vllm-project/vllm/pull/67133) | merged | [ROCm][Attention] AITER FA: dedicated split-KV kernels for decode and speculative-decode verify (GQA 8, head 64, FP8 KV) | `tests/models/test_muse_spark_rocm_loading.py`, `vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py`, `vllm/v1/attention/ops/rocm_gqa_verify.py` |
| 2026-11-19 | [#68510](https://github.com/vllm-project/vllm/pull/68510) | merged | [Refactor] Remove dead code in models | `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` |
| 2026-11-20 | [#68479](https://github.com/vllm-project/vllm/pull/68479) | merged | [Bugfix][Offload] Offload Transformers backend vision towers with --cpu-offload-gb | `vllm/models/muse_spark/common/omni.py` |
| 2026-11-20 | [#68012](https://github.com/vllm-project/vllm/pull/68012) | merged | [ROCm] Warm the AITER FA extend kernels from the attention backend | `tests/models/test_muse_spark_rocm_loading.py`, `vllm/v1/attention/backends/rocm_aiter_fa.py` |
| 2026-11-20 | [#63725](https://github.com/vllm-project/vllm/pull/63725) | merged | [ROCm][Perf][Muse Spark] Run the pooler and unpooler through the default ROCm GEMM dispatch on gfx942 and gfx950 | `vllm/models/muse_spark/amd/model.py`, `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py` |
| 2026-11-22 | [#69099](https://github.com/vllm-project/vllm/pull/69099) | merged | [Bugfix][Multimodal] Accept NumPy images and PIL frame videos in Muse Spark Open | `vllm/models/muse_spark/common/processor.py` |
| 2026-11-23 | [#64552](https://github.com/vllm-project/vllm/pull/64552) | merged | [Model] Quantize Muse Spark BF16 routed experts with online nvfp4_per_token | `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `tests/kernels/moe/muse_spark_utils.py` |
| 2026-11-25 | [#67382](https://github.com/vllm-project/vllm/pull/67382) | merged | [ROCm][Spec Decode][Muse Spark] Fuse the DSpark Markov sampling steps | `tests/models/test_muse_spark_rocm_fused_markov_sampling.py`, `vllm/models/muse_spark/amd/ops/fused_markov_sampling.py`, `vllm/models/muse_spark/amd/dspark.py` |
| 2026-11-25 | [#67306](https://github.com/vllm-project/vllm/pull/67306) | merged | [ROCm][Muse Spark] Decode MoE on native routes | `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/amd/ops/compact_moe.py`, `vllm/models/muse_spark/amd/ops/decode_moe.py` |
| 2026-11-25 | [#67340](https://github.com/vllm-project/vllm/pull/67340) | merged | [Spec Decode][ROCm][Muse Spark] FP8 DSpark draft through the speculative config | `tests/models/test_muse_spark_rocm_draft_fp8.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/common/layers.py` |
| 2026-11-26 | [#69975](https://github.com/vllm-project/vllm/pull/69975) | merged | [Refactor] Remove dead code in models | `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py` |
| 2026-11-26 | [#63078](https://github.com/vllm-project/vllm/pull/63078) | merged | [Bugfix][Muse Spark] Keep the FP32 RoPE tables in FP32 | `tests/models/test_muse_spark_fp32_rope.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/nvidia/dspark.py` |
| 2026-11-30 | [#62891](https://github.com/vllm-project/vllm/pull/62891) | merged | [MyPy][9/N] Parent rollups and enable `tests/` | `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py`, `tests/models/test_muse_spark_rocm_drafter.py` |
| 2026-12-01 | [#67380](https://github.com/vllm-project/vllm/pull/67380) | merged | [ROCm][Muse Spark] Ulysses sequence parallelism for TEP prefill | `tests/models/test_muse_spark_rocm_ulysses_sp.py`, `vllm/models/muse_spark/amd/ulysses_sp.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-12-01 | [#70963](https://github.com/vllm-project/vllm/pull/70963) | merged | [CI][ROCm] Fix mypy in Muse Spark Ulysses tests | `tests/models/test_muse_spark_rocm_ulysses_sp.py` |
| 2026-12-02 | [#71226](https://github.com/vllm-project/vllm/pull/71226) | merged | [Model][Muse Spark] Run online-quantized experts on TRT-LLM MoE under MegaMoE | `vllm/models/muse_spark/nvidia/model.py` |
| 2026-12-02 | [#67392](https://github.com/vllm-project/vllm/pull/67392) | merged | [ROCm][Perf][Muse Spark] Run the PTPC FP8 routed experts through AITER with `--moe-backend aiter` | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/decode_moe.py` |
| 2026-12-03 | [#63729](https://github.com/vllm-project/vllm/pull/63729) | merged | [ROCm][Muse Spark] Support EPLB with FP8 and BF16 experts | `vllm/models/muse_spark/common/moe.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-12-03 | [#70858](https://github.com/vllm-project/vllm/pull/70858) | merged | [CI] Add pre-commit dead code check using unref | `vllm/models/muse_spark/common/omni.py`, `vllm/models/muse_spark/nvidia/mega_moe.py` |
| 2026-12-04 | [#62530](https://github.com/vllm-project/vllm/pull/62530) | merged | [ROCm][CI] Bump the ROCm 10.1 image to torch 2.14 | `vllm/models/muse_spark/amd/ulysses_sp.py` |
| 2026-12-04 | [#71117](https://github.com/vllm-project/vllm/pull/71117) | merged | [Model] Add Ergo support | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py` |
| 2026-12-04 | [#67145](https://github.com/vllm-project/vllm/pull/67145) | merged | [ROCm][Attention] AITER FA: FP8-query prefill attention (use_prefill_query_quantization) | `tests/models/test_muse_spark_rocm_loading.py`, `vllm/v1/attention/backends/rocm_aiter_fa.py`, `vllm/config/attention.py` |
| 2026-12-04 | [#65716](https://github.com/vllm-project/vllm/pull/65716) | merged | [ROCm] More gfx1250 models, di, and perf fixes | `vllm/models/muse_spark/amd/muse_moe_runner.py`, `tests/models/test_muse_spark_rocm_loading.py` |
| 2026-12-05 | [#67381](https://github.com/vllm-project/vllm/pull/67381) | merged | [ROCm][Muse Spark] Online fp8_per_channel dense linears on gfx950 | `tests/models/test_muse_spark_rocm_fp8_dense.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/fp8_dense.py` |
| 2026-12-05 | [#71884](https://github.com/vllm-project/vllm/pull/71884) | merged | [Refactor] Remove dead code in models | `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/phimoe.py`, `vllm/model_executor/models/phi4mm_audio.py`, `vllm/models/hy_v4/nvidia/moe.py` |
| 2026-12-07 | [#72174](https://github.com/vllm-project/vllm/pull/72174) | merged | [Rust Frontend] Replace the multimodal model tables with a `MultimodalRegistry` | `rust/src/chat/src/multimodal/models/muse_spark.rs` |
| 2026-12-07 | [#62951](https://github.com/vllm-project/vllm/pull/62951) | merged | [Cleanup][Attention] Remove unused slot_mapping from 4 backend metadata classes | `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`, `vllm/model_executor/models/whisper_causal.py`, `vllm/v1/attention/backends/flashinfer.py` |
| 2026-12-07 | [#69187](https://github.com/vllm-project/vllm/pull/69187) | merged | [Test] Run the TRTLLM-Gen MoE tests only on SM10x | `tests/kernels/moe/test_muse_spark_trtllm_moe.py` |
| 2026-12-07 | [#71718](https://github.com/vllm-project/vllm/pull/71718) | merged | [Perf][MoE] Route 256-expert top-8 biased sigmoid with muse_spark_routing | `vllm/model_executor/layers/fused_moe/router/muse_spark_routing.py`, `vllm/models/muse_spark/common/ops/fused_routing.py` |
| 2026-12-07 | [#71024](https://github.com/vllm-project/vllm/pull/71024) | merged | [Spec Decode][PP] Let models declare the dtype of their aux hidden states | `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/amd/model.py` |
| 2026-12-08 | [#72370](https://github.com/vllm-project/vllm/pull/72370) | merged | [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert | `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`, `vllm/models/ergo/nvidia/attention.py`, `vllm/_custom_ops.py` |
| 2026-12-08 | [#72322](https://github.com/vllm-project/vllm/pull/72322) | merged | [ROCm] Bump AITER to v0.1.31.post1 | `tests/kernels/test_muse_spark_rocm_decode_moe.py` |
| 2026-12-08 | [#72653](https://github.com/vllm-project/vllm/pull/72653) | merged | [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups) | `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py` |
| 2026-12-08 | [#68505](https://github.com/vllm-project/vllm/pull/68505) | merged | [Refactor][Quantization] Split FP8 and int8 linear kernels into fp8/ and int8/, drop ScaledMM names | `vllm/models/muse_spark/amd/fp8_dense.py`, `tests/models/test_muse_spark_rocm_fp8_dense.py` |
| 2026-12-09 | [#72275](https://github.com/vllm-project/vllm/pull/72275) | merged | [Rust][Frontend] Match Muse Spark grid-fit ties to the reference | `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |
| 2026-12-10 | [#73273](https://github.com/vllm-project/vllm/pull/73273) | merged | [Recipe] Muse Spark Open: keep prefix caching on for AMD | `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` |
| 2026-12-10 | [#69037](https://github.com/vllm-project/vllm/pull/69037) | merged | [Bugfix][Muse] Keep MegaMoE expert storage across direct weight reloads | `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `tests/kernels/moe/test_muse_spark_trtllm_moe.py` |
| 2026-12-13 | [#71778](https://github.com/vllm-project/vllm/pull/71778) | merged | [ROCm][Muse Spark] Monokernel: compile launchers once, fail-stop on peer timeouts, lower HM / HA fixed costs | `vllm/models/muse_spark/amd/mono/decoder.py`, `vllm/models/muse_spark/amd/mono/kernels/k5m.py`, `tests/models/test_muse_spark_rocm_mono.py` |
| 2026-12-14 | [#71788](https://github.com/vllm-project/vllm/pull/71788) | merged | [ROCm][Muse Spark] Monokernel: FP8 dense weights and FP8 (e4m3) KV cache for the decoder and the DSpark drafter | `tests/models/test_muse_spark_rocm_mono_fp8.py`, `vllm/models/muse_spark/amd/mono/kernels/k3.py`, `vllm/models/muse_spark/amd/mono/decoder.py` |
| 2026-12-14 | [#71458](https://github.com/vllm-project/vllm/pull/71458) | merged | [ROCm] Fit the Muse Spark router's 257-1024 token tile in LDS on Triton 3.9 for ROCm 10.2 | `vllm/models/muse_spark/amd/ops/router_bf16x3.py`, `tests/kernels/test_muse_spark_router_bf16x3.py` |
| 2026-12-17 | [#69574](https://github.com/vllm-project/vllm/pull/69574) | merged | [Quantization][Online] Add `quantization_config.lm_head` and `draft_lm_head` | `vllm/models/muse_spark/amd/dspark.py`, `tests/models/test_muse_spark_rocm_draft_fp8.py`, `vllm/model_executor/models/qwen3_dspark.py` |
| 2026-12-21 | [#75857](https://github.com/vllm-project/vllm/pull/75857) | merged | [Bugfix][Muse Spark] Set _half_elements in AllReduceDualNorm for FlashInfer 0.7.7 | `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` |
| 2026-12-21 | [#74909](https://github.com/vllm-project/vllm/pull/74909) | merged | [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder | `vllm/models/muse_spark/common/omni.py`, `vllm/models/muse_spark/common/vision.py`, `vllm/model_executor/models/mimo_v2_omni.py` |
| 2026-12-21 | [#75217](https://github.com/vllm-project/vllm/pull/75217) | merged | [Rust Frontend] Bump llm-multimodal to 2.0.2 plus the MiniMax-M3 video fix | `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs`, `rust/src/chat/src/multimodal/models/step3_vl/processor.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs` |
| 2026-12-22 | [#70094](https://github.com/vllm-project/vllm/pull/70094) | merged | [Models][LoRA] Support Muse Spark packed attention projections | `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/common/layers.py`, `tests/lora/test_layers.py` |
| 2026-12-22 | [#74430](https://github.com/vllm-project/vllm/pull/74430) | merged | [Bugfix][Distributed] Bound FlashInfer all-reduce rows per input width | `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py` |
| 2026-12-23 | [#76901](https://github.com/vllm-project/vllm/pull/76901) | merged | [Bugfix][Distributed] Use one FlashInfer all-reduce workspace per row size | `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py` |
| 2026-12-23 | [#76246](https://github.com/vllm-project/vllm/pull/76246) | merged | [Rust Frontend] Build the Muse output grammar and label Muse commentary | `rust/src/chat/tests/grammar_replay/Muse-Spark-Open-816B-A42B-Quark-MXFP4.txt` |
| 2026-12-24 | [#77059](https://github.com/vllm-project/vllm/pull/77059) | merged | [Rust Frontend][Multimodal] Stamp Muse Spark clips with their source time | `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` |

## 逐 PR diff 审计卡

### PR #62132 - [Kernel]Add norm fused kernel for Step-5 Preview and Muse Spark Open

- 链接: https://github.com/vllm-project/vllm/pull/62132
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py`, `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`；关联提交 `e56b1603afd9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+2461/-0，可读 patch 2545 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: make_cos_sin_cache, qk_norm_rope_ref, assert_fp8_cache_close, make_case，涉及 `make_cos_sin_cache, qk_norm_rope_ref, assert_fp8_cache_close`；`benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: make_cos_sin_cache, Case, __init__, views，涉及 `make_cos_sin_cache, Case, __init__`；`vllm/_custom_ops.py` modified +110/-0 (110 lines); hunks: -339,6 +339,17 @@ def fused_add_rms_norm(; -2598,6 +2609,105 @@ def reshape_and_cache_flash(; symbols: fused_add_rms_norm, muse_spark_mul_tanh_soft_cap, fused_qk_norm_rope, reshape_and_cache_flash，涉及 `fused_add_rms_norm, muse_spark_mul_tanh_soft_cap, fused_qk_norm_rope`。
- 代码 diff 细节:
  - `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` added +340/-0 (340 lines); hunks: -0,0 +1,340; symbols: make_cos_sin_cache, qk_norm_rope_ref, assert_fp8_cache_close, make_case
  - `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py` added +326/-0 (326 lines); hunks: -0,0 +1,326; symbols: make_cos_sin_cache, Case, __init__, views
  - `vllm/_custom_ops.py` modified +110/-0 (110 lines); hunks: -339,6 +339,17 @@ def fused_add_rms_norm(; -2598,6 +2609,105 @@ def reshape_and_cache_flash(; symbols: fused_add_rms_norm, muse_spark_mul_tanh_soft_cap, fused_qk_norm_rope, reshape_and_cache_flash
- 关键代码摘录:

```diff
diff -- tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py
@@ -0,0 +1,340 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+import torch
+import vllm._custom_ops as ops
+from vllm.platforms import current_platform
diff -- benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py
@@ -0,0 +1,326 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Benchmark the fused Muse-Spark QK-norm + RoPE + KV-insert kernel vs unfused.
+``tuned_us`` forces the cp.async schedule ``fused_qk_norm_rope`` only auto-selects
+on SM 9.0; ``unfused_us`` is what production runs.
+"""
diff -- vllm/_custom_ops.py
@@ -339,6 +339,17 @@ def fused_add_rms_norm(
```

- 提取文件（未人工审阅）:
  - tests: `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` added +340/-0
  - other: `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py` added +326/-0
  - runtime: `vllm/_custom_ops.py` modified +110/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61302 - [Doc] Host model recipes in recipes/

- 链接: https://github.com/vllm-project/vllm/pull/61302
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `b51564864122`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 193 个文件，+44859/-6，可读 patch 45089 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` added +432/-0 (432 lines); hunks: -0,0 +1,432。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` added +432/-0 (432 lines); hunks: -0,0 +1,432
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -0,0 +1,432 @@
+meta:
+  title: "Muse Spark Open"
+  slug: "muse-spark-open-816b-a42b"
+  provider: "Muse (Meta)"
+  description: "Sparse MoE reasoning model with 816B total / 42B active parameters and a 1M-token context, built for long-horizon agentic coding. Native image and video perception
+  date_added: 2026-10-15
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` added +432/-0
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #62622 - [Model][ROCm] Add Muse Spark Open support on ROCm

- 链接: https://github.com/vllm-project/vllm/pull/62622
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`, `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`, `rust/src/chat/src/multimodal/models/muse_spark/resample.rs` 等 36 个文件；关联提交 `6ab6bff1b6c7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 91 个文件，+12799/-234，可读 patch 14112 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply，涉及 `_supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod`；`rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946；`vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError，涉及 `PreprocessConfig, token_patch_height, token_patch_width`；`vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0 (826 lines); hunks: -0,0 +1,826; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment，涉及 `_validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/model.py` added +1164/-0 (1164 lines); hunks: -0,0 +1,1164; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, MuseSparkTorchLinearMethod, apply
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0 (946 lines); hunks: -0,0 +1,946
  - `vllm/models/muse_spark/common/processor.py` added +899/-0 (899 lines); hunks: -0,0 +1,899; symbols: PreprocessConfig, token_patch_height, token_patch_width, NativeVariableSizeImageTransformError
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0 (826 lines); hunks: -0,0 +1,826; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment
  - `vllm/models/muse_spark/common/vision.py` added +783/-0 (783 lines); hunks: -0,0 +1,783; symbols: _precompute_rope_freqs_cis, _get_pixel_shuffle_perm, _downsample_pixel_shuffle, _inv_perm_by_idx
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/model.py
@@ -0,0 +1,1164 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MuseSpark1x text model for AMD ROCm GPUs."""
+import functools
+import math
+from collections.abc import Iterable
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -0,0 +1,946 @@
+// SPDX-License-Identifier: Apache-2.0
+// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+//! MuseSpark1x Omni vision preprocessing for the NaViT encoder.
+//!
+//! Ports the native preprocessing from vLLM's
+//! `models/muse_spark/common/processor.py`:
diff -- vllm/models/muse_spark/common/processor.py
@@ -0,0 +1,899 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/model.py` added +1164/-0; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` added +946/-0; `vllm/models/muse_spark/common/processor.py` added +899/-0; `vllm/models/muse_spark/amd/muse_moe_runner.py` added +826/-0; `vllm/models/muse_spark/common/vision.py` added +783/-0; `rust/src/chat/src/multimodal/models/muse_spark.rs` added +624/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/model.py`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`, `vllm/models/muse_spark/common/processor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #62756 - [Bugfix][ROCm] Muse Spark: apply output multiplier and softcap in compute_logits_local

- 链接: https://github.com/vllm-project/vllm/pull/62756
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_logits_local.py`, `vllm/models/muse_spark/amd/model.py`；关联提交 `3dbf2b6c0c98`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+35/-2，可读 patch 61 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_logits_local.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: test_compute_logits_local_applies_output_transform，涉及 `test_compute_logits_local_applies_output_transform`；`vllm/models/muse_spark/amd/model.py` modified +8/-0 (8 lines); hunks: -1101,6 +1101,14 @@ def compute_logits(; symbols: compute_logits, compute_logits_local, _apply_output_transform，涉及 `compute_logits, compute_logits_local, _apply_output_transform`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_logits_local.py` added +22/-0 (22 lines); hunks: -0,0 +1,22; symbols: test_compute_logits_local_applies_output_transform
  - `vllm/models/muse_spark/amd/model.py` modified +8/-0 (8 lines); hunks: -1101,6 +1101,14 @@ def compute_logits(; symbols: compute_logits, compute_logits_local, _apply_output_transform
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_logits_local.py
@@ -0,0 +1,22 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import torch
+from torch import nn
+from vllm.models.muse_spark.amd.model import MuseSpark1xForCausalLM
+def test_compute_logits_local_applies_output_transform() -> None:
diff -- vllm/models/muse_spark/amd/model.py
@@ -1101,6 +1101,14 @@ def compute_logits(
+        return self._apply_output_transform(logits)
+    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
+        hidden_states = hidden_states.to(self.lm_head.weight.dtype)
+        logits = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
+        return self._apply_output_transform(logits)
+    def _apply_output_transform(self, logits: torch.Tensor) -> torch.Tensor:
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_logits_local.py` added +22/-0
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_logits_local.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #59854 - [Rust Frontend] Refactor rust frontend for latest `llm-multimodal` v1.14 crate

- 链接: https://github.com/vllm-project/vllm/pull/59854
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；关联提交 `aaa67b754ebe`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 15 个文件，+525/-445，可读 patch 1708 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +83/-17 (100 lines); hunks: -26,14 +26,15; -261,13 +262,19 @@ impl ModelProcessorSpec for MuseSparkSpec {；`rust/src/chat/src/multimodal/audio.rs` modified +24/-12 (36 lines); hunks: -88,10 +88,15 @@ mod tests {; -102,7 +107,12 @@ mod tests {；`rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +18/-13 (31 lines); hunks: -25,7 +25,7 @@ use image::{DynamicImage, GenericImageView, RgbImage};; -42,14 +42,14 @@ pub const MUSE_SPARK_IMAGE_STD: [f64; 3] = [0.5; 3];；`rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +11/-11 (22 lines); hunks: -360,12 +360,12 @@ impl VisionPreProcessor for Step3VLProcessor {; -497,18 +497,18 @@ mod tests {。
- 代码 diff 细节:
  - `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +83/-17 (100 lines); hunks: -26,14 +26,15; -261,13 +262,19 @@ impl ModelProcessorSpec for MuseSparkSpec {
  - `rust/src/chat/src/multimodal/audio.rs` modified +24/-12 (36 lines); hunks: -88,10 +88,15 @@ mod tests {; -102,7 +107,12 @@ mod tests {
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +18/-13 (31 lines); hunks: -25,7 +25,7 @@ use image::{DynamicImage, GenericImageView, RgbImage};; -42,14 +42,14 @@ pub const MUSE_SPARK_IMAGE_STD: [f64; 3] = [0.5; 3];
  - `rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +11/-11 (22 lines); hunks: -360,12 +360,12 @@ impl VisionPreProcessor for Step3VLProcessor {; -497,18 +497,18 @@ mod tests {
  - `rust/src/chat/src/multimodal/models/muse_spark/audio.rs` modified +1/-1 (2 lines); hunks: -194,7 +194,7 @@ mod tests {
- 关键代码摘录:

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark.rs
@@ -26,14 +26,15 @@
-use serde_json::{Value, json};
+use serde_json::Value;
-    AudioPreProcessor, EncoderFieldLayouts, FieldLayout, Modality, ModelSpecificValue,
-    PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement, TokenId, VisionPreProcessor,
+    AudioPreProcessor, EncoderFieldLayouts, FieldLayout, FrameSampling, Modality,
+    ModelSpecificValue, PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement, TokenId,
diff -- rust/src/chat/src/multimodal/audio.rs
@@ -88,10 +88,15 @@ mod tests {
+    const INKLING_AUDIO_SOFT_PLACEHOLDER: &str = "<|unused_200053|>";
+    const INKLING_IMAGE_SOFT_PLACEHOLDER: &str = "<|unused_200054|>";
+            // Keep the vision tower enabled so audio gating alone decides
+            // whether the model still resolves multimodal support.
+            "vision_config": {"decoder_dmodel": 6144},
@@ -102,7 +107,12 @@ mod tests {
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -25,7 +25,7 @@ use image::{DynamicImage, GenericImageView, RgbImage};
```

- 提取文件（未人工审阅）:
  - runtime: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +83/-17; `rust/src/chat/src/multimodal/audio.rs` modified +24/-12; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +18/-13; `rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +11/-11; `rust/src/chat/src/multimodal/models/muse_spark/audio.rs` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #62757 - [ROCm][Model] Muse Spark: share one RoPE cache sized by max_model_len

- 链接: https://github.com/vllm-project/vllm/pull/62757
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_shared_rope.py`, `vllm/models/muse_spark/amd/model.py`；关联提交 `b1c66e55450d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+66/-11，可读 patch 132 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_shared_rope.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: test_target_layers_share_fp32_rope_cache，涉及 `test_target_layers_share_fp32_rope_cache`；`vllm/models/muse_spark/amd/model.py` modified +24/-9 (33 lines); hunks: -29,6 +29,7; -488,22 +489,29 @@ def __init__(; symbols: __init__, _qk_norm_rope_kv_insert，涉及 `__init__, _qk_norm_rope_kv_insert`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_shared_rope.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: test_target_layers_share_fp32_rope_cache
  - `vllm/models/muse_spark/amd/model.py` modified +24/-9 (33 lines); hunks: -29,6 +29,7; -488,22 +489,29 @@ def __init__(; symbols: __init__, _qk_norm_rope_kv_insert
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_shared_rope.py
@@ -0,0 +1,38 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from types import SimpleNamespace
+import torch
+from torch import nn
+import vllm.models.muse_spark.amd.model as amd_model
diff -- vllm/models/muse_spark/amd/model.py
@@ -29,6 +29,7 @@
+from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -488,22 +489,29 @@ def __init__(
-        self.rotary_emb = (
-            RotaryEmbedding(
+        self.rotary_emb: RotaryEmbedding | None = None
+        self.shares_rotary_emb = self.use_rope and not is_draft
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_shared_rope.py` added +38/-0
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +24/-9
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_shared_rope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #61879 - [Model] Add Muse Spark Open support

- 链接: https://github.com/vllm-project/vllm/pull/61879
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py`, `tests/kernels/core/test_muse_spark_norms.py`, `tests/kernels/moe/muse_spark_utils.py`, `tests/kernels/moe/test_muse_spark_hopper_marlin_moe.py`, `tests/kernels/moe/test_muse_spark_moe_deployment.py` 等 32 个文件；关联提交 `0f6b26191064`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 50 个文件，+7369/-68，可读 patch 8124 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/model.py` added +1929/-0 (1929 lines); hunks: -0,0 +1,1929; symbols: supports_gated_residual_next_rmsnorm, supports_o_norm_sigmoid_gate, gather_columns, MuseSpark1xColumnShardedStream，涉及 `supports_gated_residual_next_rmsnorm, supports_o_norm_sigmoid_gate, gather_columns`；`vllm/models/muse_spark/nvidia/muse_moe_runner.py` added +890/-0 (890 lines); hunks: -0,0 +1,890; symbols: MuseSparkMoEConfig, __post_init__, uses_modular_all2all, validate_deployment，涉及 `MuseSparkMoEConfig, __post_init__, uses_modular_all2all`；`vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py` added +463/-0 (463 lines); hunks: -0,0 +1,463; symbols: _FinalizeConfig, __init__, _threads_per_row, supported，涉及 `_FinalizeConfig, __init__, _threads_per_row`；`vllm/models/muse_spark/nvidia/mega_moe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: _get_deep_gemm, _shard_padding_mask, MuseSparkMegaMoEExperts, __init__，涉及 `_get_deep_gemm, _shard_padding_mask, MuseSparkMegaMoEExperts`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/model.py` added +1929/-0 (1929 lines); hunks: -0,0 +1,1929; symbols: supports_gated_residual_next_rmsnorm, supports_o_norm_sigmoid_gate, gather_columns, MuseSpark1xColumnShardedStream
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` added +890/-0 (890 lines); hunks: -0,0 +1,890; symbols: MuseSparkMoEConfig, __post_init__, uses_modular_all2all, validate_deployment
  - `vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py` added +463/-0 (463 lines); hunks: -0,0 +1,463; symbols: _FinalizeConfig, __init__, _threads_per_row, supported
  - `vllm/models/muse_spark/nvidia/mega_moe.py` added +379/-0 (379 lines); hunks: -0,0 +1,379; symbols: _get_deep_gemm, _shard_padding_mask, MuseSparkMegaMoEExperts, __init__
  - `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py` added +276/-0 (276 lines); hunks: -0,0 +1,276; symbols: _quantize_nvfp4, _prepare_megamoe_nvfp4_kernel, prepare_megamoe_nvfp4_inputs, _norm_quant_megamoe_nvfp4_kernel
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -0,0 +1,1929 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark HF text decoder with gated FP32 residuals and compressed MoE."""
+import inspect
+import math
+from collections.abc import Iterable
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -0,0 +1,890 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""MuseSpark1x MoE: routing, experts and the post-expert-norm finalize.
+Every expert backend stops after GEMM2 and hands its rows to the finalizer.
+"""
+from dataclasses import dataclass
diff -- vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py
@@ -0,0 +1,463 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/model.py` added +1929/-0; `vllm/models/muse_spark/nvidia/muse_moe_runner.py` added +890/-0; `vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py` added +463/-0; `vllm/models/muse_spark/nvidia/mega_moe.py` added +379/-0; `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py` added +276/-0; `vllm/models/muse_spark/nvidia/ops/cute_dsl/qk_norm.py` added +252/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/muse_spark/nvidia/ops/cute_dsl/moe_finalize_rmsnorm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63651 - [Doc] Update Muse Spark Open

- 链接: https://github.com/vllm-project/vllm/pull/63651
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`；关联提交 `4b1c04e76fe9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+6/-5，可读 patch 46 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +1/-1 (2 lines); hunks: -430,7 +430,7 @@ mod tests {。
- 代码 diff 细节:
  - `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +1/-1 (2 lines); hunks: -430,7 +430,7 @@ mod tests {
- 关键代码摘录:

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark.rs
@@ -430,7 +430,7 @@ mod tests {
-    // Token IDs from the Muse-Spark-1.2 checkpoint's `tokenizer_config.json`.
+    // Token IDs from the Muse Spark Open checkpoint's `tokenizer_config.json`.
```

- 提取文件（未人工审阅）:
  - runtime: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal/models/muse_spark.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63661 - [Rust Frontend] Update multimodal video frames sampling API

- 链接: https://github.com/vllm-project/vllm/pull/63661
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`；关联提交 `d7aa93b378b4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 4 个文件，+23/-23，可读 patch 146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +5/-5 (10 lines); hunks: -290,16 +290,16 @@ impl ModelProcessorSpec for MuseSparkSpec {。
- 代码 diff 细节:
  - `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +5/-5 (10 lines); hunks: -290,16 +290,16 @@ impl ModelProcessorSpec for MuseSparkSpec {
- 关键代码摘录:

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark.rs
@@ -290,16 +290,16 @@ impl ModelProcessorSpec for MuseSparkSpec {
-    fn default_video_sample_fps(&self) -> Option<f32> {
-        Some(processor::DEFAULT_SAMPLING_FPS as f32)
+    fn default_video_sample_fps(&self) -> Option<f64> {
+        Some(processor::DEFAULT_SAMPLING_FPS)
-    fn default_video_sample_fps_with(&self, config: Option<&PreProcessorConfig>) -> Option<f32> {
+    fn default_video_sample_fps_with(&self, config: Option<&PreProcessorConfig>) -> Option<f64> {
```

- 提取文件（未人工审阅）:
  - runtime: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +5/-5
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal/models/muse_spark.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63920 - [Model] Add JIT warmup for Muse Spark NVFP4 MegaMoE input preparation

- 链接: https://github.com/vllm-project/vllm/pull/63920
- 状态/时间: merged / 2026-10-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py`；关联提交 `08d94f0176cd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+48/-4，可读 patch 102 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py` modified +35/-4 (39 lines); hunks: -7,6 +7,10; -193,6 +197,34 @@ def prepare_megamoe_nvfp4_inputs(; symbols: prepare_megamoe_nvfp4_inputs, _norm_quant_megamoe_nvfp4_warmup_inputs, _norm_quant_megamoe_nvfp4_kernel, prepare_megamoe_nvfp4_with_norm，涉及 `prepare_megamoe_nvfp4_inputs, _norm_quant_megamoe_nvfp4_warmup_inputs, _norm_quant_megamoe_nvfp4_kernel`；`vllm/models/muse_spark/nvidia/model.py` modified +13/-0 (13 lines); hunks: -123,6 +123,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -593,6 +594,18 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__，涉及 `supports_o_norm_sigmoid_gate, __init__`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py` modified +35/-4 (39 lines); hunks: -7,6 +7,10; -193,6 +197,34 @@ def prepare_megamoe_nvfp4_inputs(; symbols: prepare_megamoe_nvfp4_inputs, _norm_quant_megamoe_nvfp4_warmup_inputs, _norm_quant_megamoe_nvfp4_kernel, prepare_megamoe_nvfp4_with_norm
  - `vllm/models/muse_spark/nvidia/model.py` modified +13/-0 (13 lines); hunks: -123,6 +123,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -593,6 +594,18 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py
@@ -7,6 +7,10 @@
+from vllm.model_executor.warmup.jit_warmup_triton_helper import (
+    TritonWarmupTensor,
+    triton_kernel_dispatcher_with_warmup,
+)
@@ -193,6 +197,34 @@ def prepare_megamoe_nvfp4_inputs(
+def _norm_quant_megamoe_nvfp4_warmup_inputs(
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -123,6 +123,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+    _norm_quant_megamoe_nvfp4_kernel,
@@ -593,6 +594,18 @@ def __init__(
+            if (
+                self.is_nvfp4_mega_moe
+                and hidden_size == 4096
+                and vllm_config.model_config.dtype == torch.bfloat16
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py` modified +35/-4; `vllm/models/muse_spark/nvidia/model.py` modified +13/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/ops/prepare_megamoe_nvfp4.py`, `vllm/models/muse_spark/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63871 - [Bugfix][Muse] Finalize dummy-loaded MegaMoE weights

- 链接: https://github.com/vllm-project/vllm/pull/63871
- 状态/时间: merged / 2026-10-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `165213f91169`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+100/-4，可读 patch 132 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +10/-0 (10 lines); hunks: -138,6 +138,16 @@ def param(*shape: int, dtype: torch.dtype) -> nn.Parameter:; symbols: param，涉及 `param`；`vllm/models/muse_spark/nvidia/model.py` modified +3/-4 (7 lines); hunks: -1930,13 +1930,12 @@ def interleaved_weights() -> Iterable[tuple[str, torch.T...; symbols: interleaved_weights, process_weights_after_loading，涉及 `interleaved_weights, process_weights_after_loading`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +10/-0 (10 lines); hunks: -138,6 +138,16 @@ def param(*shape: int, dtype: torch.dtype) -> nn.Parameter:; symbols: param
  - `vllm/models/muse_spark/nvidia/model.py` modified +3/-4 (7 lines); hunks: -1930,13 +1930,12 @@ def interleaved_weights() -> Iterable[tuple[str, torch.T...; symbols: interleaved_weights, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -138,6 +138,16 @@ def param(*shape: int, dtype: torch.dtype) -> nn.Parameter:
+            for scale, value in (
+                (self.w13_weight_scale, 1.0),
+                (self.w2_weight_scale, 1.0),
+                (self.w13_weight_scale_2, 1e-3),
+                (self.w2_weight_scale_2, 1e-3),
+                (self.w13_input_scale, 1e-2),
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -1930,13 +1930,12 @@ def interleaved_weights() -> Iterable[tuple[str, torch.Tensor]]:
-        loaded = loader.load_weights(
-            interleaved_weights(), mapper=self.hf_to_vllm_mapper
-        )
+        return loader.load_weights(interleaved_weights(), mapper=self.hf_to_vllm_mapper)
+    def process_weights_after_loading(self) -> None:
-        return loaded
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +10/-0; `vllm/models/muse_spark/nvidia/model.py` modified +3/-4
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64525 - [Model] Support hybrid MegaMoE/TRT-LLM execution for Muse Spark NVFP4

- 链接: https://github.com/vllm-project/vllm/pull/64525
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/ops/prepare_trtllm_nvfp4.py`；关联提交 `262eefc9f2ce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+410/-32，可读 patch 654 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/hybrid_moe.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: _get_decode_workspace, MuseSparkHybridMoEExperts, __init__, finalize_weights，涉及 `_get_decode_workspace, MuseSparkHybridMoEExperts, __init__`；`vllm/models/muse_spark/nvidia/model.py` modified +71/-21 (92 lines); hunks: -106,7 +106,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -494,6 +497,19 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__, forward, _can_fuse_megamoe_inputs，涉及 `supports_o_norm_sigmoid_gate, __init__, forward`；`vllm/models/muse_spark/nvidia/mega_moe.py` modified +73/-4 (77 lines); hunks: -22,6 +22,7; -47,15 +48,40 @@ def _get_deep_gemm():; symbols: _get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask, __init__，涉及 `_get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask`；`vllm/models/muse_spark/nvidia/ops/prepare_trtllm_nvfp4.py` modified +16/-4 (20 lines); hunks: -117,6 +117,8 @@ def norm_quant_trtllm_nvfp4(; -128,10 +130,20 @@ def norm_quant_trtllm_nvfp4(; symbols: norm_quant_trtllm_nvfp4，涉及 `norm_quant_trtllm_nvfp4`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/hybrid_moe.py` added +148/-0 (148 lines); hunks: -0,0 +1,148; symbols: _get_decode_workspace, MuseSparkHybridMoEExperts, __init__, finalize_weights
  - `vllm/models/muse_spark/nvidia/model.py` modified +71/-21 (92 lines); hunks: -106,7 +106,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -494,6 +497,19 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__, forward, _can_fuse_megamoe_inputs
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +73/-4 (77 lines); hunks: -22,6 +22,7; -47,15 +48,40 @@ def _get_deep_gemm():; symbols: _get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask, __init__
  - `vllm/models/muse_spark/nvidia/ops/prepare_trtllm_nvfp4.py` modified +16/-4 (20 lines); hunks: -117,6 +117,8 @@ def norm_quant_trtllm_nvfp4(; -128,10 +130,20 @@ def norm_quant_trtllm_nvfp4(; symbols: norm_quant_trtllm_nvfp4
  - `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +95/-0 (95 lines); hunks: -432,3 +432,98 @@ def test_muse_spark_moe_cudagraph(nvfp4, dist_init, workspa...; symbols: test_muse_spark_moe_cudagraph, test_megamoe_trtllm_weight_layout_matches_native, stage
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/hybrid_moe.py
@@ -0,0 +1,148 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Token-threshold TRT-LLM execution over Muse MegaMoE's shared NVFP4 weights."""
+import functools
+import torch
+from vllm.distributed import get_tensor_model_parallel_world_size
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -106,7 +106,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
-from vllm.models.muse_spark.nvidia.mega_moe import MuseSparkMegaMoEExperts
+from vllm.models.muse_spark.nvidia.mega_moe import (
+    MuseSparkMegaMoEExperts,
+    get_trtllm_token_threshold,
+)
@@ -494,6 +497,19 @@ def __init__(
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -22,6 +22,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/hybrid_moe.py` added +148/-0; `vllm/models/muse_spark/nvidia/model.py` modified +71/-21; `vllm/models/muse_spark/nvidia/mega_moe.py` modified +73/-4; `vllm/models/muse_spark/nvidia/ops/prepare_trtllm_nvfp4.py` modified +16/-4
  - tests: `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +95/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64553 - [Kernel] Add CUDA routing kernel for Muse Spark Open

- 链接: https://github.com/vllm-project/vllm/pull/64553
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_router.py`, `vllm/models/muse_spark/common/ops/fused_routing.py`；关联提交 `36ed4327d2ca`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+546/-1，可读 patch 603 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/ops/fused_routing.py` modified +20/-1 (21 lines); hunks: -1,9 +1,10; -186,6 +187,24 @@ def fused_musespark1x_routing(; symbols: fused_musespark1x_routing，涉及 `fused_musespark1x_routing`；`tests/kernels/moe/test_muse_spark_router.py` modified +131/-0 (131 lines); hunks: -189,3 +189,134 @@ def test_fused_routing_writes_into_preallocated_buffers():; symbols: test_fused_routing_writes_into_preallocated_buffers, _triton_routing_reference, test_cuda_muse_routing_matches_triton, test_cuda_muse_routing_graph_replay，涉及 `test_fused_routing_writes_into_preallocated_buffers, _triton_routing_reference, test_cuda_muse_routing_matches_triton`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/ops/fused_routing.py` modified +20/-1 (21 lines); hunks: -1,9 +1,10; -186,6 +187,24 @@ def fused_musespark1x_routing(; symbols: fused_musespark1x_routing
  - `tests/kernels/moe/test_muse_spark_router.py` modified +131/-0 (131 lines); hunks: -189,3 +189,134 @@ def test_fused_routing_writes_into_preallocated_buffers():; symbols: test_fused_routing_writes_into_preallocated_buffers, _triton_routing_reference, test_cuda_muse_routing_matches_triton, test_cuda_muse_routing_graph_replay
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/ops/fused_routing.py
@@ -1,9 +1,10 @@
-"""Triton kernel for MuseSpark1x's top-k router, one program per token."""
+"""Fused CUDA and Triton kernels for MuseSpark1x's top-k router."""
+from vllm import _custom_ops as ops
@@ -186,6 +187,24 @@ def fused_musespark1x_routing(
+    if (
+        current_platform.is_cuda()
diff -- tests/kernels/moe/test_muse_spark_router.py
@@ -189,3 +189,134 @@ def test_fused_routing_writes_into_preallocated_buffers():
+def _triton_routing_reference(logits, bias, multiplier, scale, eps, padding):
+    from vllm.models.muse_spark.common.ops.fused_routing import _routing_kernel
+    from vllm.platforms import current_platform
+    tokens = logits.shape[0]
+    weights = torch.empty((tokens, 8), device=logits.device)
+    ids = torch.empty((tokens, 8), device=logits.device, dtype=torch.int32)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/ops/fused_routing.py` modified +20/-1
  - tests: `tests/kernels/moe/test_muse_spark_router.py` modified +131/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_router.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64638 - [Perf] Fuse all-gather and norm for Muse Spark hybrid MoE

- 链接: https://github.com/vllm-project/vllm/pull/64638
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `becbaea9f58f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+143/-94，可读 patch 438 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/model.py` modified +53/-27 (80 lines); hunks: -521,8 +521,10 @@ def __init__(; -672,15 +674,20 @@ def fold_router_output_multiplier(self) -> None:; symbols: __init__, fold_router_output_multiplier, shards_pooler, _can_shard_projection，涉及 `__init__, fold_router_output_multiplier, shards_pooler`；`vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +19/-8 (27 lines); hunks: -74,8 +74,11 @@ def use_trtllm(self, num_tokens: int, sp_active: bool) -> bool:; -89,21 +92,27 @@ def prepare_decode_inputs(self, pooled, norm, buffer):; symbols: use_trtllm, prepare_decode_inputs, nvfp4_input_global_scale，涉及 `use_trtllm, prepare_decode_inputs, nvfp4_input_global_scale`；`vllm/models/muse_spark/nvidia/mega_moe.py` modified +11/-15 (26 lines); hunks: -38,6 +38,9; -60,26 +63,19 @@ def _get_deep_gemm():; symbols: _get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask，涉及 `_get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask`；`tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +14/-3 (17 lines); hunks: -22,7 +22,12; -453,9 +458,15 @@ def test_megamoe_trtllm_weight_layout_matches_native(dist_i...; symbols: test_megamoe_trtllm_weight_layout_matches_native，涉及 `test_megamoe_trtllm_weight_layout_matches_native`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/model.py` modified +53/-27 (80 lines); hunks: -521,8 +521,10 @@ def __init__(; -672,15 +674,20 @@ def fold_router_output_multiplier(self) -> None:; symbols: __init__, fold_router_output_multiplier, shards_pooler, _can_shard_projection
  - `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +19/-8 (27 lines); hunks: -74,8 +74,11 @@ def use_trtllm(self, num_tokens: int, sp_active: bool) -> bool:; -89,21 +92,27 @@ def prepare_decode_inputs(self, pooled, norm, buffer):; symbols: use_trtllm, prepare_decode_inputs, nvfp4_input_global_scale
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +11/-15 (26 lines); hunks: -38,6 +38,9; -60,26 +63,19 @@ def _get_deep_gemm():; symbols: _get_deep_gemm, get_trtllm_token_threshold, _shard_padding_mask
  - `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +14/-3 (17 lines); hunks: -22,7 +22,12; -453,9 +458,15 @@ def test_megamoe_trtllm_weight_layout_matches_native(dist_i...; symbols: test_megamoe_trtllm_weight_layout_matches_native
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -521,8 +521,10 @@ def __init__(
-            and not self.use_mega_moe
-            and not self.is_sequence_parallel
+            and (
+                (self.use_hybrid_moe and self.is_nvfp4_mega_moe)
+                or (not self.use_mega_moe and not self.is_sequence_parallel)
+            )
diff -- vllm/models/muse_spark/nvidia/hybrid_moe.py
@@ -74,8 +74,11 @@ def use_trtllm(self, num_tokens: int, sp_active: bool) -> bool:
-    def prepare_decode_inputs(self, pooled, norm, buffer):
-        num_tokens = pooled.shape[0]
+    @property
+    def nvfp4_input_global_scale(self) -> torch.Tensor:
+        return self._input_global_scale
+    def prepare_decode_inputs(self, pooled, norm, buffer, num_tokens: int):
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -38,6 +38,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/model.py` modified +53/-27; `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +19/-8; `vllm/models/muse_spark/nvidia/mega_moe.py` modified +11/-15
  - tests: `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +14/-3
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64357 - [Model Loader] Run the model-level post-load hook once at the end of every load and reload

- 链接: https://github.com/vllm-project/vllm/pull/64357
- 状态/时间: merged / 2026-10-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/model.py`；关联提交 `14a5bb4adcc8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+513/-482，可读 patch 1775 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/deepseek_v4/common/vl_model.py` modified +1/-35 (36 lines); hunks: -79,24 +79,6 @@ def _make_deepseek_v4_vl_weights_mapper(; -203,7 +185,6 @@ def __init__(self, *, vllm_config, prefix: str = "") -> None:; symbols: _make_deepseek_v4_vl_weights_mapper, stream_language_model_first, __init__, _parse_and_validate_image_input，涉及 `_make_deepseek_v4_vl_weights_mapper, stream_language_model_first, __init__`；`vllm/models/deepseek_v41/amd/vl_model.py` modified +1/-13 (14 lines); hunks: -41,7 +41,6; -336,19 +335,8 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading，涉及 `get_mtp_target_hidden_states, load_weights, process_weights_after_loading`；`vllm/models/deepseek_v41/nvidia/vl_model.py` modified +1/-13 (14 lines); hunks: -41,7 +41,6; -315,19 +314,8 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading，涉及 `get_mtp_target_hidden_states, load_weights, process_weights_after_loading`；`vllm/models/deepseek_v41/nvidia/model.py` modified +4/-6 (10 lines); hunks: -1763,8 +1763,10 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor |...; -1779,10 +1781,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading，涉及 `get_mtp_target_hidden_states, load_weights, process_weights_after_loading`。
- 代码 diff 细节:
  - `vllm/models/deepseek_v4/common/vl_model.py` modified +1/-35 (36 lines); hunks: -79,24 +79,6 @@ def _make_deepseek_v4_vl_weights_mapper(; -203,7 +185,6 @@ def __init__(self, *, vllm_config, prefix: str = "") -> None:; symbols: _make_deepseek_v4_vl_weights_mapper, stream_language_model_first, __init__, _parse_and_validate_image_input
  - `vllm/models/deepseek_v41/amd/vl_model.py` modified +1/-13 (14 lines); hunks: -41,7 +41,6; -336,19 +335,8 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading
  - `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +1/-13 (14 lines); hunks: -41,7 +41,6; -315,19 +314,8 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading
  - `vllm/models/deepseek_v41/nvidia/model.py` modified +4/-6 (10 lines); hunks: -1763,8 +1763,10 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor |...; -1779,10 +1781,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch...; symbols: get_mtp_target_hidden_states, load_weights, process_weights_after_loading
  - `vllm/models/deepseek_v4/xpu/model.py` modified +3/-6 (9 lines); hunks: -541,10 +541,6 @@ def _run_mega_moe(; -1367,9 +1363,10 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor |...; symbols: _run_mega_moe, get_mtp_target_hidden_states, load_weights, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- vllm/models/deepseek_v4/common/vl_model.py
@@ -79,24 +79,6 @@ def _make_deepseek_v4_vl_weights_mapper(
-def stream_language_model_first(
-    weights: Iterable[tuple[str, torch.Tensor]],
-) -> Iterable[tuple[str, torch.Tensor]]:
-    """Yield ``language_model.*`` weights as they arrive, then the rest.
-    Keeps the language model's weights in one contiguous group without
-    materializing the stream. Deferred weights are cloned so they do not keep
diff -- vllm/models/deepseek_v41/amd/vl_model.py
@@ -41,7 +41,6 @@
-from vllm.models.deepseek_v4.common.vl_model import stream_language_model_first
@@ -336,19 +335,8 @@ def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
-        # The child finalizes in load_weights, so its weights must reach it as
-        # one contiguous group.
-        mapped = stream_language_model_first(self.hf_to_vllm_mapper.apply(weights))
-        loaded_params = loader.load_weights(mapped)
diff -- vllm/models/deepseek_v41/nvidia/vl_model.py
@@ -41,7 +41,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/deepseek_v4/common/vl_model.py` modified +1/-35; `vllm/models/deepseek_v41/amd/vl_model.py` modified +1/-13; `vllm/models/deepseek_v41/nvidia/vl_model.py` modified +1/-13; `vllm/models/deepseek_v41/nvidia/model.py` modified +4/-6; `vllm/models/deepseek_v4/xpu/model.py` modified +3/-6; `vllm/models/muse_spark/amd/model.py` modified +3/-4
- 验证与风险: runtime 路径改动集中在 `vllm/models/deepseek_v4/common/vl_model.py`, `vllm/models/deepseek_v41/amd/vl_model.py`, `vllm/models/deepseek_v41/nvidia/vl_model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64955 - [Perf][MoE] Fuse padding skipping in grouped and Muse prepared routing

- 链接: https://github.com/vllm-project/vllm/pull/64955
- 状态/时间: merged / 2026-11-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_router.py`, `vllm/models/muse_spark/common/moe.py`, `vllm/models/muse_spark/common/ops/fused_routing.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `2a4792ddcc4b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+303/-87，可读 patch 829 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/moe.py` modified +7/-1 (8 lines); hunks: -65,9 +65,14 @@ def _compute_routing(; -77,6 +82,7 @@ def _compute_routing(; symbols: _compute_routing，涉及 `_compute_routing`；`vllm/models/muse_spark/nvidia/model.py` modified +7/-1 (8 lines); hunks: -61,6 +61,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -953,8 +954,13 @@ def route() -> torch.Tensor | tuple[torch.Tensor, torch.Ten...; symbols: supports_o_norm_sigmoid_gate, route，涉及 `supports_o_norm_sigmoid_gate, route`；`vllm/models/muse_spark/common/ops/fused_routing.py` modified +3/-2 (5 lines); hunks: -115,17 +115,18 @@ def _routing_kernel(; symbols: _routing_kernel，涉及 `_routing_kernel`；`tests/kernels/moe/test_muse_spark_router.py` modified +40/-0 (40 lines); hunks: -191,6 +191,46 @@ def test_fused_routing_writes_into_preallocated_buffers():; symbols: test_fused_routing_writes_into_preallocated_buffers, test_routing_padding_is_zero_with_nonfinite_logits, route, _triton_routing_reference，涉及 `test_fused_routing_writes_into_preallocated_buffers, test_routing_padding_is_zero_with_nonfinite_logits, route`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/moe.py` modified +7/-1 (8 lines); hunks: -65,9 +65,14 @@ def _compute_routing(; -77,6 +82,7 @@ def _compute_routing(; symbols: _compute_routing
  - `vllm/models/muse_spark/nvidia/model.py` modified +7/-1 (8 lines); hunks: -61,6 +61,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -953,8 +954,13 @@ def route() -> torch.Tensor | tuple[torch.Tensor, torch.Ten...; symbols: supports_o_norm_sigmoid_gate, route
  - `vllm/models/muse_spark/common/ops/fused_routing.py` modified +3/-2 (5 lines); hunks: -115,17 +115,18 @@ def _routing_kernel(; symbols: _routing_kernel
  - `tests/kernels/moe/test_muse_spark_router.py` modified +40/-0 (40 lines); hunks: -191,6 +191,46 @@ def test_fused_routing_writes_into_preallocated_buffers():; symbols: test_fused_routing_writes_into_preallocated_buffers, test_routing_padding_is_zero_with_nonfinite_logits, route, _triton_routing_reference
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/moe.py
@@ -65,9 +65,14 @@ def _compute_routing(
+        is_padding: torch.Tensor | None = None,
-            return self._compute_routing_native(router_logits, indices_type)
+            weights, ids = self._compute_routing_native(router_logits, indices_type)
+            if is_padding is not None:
+                weights = weights.masked_fill(is_padding[:, None], 0)
+                ids = ids.masked_fill(is_padding[:, None], -1)
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -61,6 +61,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
@@ -953,8 +954,13 @@ def route() -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
+            # This path calls TRTLLM's routed experts directly, which skip -1.
+            # An SP all-gather can add rows beyond the runner's padding mask.
+            padding = get_moe_padding_mask(num_tokens)
+            if padding is not None and padding.shape[0] != num_tokens:
diff -- vllm/models/muse_spark/common/ops/fused_routing.py
@@ -115,17 +115,18 @@ def _routing_kernel(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/moe.py` modified +7/-1; `vllm/models/muse_spark/nvidia/model.py` modified +7/-1; `vllm/models/muse_spark/common/ops/fused_routing.py` modified +3/-2
  - tests: `tests/kernels/moe/test_muse_spark_router.py` modified +40/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_router.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65045 - [Model] Remove redundant Muse Spark configuration overrides

- 链接: https://github.com/vllm-project/vllm/pull/65045
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/model.py`；关联提交 `b10a8c2c816b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+9/-26，可读 patch 78 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/model.py` modified +9/-26 (35 lines); hunks: -415,10 +415,7 @@ def __init__(; -530,17 +527,13 @@ def __init__(; symbols: __init__, _configure_column_gather，涉及 `__init__, _configure_column_gather`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/model.py` modified +9/-26 (35 lines); hunks: -415,10 +415,7 @@ def __init__(; -530,17 +527,13 @@ def __init__(; symbols: __init__, _configure_column_gather
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -415,10 +415,7 @@ def __init__(
-        self.fp32_router_input = (
-            getattr(config, "muse_spark_fp32_router_input", True)
-            and torch.backends.cuda.matmul.allow_tf32
-        )
+        self.fp32_router_input = torch.backends.cuda.matmul.allow_tf32
@@ -530,17 +527,13 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/model.py` modified +9/-26
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63440 - [ROCm][Perf][Muse Spark] FlyDSL decode monokernel for DSpark verify steps on MI355X (--monokernel)

- 链接: https://github.com/vllm-project/vllm/pull/63440
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`, `tests/models/test_muse_spark_logits_local.py`, `tests/models/test_muse_spark_rocm_mono.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/mono/README.md` 等 14 个文件；关联提交 `be09292f0904`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+8985/-3，可读 patch 9158 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/mono/kernels/k3.py` added +2522/-0 (2522 lines); hunks: -0,0 +1,2522; symbols: bf_tile_load_mma, bf_mma_operand, bf_tile_load, okey，涉及 `bf_tile_load_mma, bf_mma_operand, bf_tile_load`；`vllm/models/muse_spark/amd/mono/kernels/k5.py` added +2389/-0 (2389 lines); hunks: -0,0 +1,2389; symbols: Build, bnd, scratch_layout, peer_layout，涉及 `Build, bnd, scratch_layout`；`vllm/models/muse_spark/amd/mono/decoder.py` added +1018/-0 (1018 lines); hunks: -0,0 +1,1018; symbols: MonoDims, from_config, local_experts, local_kv_heads，涉及 `MonoDims, from_config, local_experts`；`tests/models/test_muse_spark_rocm_mono.py` added +882/-0 (882 lines); hunks: -0,0 +1,882; symbols: _quark_exclude, _checkpoint_config, _vllm_config, checkpoints，涉及 `_quark_exclude, _checkpoint_config, _vllm_config`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/mono/kernels/k3.py` added +2522/-0 (2522 lines); hunks: -0,0 +1,2522; symbols: bf_tile_load_mma, bf_mma_operand, bf_tile_load, okey
  - `vllm/models/muse_spark/amd/mono/kernels/k5.py` added +2389/-0 (2389 lines); hunks: -0,0 +1,2389; symbols: Build, bnd, scratch_layout, peer_layout
  - `vllm/models/muse_spark/amd/mono/decoder.py` added +1018/-0 (1018 lines); hunks: -0,0 +1,1018; symbols: MonoDims, from_config, local_experts, local_kv_heads
  - `tests/models/test_muse_spark_rocm_mono.py` added +882/-0 (882 lines); hunks: -0,0 +1,882; symbols: _quark_exclude, _checkpoint_config, _vllm_config, checkpoints
  - `vllm/models/muse_spark/amd/mono/kernels/k5m.py` added +698/-0 (698 lines); hunks: -0,0 +1,698; symbols: BuildM, build_vllm, scratch_layout, build
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/mono/kernels/k3.py
@@ -0,0 +1,2522 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# mypy: ignore-errors
+# ruff: noqa: B008, E501
+# Vendored from AMD's Muse Spark FlyDSL monokernel kernels (mk/k3.py):
+# SPDX-License-Identifier: MIT
diff -- vllm/models/muse_spark/amd/mono/kernels/k5.py
@@ -0,0 +1,2389 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# mypy: ignore-errors
+# ruff: noqa: B008, E501, SIM102
+# Vendored from AMD's Muse Spark FlyDSL monokernel kernels (mk/k5.py):
+# SPDX-License-Identifier: MIT
diff -- vllm/models/muse_spark/amd/mono/decoder.py
@@ -0,0 +1,1018 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/mono/kernels/k3.py` added +2522/-0; `vllm/models/muse_spark/amd/mono/kernels/k5.py` added +2389/-0; `vllm/models/muse_spark/amd/mono/decoder.py` added +1018/-0; `vllm/models/muse_spark/amd/mono/kernels/k5m.py` added +698/-0; `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` added +678/-0; `vllm/models/muse_spark/amd/mono/kernels/dev.py` added +429/-0
  - tests: `tests/models/test_muse_spark_rocm_mono.py` added +882/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_mono.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65080 - [Bugfix][ROCm] Muse Spark: merge the two process_weights_after_loading hooks

- 链接: https://github.com/vllm-project/vllm/pull/65080
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/model.py`；关联提交 `5689c2790c91`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-3，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/model.py` modified +3/-3 (6 lines); hunks: -1210,10 +1210,10 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading，涉及 `process_weights_after_loading`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/model.py` modified +3/-3 (6 lines); hunks: -1210,10 +1210,10 @@ def process_weights_after_loading(self) -> None:; symbols: process_weights_after_loading
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/model.py
@@ -1210,10 +1210,10 @@ def process_weights_after_loading(self) -> None:
-    def process_weights_after_loading(self) -> None:
-        # quant finalize, which runs between load_weights and this hook.
+        # quant finalize, which runs between load_weights and this hook. The
+        # monokernel also needs the cached coefficients and the folded router
+        # weights from above.
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65140 - [ROCm][CI] Fix Muse Spark RoPE cache leak between tests

- 链接: https://github.com/vllm-project/vllm/pull/65140
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_shared_rope.py`；关联提交 `a487973b6f64`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 13 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_shared_rope.py` modified +2/-0 (2 lines); hunks: -6,10 +6,12; symbols: test_target_layers_share_fp32_rope_cache，涉及 `test_target_layers_share_fp32_rope_cache`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_shared_rope.py` modified +2/-0 (2 lines); hunks: -6,10 +6,12; symbols: test_target_layers_share_fp32_rope_cache
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_shared_rope.py
@@ -6,10 +6,12 @@
+import vllm.model_executor.layers.rotary_embedding as rotary_embedding
+    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_shared_rope.py` modified +2/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_shared_rope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65157 - [Docs] Fix accidental cross-references in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65157
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py`；关联提交 `380c8e438cc7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+12/-11，可读 patch 72 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +4/-4 (8 lines); hunks: -30,8 +30,8; -633,8 +633,8 @@ def vllm_scale_word(scale):; symbols: vllm_scale_word, vllm_desc，涉及 `vllm_scale_word, vllm_desc`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +4/-4 (8 lines); hunks: -30,8 +30,8; -633,8 +633,8 @@ def vllm_scale_word(scale):; symbols: vllm_scale_word, vllm_desc
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/mono/kernels/attn_frag.py
@@ -30,8 +30,8 @@
-[block][2][16][K 64 | V 64] (block 16); the page table is the layer group's block_table
-(int32 [NR][stride]); seq_used = vLLM's seq_lens (int32 [NR], keys incl. the 8 new ones).
+`[block][2][16][K 64 | V 64]` (block 16); the page table is the layer group's block_table
+(int32 `[NR][stride]`); seq_used = vLLM's seq_lens (int32 [NR], keys incl. the 8 new ones).
@@ -633,8 +633,8 @@ def vllm_scale_word(scale):
-    kv_cache the layer's [block][2][16][128] bf16 view (block stride = kv_cache.stride(0)), block_table int32
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64692 - [Model Loader] Refill weight-derived tensors in place on every post-load rerun

- 链接: https://github.com/vllm-project/vllm/pull/64692
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `tests/models/test_muse_spark_logits_local.py`, `vllm/models/muse_spark/common/layers.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`；关联提交 `26d198bd56ae`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 74 个文件，+1140/-274，可读 patch 2624 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +44/-20 (64 lines); hunks: -58,7 +58,7; -412,18 +412,31 @@ def _effective_weight(; symbols: _effective_weight, _norm_weight, process_weights_after_loading, _finalize_chunk，涉及 `_effective_weight, _norm_weight, process_weights_after_loading`；`vllm/models/deepseek_v4/amd/model.py` modified +25/-12 (37 lines); hunks: -73,6 +73,7; -394,10 +395,12 @@ def __init__(; symbols: __init__, _get_quant_method, prepare_heterogeneous_shared_expert, routed_scales，涉及 `__init__, _get_quant_method, prepare_heterogeneous_shared_expert`；`vllm/models/muse_spark/nvidia/model.py` modified +10/-9 (19 lines); hunks: -437,14 +437,16 @@ def __init__(; -653,14 +655,13 @@ def finalize_mega_moe_weights(self) -> None:; symbols: __init__, finalize_mega_moe_weights, fold_router_output_multiplier, _load_router_weight，涉及 `__init__, finalize_mega_moe_weights, fold_router_output_multiplier`；`tests/models/test_muse_spark_logits_local.py` modified +18/-0 (18 lines); hunks: -5,6 +5,9; -22,3 +25,18 @@ def test_compute_logits_local_applies_output_transform() -> N...; symbols: test_compute_logits_local_applies_output_transform, test_residual_coefficients_refilled_in_place，涉及 `test_compute_logits_local_applies_output_transform, test_residual_coefficients_refilled_in_place`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +44/-20 (64 lines); hunks: -58,7 +58,7; -412,18 +412,31 @@ def _effective_weight(; symbols: _effective_weight, _norm_weight, process_weights_after_loading, _finalize_chunk
  - `vllm/models/deepseek_v4/amd/model.py` modified +25/-12 (37 lines); hunks: -73,6 +73,7; -394,10 +395,12 @@ def __init__(; symbols: __init__, _get_quant_method, prepare_heterogeneous_shared_expert, routed_scales
  - `vllm/models/muse_spark/nvidia/model.py` modified +10/-9 (19 lines); hunks: -437,14 +437,16 @@ def __init__(; -653,14 +655,13 @@ def finalize_mega_moe_weights(self) -> None:; symbols: __init__, finalize_mega_moe_weights, fold_router_output_multiplier, _load_router_weight
  - `tests/models/test_muse_spark_logits_local.py` modified +18/-0 (18 lines); hunks: -5,6 +5,9; -22,3 +25,18 @@ def test_compute_logits_local_applies_output_transform() -> N...; symbols: test_compute_logits_local_applies_output_transform, test_residual_coefficients_refilled_in_place
  - `vllm/models/muse_spark/common/layers.py` modified +4/-3 (7 lines); hunks: -13,6 +13,7; -263,12 +264,12 @@ def coefficients(; symbols: coefficients, materialize_coefficients
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -58,7 +58,7 @@
-from vllm.model_executor.utils import replace_parameter
+from vllm.model_executor.utils import refill_derived, replace_parameter
@@ -412,18 +412,31 @@ def _effective_weight(
-            norm = self._norm
-            if norm.has_weight:
-                weight = norm.weight.detach()
diff -- vllm/models/deepseek_v4/amd/model.py
@@ -73,6 +73,7 @@
+from vllm.model_executor.utils import refill_derived
@@ -394,10 +395,12 @@ def __init__(
-        self.register_buffer("shared_w1", None, persistent=False)
-        self.register_buffer("shared_w2", None, persistent=False)
-        self.register_buffer("shared_w1_scale", None, persistent=False)
-        self.register_buffer("shared_w2_scale", None, persistent=False)
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -437,14 +437,16 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +44/-20; `vllm/models/deepseek_v4/amd/model.py` modified +25/-12; `vllm/models/muse_spark/nvidia/model.py` modified +10/-9; `vllm/models/muse_spark/common/layers.py` modified +4/-3; `vllm/models/kimi_k3/nvidia/model.py` modified +6/-0
  - tests: `tests/models/test_muse_spark_logits_local.py` modified +18/-0; `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +25/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_logits_local.py`, `tests/kernels/moe/test_muse_spark_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64096 - [KV Connector][Spec Decode] Support lookahead block hashes in KV connectors

- 链接: https://github.com/vllm-project/vllm/pull/64096
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_mono.py`；关联提交 `75be1384286d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 38 个文件，+1746/-168，可读 patch 3332 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_mono.py` modified +2/-0 (2 lines); hunks: -410,6 +410,8 @@ def tiny_model(checkpoints):; symbols: tiny_model，涉及 `tiny_model`；`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` modified +79/-40 (119 lines); hunks: -111,9 +111,8 @@ class GroupOffloadConfig(NamedTuple):; -235,9 +234,7 @@ def from_spec(; symbols: GroupOffloadConfig, load_window_size_in_chunks, from_spec, storable_chunks，涉及 `GroupOffloadConfig, load_window_size_in_chunks, from_spec`；`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` modified +69/-8 (77 lines); hunks: -102,7 +102,10 @@ def _partial_tail_non_mamba_puts(; -206,10 +209,12 @@ def __init__(; symbols: _partial_tail_non_mamba_puts, __init__, bind_gpu_block_pool, build_connector_meta，涉及 `_partial_tail_non_mamba_puts, __init__, bind_gpu_block_pool`；`vllm/v1/simple_kv_offload/manager.py` modified +43/-6 (49 lines); hunks: -27,7 +27,6; -80,6 +79,7 @@ class BlockStoreMeta:; symbols: BlockStoreMeta, __init__, _select_eager_blocks_to_store，涉及 `BlockStoreMeta, __init__, _select_eager_blocks_to_store`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_mono.py` modified +2/-0 (2 lines); hunks: -410,6 +410,8 @@ def tiny_model(checkpoints):; symbols: tiny_model
  - `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` modified +79/-40 (119 lines); hunks: -111,9 +111,8 @@ class GroupOffloadConfig(NamedTuple):; -235,9 +234,7 @@ def from_spec(; symbols: GroupOffloadConfig, load_window_size_in_chunks, from_spec, storable_chunks
  - `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` modified +69/-8 (77 lines); hunks: -102,7 +102,10 @@ def _partial_tail_non_mamba_puts(; -206,10 +209,12 @@ def __init__(; symbols: _partial_tail_non_mamba_puts, __init__, bind_gpu_block_pool, build_connector_meta
  - `vllm/v1/simple_kv_offload/manager.py` modified +43/-6 (49 lines); hunks: -27,7 +27,6; -80,6 +79,7 @@ class BlockStoreMeta:; symbols: BlockStoreMeta, __init__, _select_eager_blocks_to_store
  - `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py` modified +26/-5 (31 lines); hunks: -840,8 +840,10 @@ def _handle_request(self, req_meta: ReqMeta):; -1118,9 +1120,21 @@ def _handle_request(self, req_meta: ReqMeta):; symbols: _handle_request, _close_ended_store_requests
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -410,6 +410,8 @@ def tiny_model(checkpoints):
+            # A preceding CPU test may have populated the shared RoPE cache.
+            lm.to(device)
diff -- vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
@@ -111,9 +111,8 @@ class GroupOffloadConfig(NamedTuple):
-    # True for EAGLE/MTP draft-model attention groups. The trailing chunk
-    # of these groups is volatile and lacks a stable hash, so it must
-    # be excluded from store and load scheduling.
+    # True for EAGLE/MTP draft-model attention groups. Connectors using legacy
+    # hashes exclude their trailing chunk from store and load scheduling.
@@ -235,9 +234,7 @@ def from_spec(
diff -- vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py
@@ -102,7 +102,10 @@ def _partial_tail_non_mamba_puts(
-        prompt_tokens, hash_block_size, coord.use_eagle
+        prompt_tokens,
+        hash_block_size,
+        coord.use_eagle,
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_mono.py` modified +2/-0
  - runtime: `vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py` modified +79/-40; `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/scheduler.py` modified +69/-8; `vllm/v1/simple_kv_offload/manager.py` modified +43/-6; `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py` modified +26/-5; `vllm/distributed/kv_transfer/kv_connector/v1/offloading/events.py` modified +26/-0; `vllm/config/vllm.py` modified +16/-6
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_mono.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63204 - [Refactor][ROCm][MoE] Let each AiterExperts subclass own its AITER call args

- 链接: https://github.com/vllm-project/vllm/pull/63204
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `7ff48230e702`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+369/-182，可读 patch 794 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-0 (2 lines); hunks: -531,12 +531,14 @@ def apply(; symbols: apply，涉及 `apply`；`tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +4/-0 (4 lines); hunks: -24,6 +24,8; -635,7 +637,9 @@ def _run() -> torch.Tensor:; symbols: _run，涉及 `_run`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-0 (2 lines); hunks: -531,12 +531,14 @@ def apply(; symbols: apply
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +4/-0 (4 lines); hunks: -24,6 +24,8; -635,7 +637,9 @@ def _run() -> torch.Tensor:; symbols: _run
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -531,12 +531,14 @@ def apply(
+            quant_method=self._AITER_QUANT_METHOD,
+            **self._extra_fused_moe_kwargs(),
diff -- tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py
@@ -24,6 +24,8 @@
+    derive_aiter_quant_method,
+    mxfp4_w4a16_extra_kwargs,
@@ -635,7 +637,9 @@ def _run() -> torch.Tensor:
+        quant_method=derive_aiter_quant_method(quant_config),
+        **mxfp4_w4a16_extra_kwargs(quant_config, config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-0
  - tests: `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65206 - [Bugfix][Model] Share one RoPE cache across Muse Spark NVIDIA layers

- 链接: https://github.com/vllm-project/vllm/pull/65206
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_nvidia_shared_rope.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `866bccf0835b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+72/-9，可读 patch 141 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_nvidia_shared_rope.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_target_layers_share_fp32_rope_cache，涉及 `test_target_layers_share_fp32_rope_cache`；`vllm/models/muse_spark/nvidia/model.py` modified +21/-9 (30 lines); hunks: -69,6 +69,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -1152,22 +1153,29 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__，涉及 `supports_o_norm_sigmoid_gate, __init__`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_nvidia_shared_rope.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: test_target_layers_share_fp32_rope_cache
  - `vllm/models/muse_spark/nvidia/model.py` modified +21/-9 (30 lines); hunks: -69,6 +69,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -1152,22 +1153,29 @@ def __init__(; symbols: supports_o_norm_sigmoid_gate, __init__
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_nvidia_shared_rope.py
@@ -0,0 +1,47 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from types import SimpleNamespace
+import torch
+from torch import nn
+import vllm.model_executor.layers.rotary_embedding as rotary_embedding
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -69,6 +69,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -1152,22 +1153,29 @@ def __init__(
-        self.rotary_emb = (
-            RotaryEmbedding(
+        # get_rope caches by key, so target layers share one fp32 table.
+        self.rotary_emb: RotaryEmbedding | None = None
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_nvidia_shared_rope.py` added +47/-0
  - runtime: `vllm/models/muse_spark/nvidia/model.py` modified +21/-9
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_nvidia_shared_rope.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65125 - [Bugfix][Spec Decode] Muse Spark DSpark: initialize _context_kv_proj so the draft loads

- 链接: https://github.com/vllm-project/vllm/pull/65125
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/transformers_utils/test_muse_spark_config.py`；关联提交 `bf45b38f0d68`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+45/-5，可读 patch 89 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/transformers_utils/test_muse_spark_config.py` modified +42/-5 (47 lines); hunks: -10,7 +10,13; -88,7 +94,7 @@ def test_dspark_config_loads(tmp_path, mode):; symbols: test_dspark_config_loads, test_dspark_speculative_config_preserves_architecture, _dspark_speculative_config，涉及 `test_dspark_config_loads, test_dspark_speculative_config_preserves_architecture, _dspark_speculative_config`；`vllm/models/muse_spark/common/dspark.py` modified +3/-0 (3 lines); hunks: -152,6 +152,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tests/transformers_utils/test_muse_spark_config.py` modified +42/-5 (47 lines); hunks: -10,7 +10,13; -88,7 +94,7 @@ def test_dspark_config_loads(tmp_path, mode):; symbols: test_dspark_config_loads, test_dspark_speculative_config_preserves_architecture, _dspark_speculative_config
  - `vllm/models/muse_spark/common/dspark.py` modified +3/-0 (3 lines); hunks: -152,6 +152,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tests/transformers_utils/test_muse_spark_config.py
@@ -10,7 +10,13 @@
-from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
+from vllm.config import (
+    ModelConfig,
+    ParallelConfig,
+    SpeculativeConfig,
+    VllmConfig,
diff -- vllm/models/muse_spark/common/dspark.py
@@ -152,6 +152,9 @@ def __init__(
+        # Context K/V is projected in _project_muse_context_kv, never by the
+        # parent's MXFP8 context projection.
+        self._context_kv_proj = None
```

- 提取文件（未人工审阅）:
  - tests: `tests/transformers_utils/test_muse_spark_config.py` modified +42/-5
  - runtime: `vllm/models/muse_spark/common/dspark.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `tests/transformers_utils/test_muse_spark_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64077 - [Perf] Muse Spark Open Specialized Decode: Optimized GB300 Decode (1.5x)

- 链接: https://github.com/vllm-project/vllm/pull/64077
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/model_state.py`, `vllm/models/muse_spark/nvidia/specialized_decode/__init__.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/__init__.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/__init__.py` 等 41 个文件；关联提交 `ba9a98b88121`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 42 个文件，+19555/-18，可读 patch 19744 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` added +1818/-0 (1818 lines); hunks: -0,0 +1,1818; symbols: _values, _pair, _ld_u16, _ld_volatile_b32_or，涉及 `_values, _pair, _ld_u16`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` added +1792/-0 (1792 lines); hunks: -0,0 +1,1792; symbols: _asm, _words, _unpack, _ir，涉及 `_asm, _words, _unpack`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` added +1704/-0 (1704 lines); hunks: -0,0 +1,1704; symbols: _qf, _store_qf, _read_qf, _load_rows，涉及 `_qf, _store_qf, _read_qf`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/moe/tail.py` added +1172/-0 (1172 lines); hunks: -0,0 +1,1172; symbols: _NormFinalizePublishDeviceKernel, __init__, __call__, kernel，涉及 `_NormFinalizePublishDeviceKernel, __init__, __call__`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` added +1818/-0 (1818 lines); hunks: -0,0 +1,1818; symbols: _values, _pair, _ld_u16, _ld_volatile_b32_or
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` added +1792/-0 (1792 lines); hunks: -0,0 +1,1792; symbols: _asm, _words, _unpack, _ir
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` added +1704/-0 (1704 lines); hunks: -0,0 +1,1704; symbols: _qf, _store_qf, _read_qf, _load_rows
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/moe/tail.py` added +1172/-0 (1172 lines); hunks: -0,0 +1,1172; symbols: _NormFinalizePublishDeviceKernel, __init__, __call__, kernel
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` added +1150/-0 (1150 lines); hunks: -0,0 +1,1150; symbols: _Partial, _norm_unsupported, _connection_unsupported, _constants
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py
@@ -0,0 +1,1818 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""CuTe DSL kernels of the fused DSpark Markov sampling loop.
+Per draft step the Markov w2 GEMV runs unchanged, then ``markov_step``
+(bias, output transform, cache store, Gumbel block argmax, and in the row's
+last block the final argmax, token and next w1 row). With a vocab-parallel w2
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py
@@ -0,0 +1,1792 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team
+# The PTX primitives, launch helpers and Lamport stage constants are adapted
+# from FlashInfer (flashinfer/comm/mnnvl_cutedsl/cute_dsl_primitives.py,
+# runtime.py and kernel_ll/device_kernels.py,
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py
@@ -0,0 +1,1704 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` added +1818/-0; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` added +1792/-0; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` added +1704/-0; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/moe/tail.py` added +1172/-0; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` added +1150/-0; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py` added +1116/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65438 - [Model] Optimize Muse Spark GEMM and communication-norm fusion

- 链接: https://github.com/vllm-project/vllm/pull/65438
- 状态/时间: merged / 2026-11-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py`, `vllm/models/muse_spark/nvidia/ops/mnnvl_fusions.py`；关联提交 `ef9339e64d45`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+673/-32，可读 patch 942 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` added +393/-0 (393 lines); hunks: -0,0 +1,393; symbols: DualNormConstants, _AllReduceDualNormKernel, __init__, __call__，涉及 `DualNormConstants, _AllReduceDualNormKernel, __init__`；`vllm/models/muse_spark/nvidia/model.py` modified +141/-20 (161 lines); hunks: -66,6 +66,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -82,8 +83,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; symbols: supports_o_norm_sigmoid_gate, _all_gather_norm_residual_then_norm，涉及 `supports_o_norm_sigmoid_gate, _all_gather_norm_residual_then_norm`；`vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +57/-7 (64 lines); hunks: -1,6 +1,6; -36,7 +36,7 @@ class MuseSparkHybridMoEExperts(MuseSparkMegaMoEExperts):; symbols: MuseSparkHybridMoEExperts, __init__, finalize_weights, use_trtllm，涉及 `MuseSparkHybridMoEExperts, __init__, finalize_weights`；`vllm/models/muse_spark/nvidia/mega_moe.py` modified +22/-5 (27 lines); hunks: -51,11 +51,12 @@ def _get_deep_gemm():; -122,9 +123,8 @@ def __init__(; symbols: _get_deep_gemm, __init__, finalize_weights, sf_to_kernel_layout，涉及 `_get_deep_gemm, __init__, finalize_weights`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` added +393/-0 (393 lines); hunks: -0,0 +1,393; symbols: DualNormConstants, _AllReduceDualNormKernel, __init__, __call__
  - `vllm/models/muse_spark/nvidia/model.py` modified +141/-20 (161 lines); hunks: -66,6 +66,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -82,8 +83,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; symbols: supports_o_norm_sigmoid_gate, _all_gather_norm_residual_then_norm
  - `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +57/-7 (64 lines); hunks: -1,6 +1,6; -36,7 +36,7 @@ class MuseSparkHybridMoEExperts(MuseSparkMegaMoEExperts):; symbols: MuseSparkHybridMoEExperts, __init__, finalize_weights, use_trtllm
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +22/-5 (27 lines); hunks: -51,11 +51,12 @@ def _get_deep_gemm():; -122,9 +123,8 @@ def __init__(; symbols: _get_deep_gemm, __init__, finalize_weights, sf_to_kernel_layout
  - `vllm/models/muse_spark/nvidia/ops/mnnvl_fusions.py` modified +20/-0 (20 lines); hunks: -82,6 +82,26 @@ def create() -> Any:; symbols: create, maybe_create_all_reduce_dual_norm, maybe_create_all_gather_norm_quant
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py
@@ -0,0 +1,393 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""One-shot LL all-reduce fused into the gated residual and the next RMSNorm.
+Every rank multicasts its full ``[M, H]`` BF16 partial sum into slot
+``[stage, rank]`` of each rank's mailbox. The consumer sums the TP slots in
+rank order (so every rank gets the same FP32 row) and runs the same dual norm
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -66,6 +66,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+    UnquantizedLinearMethod,
@@ -82,8 +83,10 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+    can_sp_all_gather_matmul,
+    sp_all_gather_matmul,
@@ -125,6 +128,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+    maybe_create_all_reduce_dual_norm,
diff -- vllm/models/muse_spark/nvidia/hybrid_moe.py
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` added +393/-0; `vllm/models/muse_spark/nvidia/model.py` modified +141/-20; `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +57/-7; `vllm/models/muse_spark/nvidia/mega_moe.py` modified +22/-5; `vllm/models/muse_spark/nvidia/ops/mnnvl_fusions.py` modified +20/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65517 - [Bugfix][ROCm][MoE] Fix tkw1 rejecting count-free expert metadata, rename AITER QuantMethod

- 链接: https://github.com/vllm-project/vllm/pull/65517
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `2ced9ceb97f3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+191/-122，可读 patch 657 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-1 (2 lines); hunks: -531,7 +531,7 @@ def apply(; symbols: apply，涉及 `apply`；`tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +2/-2 (4 lines); hunks: -24,7 +24,7; -637,7 +637,7 @@ def _run() -> torch.Tensor:; symbols: _run，涉及 `_run`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-1 (2 lines); hunks: -531,7 +531,7 @@ def apply(; symbols: apply
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +2/-2 (4 lines); hunks: -24,7 +24,7; -637,7 +637,7 @@ def _run() -> torch.Tensor:; symbols: _run
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -531,7 +531,7 @@ def apply(
-            quant_method=self._AITER_QUANT_METHOD,
+            quant_type=self._AITER_QUANT_TYPE,
diff -- tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py
@@ -24,7 +24,7 @@
-    derive_aiter_quant_method,
+    derive_aiter_quant_type,
@@ -637,7 +637,7 @@ def _run() -> torch.Tensor:
-        quant_method=derive_aiter_quant_method(quant_config),
+        quant_type=derive_aiter_quant_type(quant_config),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-1
  - tests: `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64528 - [Misc] Bump ruff to v0.17.2 and enable UP032, UP042, B007, F403 and F405

- 链接: https://github.com/vllm-project/vllm/pull/64528
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/mono/kernels/k3.py`；关联提交 `690364833e80`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 286 个文件，+1345/-954，可读 patch 5976 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/mono/kernels/k3.py` modified +2/-2 (4 lines); hunks: -323,8 +323,8 @@ def o_gate(xv, gv):; symbols: o_gate，涉及 `o_gate`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/mono/kernels/k3.py` modified +2/-2 (4 lines); hunks: -323,8 +323,8 @@ def o_gate(xv, gv):; symbols: o_gate
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/mono/kernels/k3.py
@@ -323,8 +323,8 @@ def o_gate(xv, gv):
-    sig = lambda x: fx.Float32(1.0) / (
-        fx.Float32(1.0) + hw_exp2(x * fx.Float32(-LOG2E))
+    sig = lambda x: (
+        fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(x * fx.Float32(-LOG2E)))
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/mono/kernels/k3.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/mono/kernels/k3.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #49459 - [Model Loader] Remove per-load completeness checks

- 链接: https://github.com/vllm-project/vllm/pull/49459
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `a34565bc7736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+212/-1003，可读 patch 2184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-88 (89 lines); hunks: -587,15 +587,6 @@ def get_fused_moe_quant_config(; -639,15 +630,6 @@ def get_fused_moe_quant_config(; symbols: get_fused_moe_quant_config, process_weights_after_loading, MuseSparkQuarkOCPMXFusedMoE，涉及 `get_fused_moe_quant_config, process_weights_after_loading, MuseSparkQuarkOCPMXFusedMoE`；`tests/models/test_muse_spark_rocm_loading.py` modified +0/-35 (35 lines); hunks: -16,8 +16,6; -162,39 +160,6 @@ def _individual_quark_expert_weights(; symbols: _individual_quark_expert_weights, test_quark_expert_weight_audit_accepts_fragmented_loader_calls, test_quark_expert_weight_audit_rejects_missing_tensor, test_quark_expert_weight_audit_rejects_duplicate_across_loader_calls，涉及 `_individual_quark_expert_weights, test_quark_expert_weight_audit_accepts_fragmented_loader_calls, test_quark_expert_weight_audit_rejects_missing_tensor`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-88 (89 lines); hunks: -587,15 +587,6 @@ def get_fused_moe_quant_config(; -639,15 +630,6 @@ def get_fused_moe_quant_config(; symbols: get_fused_moe_quant_config, process_weights_after_loading, MuseSparkQuarkOCPMXFusedMoE
  - `tests/models/test_muse_spark_rocm_loading.py` modified +0/-35 (35 lines); hunks: -16,8 +16,6; -162,39 +160,6 @@ def _individual_quark_expert_weights(; symbols: _individual_quark_expert_weights, test_quark_expert_weight_audit_accepts_fragmented_loader_calls, test_quark_expert_weight_audit_rejects_missing_tensor, test_quark_expert_weight_audit_rejects_duplicate_across_loader_calls
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -587,15 +587,6 @@ def get_fused_moe_quant_config(
-    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
-        loaded_slots = getattr(layer, "_quark_expert_loaded_slots", None)
-        if loaded_slots is not None:
-            _validate_quark_expert_weights(
-                loaded_slots, layer.moe_config.num_logical_experts
-            )
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -16,8 +16,6 @@
-    _track_quark_expert_weights,
-    _validate_quark_expert_weights,
@@ -162,39 +160,6 @@ def _individual_quark_expert_weights(
-def test_quark_expert_weight_audit_accepts_fragmented_loader_calls() -> None:
-    weights = _individual_quark_expert_weights(3)
-    loaded: set[tuple[str, str, int]] = set()
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +1/-88
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +0/-35
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63373 - [Core] Remove Model Runner V1

- 链接: https://github.com/vllm-project/vllm/pull/63373
- 状态/时间: merged / 2026-11-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/transformers_utils/test_muse_spark_config.py`, `vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py`；关联提交 `aac1b2a4f36e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 435 个文件，+1693/-40769，可读 patch 44400 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/kimi_k3/amd/specialized_decode/runtime/__init__.py` modified +0/-5 (5 lines); hunks: -217,11 +217,6 @@ def unsupported(vllm_config) -> list[str]:; symbols: unsupported，涉及 `unsupported`；`vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2 (2 lines); hunks: -166,8 +166,6 @@ def unsupported(vllm_config) -> str | None:; symbols: unsupported，涉及 `unsupported`；`vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2 (2 lines); hunks: -105,8 +105,6 @@ def unsupported(vllm_config) -> str | None:; symbols: unsupported，涉及 `unsupported`；`vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +0/-1 (1 lines); hunks: -83,7 +83,6 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; symbols: unsupported，涉及 `unsupported`。
- 代码 diff 细节:
  - `vllm/models/kimi_k3/amd/specialized_decode/runtime/__init__.py` modified +0/-5 (5 lines); hunks: -217,11 +217,6 @@ def unsupported(vllm_config) -> list[str]:; symbols: unsupported
  - `vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2 (2 lines); hunks: -166,8 +166,6 @@ def unsupported(vllm_config) -> str | None:; symbols: unsupported
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2 (2 lines); hunks: -105,8 +105,6 @@ def unsupported(vllm_config) -> str | None:; symbols: unsupported
  - `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +0/-1 (1 lines); hunks: -83,7 +83,6 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:; symbols: unsupported
  - `vllm/v1/sample/logits_processor/__init__.py` removed +0/-368 (368 lines); hunks: -1,368 +0,0; symbols: _load_logitsprocs_plugins, _load_logitsprocs_by_fqcns, _load_custom_logitsprocs, build_logitsprocs
- 关键代码摘录:

```diff
diff -- vllm/models/kimi_k3/amd/specialized_decode/runtime/__init__.py
@@ -217,11 +217,6 @@ def unsupported(vllm_config) -> list[str]:
-        # the model state hooks build the executor and bind it to each KV cache
-        (
-            not vllm_config.use_v2_model_runner,
-            "the V1 model runner (set VLLM_USE_V2_MODEL_RUNNER=1)",
-        ),
diff -- vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py
@@ -166,8 +166,6 @@ def unsupported(vllm_config) -> str | None:
-        # The runner's ModelState hooks build the executor and prepare the KV layouts.
-        (not vllm_config.use_v2_model_runner, "the V1 model runner"),
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py
@@ -105,8 +105,6 @@ def unsupported(vllm_config) -> str | None:
-        # The runner's ModelState hooks build the executor and bind the KV caches.
-        (not vllm_config.use_v2_model_runner, "the V1 model runner"),
diff -- vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py
@@ -83,7 +83,6 @@ def unsupported(vllm_config: VllmConfig) -> list[str]:
-        "Model Runner V2": vllm_config.use_v2_model_runner,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/kimi_k3/amd/specialized_decode/runtime/__init__.py` modified +0/-5; `vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/__init__.py` modified +0/-2; `vllm/models/deepseek_v41/nvidia/specialized_decode/__init__.py` modified +0/-1; `vllm/v1/sample/logits_processor/__init__.py` removed +0/-368
  - tests: `tests/transformers_utils/test_muse_spark_config.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/transformers_utils/test_muse_spark_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66334 - [Model] Muse Spark Open Cleanup

- 链接: https://github.com/vllm-project/vllm/pull/66334
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`, `rust/src/chat/src/multimodal/models/muse_spark/transform.rs`, `tests/kernels/core/test_muse_spark_norms.py` 等 57 个文件；关联提交 `c3a347a54865`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 69 个文件，+430/-457，可读 patch 3031 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/model.py` modified +85/-87 (172 lines); hunks: -92,12 +92,12 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -110,16 +110,16 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; symbols: supports_o_norm_sigmoid_gate, gather_columns, MuseSpark1xColumnShardedStream, MuseSparkColumnShardedStream，涉及 `supports_o_norm_sigmoid_gate, gather_columns, MuseSpark1xColumnShardedStream`；`vllm/models/muse_spark/amd/model.py` modified +66/-68 (134 lines); hunks: -1,6 +1,6; -42,16 +42,16; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, apply, MuseSpark1xMoE，涉及 `_supports_router_bf16x3_device, norm_residual_then_norm, apply`；`vllm/models/muse_spark/amd/muse_moe_runner.py` modified +28/-28 (56 lines); hunks: -1,6 +1,6; -56,10 +56,10; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_fp8_deployment, __init__，涉及 `_validate_tp_post_norm_deployment, validate_bf16_deployment, validate_fp8_deployment`；`vllm/transformers_utils/configs/muse_spark.py` modified +18/-37 (55 lines); hunks: -12,7 +12,7; -25,7 +25,7 @@ def to_dict(self) -> dict[str, Any]:; symbols: _SubConfigArgs, _update, to_dict, MoEArgs，涉及 `_SubConfigArgs, _update, to_dict`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/model.py` modified +85/-87 (172 lines); hunks: -92,12 +92,12 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -110,16 +110,16 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; symbols: supports_o_norm_sigmoid_gate, gather_columns, MuseSpark1xColumnShardedStream, MuseSparkColumnShardedStream
  - `vllm/models/muse_spark/amd/model.py` modified +66/-68 (134 lines); hunks: -1,6 +1,6; -42,16 +42,16; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, apply, MuseSpark1xMoE
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +28/-28 (56 lines); hunks: -1,6 +1,6; -56,10 +56,10; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_fp8_deployment, __init__
  - `vllm/transformers_utils/configs/muse_spark.py` modified +18/-37 (55 lines); hunks: -12,7 +12,7; -25,7 +25,7 @@ def to_dict(self) -> dict[str, Any]:; symbols: _SubConfigArgs, _update, to_dict, MoEArgs
  - `vllm/models/muse_spark/common/layers.py` modified +18/-18 (36 lines); hunks: -1,6 +1,6; -42,7 +42,7 @@ def calculate_gain_center(; symbols: calculate_gain_center, MuseSpark1xRMSNorm, MuseSparkRMSNorm, supports_fused_kernel
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -92,12 +92,12 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
-    MuseSpark1xNormPreservingResidualConnection,
-    MuseSpark1xQKVOGateParallelLinear,
-    MuseSpark1xResidualConnection,
-    MuseSpark1xResidualStream,
-    MuseSpark1xRMSNorm,
-    MuseSpark1xRMSNormWithInputScale,
diff -- vllm/models/muse_spark/amd/model.py
@@ -1,6 +1,6 @@
-"""MuseSpark1x text model for AMD ROCm GPUs."""
+"""Muse Spark text model for AMD ROCm GPUs."""
@@ -42,16 +42,16 @@
-    MuseSpark1xNormPreservingResidualConnection,
-    MuseSpark1xQKVOGateParallelLinear,
-    MuseSpark1xResidualConnection,
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -1,6 +1,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/model.py` modified +85/-87; `vllm/models/muse_spark/amd/model.py` modified +66/-68; `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +28/-28; `vllm/transformers_utils/configs/muse_spark.py` modified +18/-37; `vllm/models/muse_spark/common/layers.py` modified +18/-18; `vllm/models/muse_spark/common/omni.py` modified +11/-11
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +11/-11
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py`, `tests/kernels/moe/muse_spark_utils.py`, `tests/kernels/moe/test_muse_spark_moe_finalize.py`, `tests/kernels/moe/test_muse_spark_router.py`, `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` 等 64 个文件；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`；`vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +74/-74 (148 lines); hunks: -2,24 +2,24; -108,7 +108,7 @@ def _ld_u16(address: Int64, predicate: Int32, *, loc=None, i...; symbols: _ld_u16, _ld_volatile_b32_or, _load_words, _store_words，涉及 `_ld_u16, _ld_volatile_b32_or, _load_words`；`vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +64/-64 (128 lines); hunks: -2,22 +2,22; -93,8 +93,8 @@ class _Partial(NamedTuple):; symbols: _Partial, _norm_unsupported, _connection_unsupported，涉及 `_Partial, _norm_unsupported, _connection_unsupported`。
- 代码 diff 细节:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +74/-74 (148 lines); hunks: -2,24 +2,24; -108,7 +108,7 @@ def _ld_u16(address: Int64, predicate: Int32, *, loc=None, i...; symbols: _ld_u16, _ld_volatile_b32_or, _load_words, _store_words
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +64/-64 (128 lines); hunks: -2,22 +2,22; -93,8 +93,8 @@ class _Partial(NamedTuple):; symbols: _Partial, _norm_unsupported, _connection_unsupported
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +49/-49 (98 lines); hunks: -16,8 +16,8; -108,7 +108,7 @@ def _ordered(text, constraints, operands, loc, ip, result=No...; symbols: _ordered, _clobbered, pack_bf16x2_rn, bf16x2_to_f32x2
- 关键代码摘录:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -6,10 +6,10 @@
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
-E routed experts and top-k (``MoeBuild``: the target's 384 / 6, the DSpark
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
+E routed experts and top-k (`MoeBuild`: the target's 384 / 6, the DSpark
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/deepseek_v4/amd/mono/stages/moe.py
@@ -4,11 +4,11 @@
-to the reduced output (its TP all-reduce in-kernel, ``allreduce``).
+to the reduced output (its TP all-reduce in-kernel, `allreduce`).
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py
@@ -2,24 +2,24 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +74/-74; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +64/-64; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +49/-49; `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +48/-48
- 验证与风险: runtime 路径改动集中在 `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66177 - [Spec Decode][PP] Centralize auxiliary hidden-state relay

- 链接: https://github.com/vllm-project/vllm/pull/66177
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `b936e1427f8c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+360/-156，可读 patch 933 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/kimi_k3/nvidia/model.py` modified +0/-3 (3 lines); hunks: -1224,8 +1224,6 @@ def forward(; -1323,7 +1321,6 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/models/minimax_m3/nvidia/model.py` modified +0/-3 (3 lines); hunks: -1571,8 +1571,6 @@ def forward(; -1632,7 +1630,6 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/models/deepseek_v4/nvidia/model.py` modified +0/-2 (2 lines); hunks: -997,7 +997,6 @@ def forward(; -1057,7 +1056,6 @@ def forward(; symbols: forward，涉及 `forward`；`vllm/models/minimax_m3/amd/model.py` modified +0/-2 (2 lines); hunks: -1914,7 +1914,6 @@ def forward(; -1954,7 +1953,6 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `vllm/models/kimi_k3/nvidia/model.py` modified +0/-3 (3 lines); hunks: -1224,8 +1224,6 @@ def forward(; -1323,7 +1321,6 @@ def forward(; symbols: forward
  - `vllm/models/minimax_m3/nvidia/model.py` modified +0/-3 (3 lines); hunks: -1571,8 +1571,6 @@ def forward(; -1632,7 +1630,6 @@ def forward(; symbols: forward
  - `vllm/models/deepseek_v4/nvidia/model.py` modified +0/-2 (2 lines); hunks: -997,7 +997,6 @@ def forward(; -1057,7 +1056,6 @@ def forward(; symbols: forward
  - `vllm/models/minimax_m3/amd/model.py` modified +0/-2 (2 lines); hunks: -1914,7 +1914,6 @@ def forward(; -1954,7 +1953,6 @@ def forward(; symbols: forward
  - `vllm/models/muse_spark/amd/model.py` modified +0/-2 (2 lines); hunks: -963,7 +963,6 @@ def forward( # type: ignore[override]; -1002,7 +1001,6 @@ def forward( # type: ignore[override]; symbols: forward
- 关键代码摘录:

```diff
diff -- vllm/models/kimi_k3/nvidia/model.py
@@ -1224,8 +1224,6 @@ def forward(
-        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
@@ -1323,7 +1321,6 @@ def forward(
-        aux_hidden_states = remote_aux + aux_hidden_states
diff -- vllm/models/minimax_m3/nvidia/model.py
@@ -1571,8 +1571,6 @@ def forward(
-        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
@@ -1632,7 +1630,6 @@ def forward(
-        aux_hidden_states = remote_aux + aux_hidden_states
diff -- vllm/models/deepseek_v4/nvidia/model.py
@@ -997,7 +997,6 @@ def forward(
-        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
@@ -1057,7 +1056,6 @@ def forward(
-        aux_hidden_states = remote_aux + aux_hidden_states
diff -- vllm/models/minimax_m3/amd/model.py
@@ -1914,7 +1914,6 @@ def forward(
-        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/kimi_k3/nvidia/model.py` modified +0/-3; `vllm/models/minimax_m3/nvidia/model.py` modified +0/-3; `vllm/models/deepseek_v4/nvidia/model.py` modified +0/-2; `vllm/models/minimax_m3/amd/model.py` modified +0/-2; `vllm/models/muse_spark/amd/model.py` modified +0/-2; `vllm/models/muse_spark/nvidia/model.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/kimi_k3/nvidia/model.py`, `vllm/models/minimax_m3/nvidia/model.py`, `vllm/models/deepseek_v4/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `benchmarks/kernels/benchmark_muse_spark_qknorm_rope_kv_insert.py`, `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`, `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` 等 111 个文件；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66139 - [Model][Quantization] Muse Spark: online FP8 routed experts (fp8_per_channel) on Hopper

- 链接: https://github.com/vllm-project/vllm/pull/66139
- 状态/时间: merged / 2026-11-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/muse_spark_utils.py`, `tests/kernels/moe/test_muse_spark_fp8_moe.py`, `vllm/models/muse_spark/nvidia/model.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`；关联提交 `24edda7de3bd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+330/-7，可读 patch 430 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +93/-3 (96 lines); hunks: -32,10 +32,14; -55,9 +59,22; symbols: _finalize_chunk, _attach_post_expert_finalize, _setup_kernel, _reject_direct_reload，涉及 `_finalize_chunk, _attach_post_expert_finalize, _setup_kernel`；`vllm/models/muse_spark/nvidia/model.py` modified +8/-1 (9 lines); hunks: -70,6 +70,9 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -1969,8 +1972,12 @@ class MuseSparkForCausalLM(LlamaForCausalLM, SupportsLoRA...; symbols: supports_o_norm_sigmoid_gate, MuseSparkForCausalLM，涉及 `supports_o_norm_sigmoid_gate, MuseSparkForCausalLM`；`tests/kernels/moe/test_muse_spark_fp8_moe.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _online_config, test_moe_only_config_resolves_experts_to_fp8_per_channel, _norm, test_ignored_experts_stay_bf16，涉及 `_online_config, test_moe_only_config_resolves_experts_to_fp8_per_channel, _norm`；`tests/kernels/moe/muse_spark_utils.py` modified +15/-3 (18 lines); hunks: -16,6 +16,7; -42,14 +43,17 @@ def nvfp4_quant_config() -> ModelOptNvFp4Config:; symbols: nvfp4_quant_config, make_runner，涉及 `nvfp4_quant_config, make_runner`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +93/-3 (96 lines); hunks: -32,10 +32,14; -55,9 +59,22; symbols: _finalize_chunk, _attach_post_expert_finalize, _setup_kernel, _reject_direct_reload
  - `vllm/models/muse_spark/nvidia/model.py` modified +8/-1 (9 lines); hunks: -70,6 +70,9 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -1969,8 +1972,12 @@ class MuseSparkForCausalLM(LlamaForCausalLM, SupportsLoRA...; symbols: supports_o_norm_sigmoid_gate, MuseSparkForCausalLM
  - `tests/kernels/moe/test_muse_spark_fp8_moe.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _online_config, test_moe_only_config_resolves_experts_to_fp8_per_channel, _norm, test_ignored_experts_stay_bf16
  - `tests/kernels/moe/muse_spark_utils.py` modified +15/-3 (18 lines); hunks: -16,6 +16,7; -42,14 +43,17 @@ def nvfp4_quant_config() -> ModelOptNvFp4Config:; symbols: nvfp4_quant_config, make_runner
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -32,10 +32,14 @@
+from vllm.model_executor.layers.fused_moe.modular_kernel import (
+    FusedMoEActivationFormat,
+)
+from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
@@ -55,9 +59,22 @@
+from vllm.model_executor.layers.quantization.online.base import (
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -70,6 +70,9 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+from vllm.model_executor.layers.quantization.online.base import (
+    OnlineQuantizationConfig,
+)
@@ -1969,8 +1972,12 @@ class MuseSparkForCausalLM(LlamaForCausalLM, SupportsLoRA, MixtureOfExperts):
+        OnlineQuantizationConfig,
+    )
diff -- tests/kernels/moe/test_muse_spark_fp8_moe.py
@@ -0,0 +1,214 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +93/-3; `vllm/models/muse_spark/nvidia/model.py` modified +8/-1
  - tests: `tests/kernels/moe/test_muse_spark_fp8_moe.py` added +214/-0; `tests/kernels/moe/muse_spark_utils.py` modified +15/-3
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_fp8_moe.py`, `tests/kernels/moe/muse_spark_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66203 - [Doc][Recipe] Muse Spark Open: DSpark + specialized decode mode; gate Kimi-K3.1 low-latency decode off AMD

- 链接: https://github.com/vllm-project/vllm/pull/66203
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `54b29e254bf6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+57/-13，可读 patch 105 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +57/-13 (70 lines); hunks: -4,7 +4,7 @@ meta:; -13,6 +13,7 @@ meta:。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +57/-13 (70 lines); hunks: -4,7 +4,7 @@ meta:; -13,6 +13,7 @@ meta:
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-10-23
+  date_updated: 2026-11-07
@@ -13,6 +13,7 @@ meta:
+    nvidia: default
@@ -88,6 +89,32 @@ features:
+      # A DSpark mode, not a feature: it serves only verify steps and needs
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +57/-13
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #66764 - [Perf][Muse Spark] Fuse DSpark draft norms and Markov sampling on NVIDIA

- 链接: https://github.com/vllm-project/vllm/pull/66764
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/test_muse_spark_markov.py`, `tests/transformers_utils/test_muse_spark_config.py`, `vllm/models/muse_spark/__init__.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/nvidia/dspark.py` 等 7 个文件；关联提交 `595b1514e837`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+896/-42，可读 patch 1164 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/dspark.py` added +385/-0 (385 lines); hunks: -0,0 +1,385; symbols: MuseSparkDSparkDecoderLayer, __init__, forward, MuseSparkDSparkModel，涉及 `MuseSparkDSparkDecoderLayer, __init__, forward`；`vllm/models/muse_spark/nvidia/dspark.py` renamed +130/-28 (158 lines); hunks: -1,6 +1,6; -9,8 +9,8; symbols: _keep_column_parallel_fc, _uses_specialized_decode, _draft_logits_values, forward，涉及 `_keep_column_parallel_fc, _uses_specialized_decode, _draft_logits_values`；`vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov_chain.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: MarkovChain, __init__, run, build_markov_chain，涉及 `MarkovChain, __init__, run`；`vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +83/-4 (87 lines); hunks: -45,6 +45,7; -55,7 +56,7; symbols: _norm_params, build_context_norms, _stock_rope, __init__，涉及 `_norm_params, build_context_norms, _stock_rope`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/dspark.py` added +385/-0 (385 lines); hunks: -0,0 +1,385; symbols: MuseSparkDSparkDecoderLayer, __init__, forward, MuseSparkDSparkModel
  - `vllm/models/muse_spark/nvidia/dspark.py` renamed +130/-28 (158 lines); hunks: -1,6 +1,6; -9,8 +9,8; symbols: _keep_column_parallel_fc, _uses_specialized_decode, _draft_logits_values, forward
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov_chain.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: MarkovChain, __init__, run, build_markov_chain
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +83/-4 (87 lines); hunks: -45,6 +45,7; -55,7 +56,7; symbols: _norm_params, build_context_norms, _stock_rope, __init__
  - `vllm/models/muse_spark/__init__.py` modified +7/-1 (8 lines); hunks: -7,12 +7,18
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -0,0 +1,385 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Dense Muse Spark DSpark draft model for AMD ROCm GPUs."""
+from collections.abc import Iterable
+from copy import copy
+import torch
diff -- vllm/models/muse_spark/nvidia/dspark.py
@@ -1,6 +1,6 @@
-"""Dense Muse Spark DSpark draft model for CUDA and ROCm."""
+"""Dense Muse Spark DSpark draft model for NVIDIA GPUs."""
@@ -9,8 +9,8 @@
-from vllm.compilation.decorators import support_torch_compile
-from vllm.config import VllmConfig
+from vllm.compilation.decorators import ignore_torch_compile
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov_chain.py
@@ -0,0 +1,152 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/dspark.py` added +385/-0; `vllm/models/muse_spark/nvidia/dspark.py` renamed +130/-28; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov_chain.py` added +152/-0; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +83/-4; `vllm/models/muse_spark/__init__.py` modified +7/-1
  - tests: `tests/kernels/test_muse_spark_markov.py` added +99/-0; `tests/transformers_utils/test_muse_spark_config.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/test_muse_spark_markov.py`, `tests/transformers_utils/test_muse_spark_config.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #66986 - [Bugfix][Muse Spark] Avoid the FlashInfer Cake PDL race in gated_residual_rmsnorm

- 链接: https://github.com/vllm-project/vllm/pull/66986
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/ops/fused_rmsnorm.py`；关联提交 `1c7637504238`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+8/-2，可读 patch 31 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +8/-2 (10 lines); hunks: -13,7 +13,7; -280,7 +280,12 @@ def fused_rmsnorm_fwd(; symbols: supports_gated_residual_rmsnorm, fused_rmsnorm_fwd，涉及 `supports_gated_residual_rmsnorm, fused_rmsnorm_fwd`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +8/-2 (10 lines); hunks: -13,7 +13,7; -280,7 +280,12 @@ def fused_rmsnorm_fwd(; symbols: supports_gated_residual_rmsnorm, fused_rmsnorm_fwd
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/ops/fused_rmsnorm.py
@@ -13,7 +13,7 @@
-    def supports_gated_residual_rmsnorm(*_args: object) -> bool:
+    def supports_gated_residual_rmsnorm(*_args: object, **_kwargs: object) -> bool:
@@ -280,7 +280,12 @@ def fused_rmsnorm_fwd(
-        and supports_gated_residual_rmsnorm(x, residual_stream, w, alpha, beta)
+        # Cake's PDL programs read `branch` before griddepcontrol.wait and can
+        # emit NaN; use CuTe until https://github.com/flashinfer-ai/flashinfer/issues/9343
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +8/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/common/ops/fused_rmsnorm.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63724 - [ROCm][Perf][Muse Spark] Enable the bf16x3 router GEMM on gfx942

- 链接: https://github.com/vllm-project/vllm/pull/63724
- 状态/时间: merged / 2026-11-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/ops/router_bf16x3.py`；关联提交 `783abce9b3a2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+31/-8，可读 patch 82 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +28/-5 (33 lines); hunks: -5,13 +5,15; -20,10 +22,31; symbols: _device_configs, _config, supports_router_bf16x3，涉及 `_device_configs, _config, supports_router_bf16x3`；`vllm/models/muse_spark/amd/model.py` modified +3/-3 (6 lines); hunks: -94,9 +94,10 @@ def _supports_router_bf16x3_device() -> bool:; -294,7 +295,6 @@ def fold_router_output_multiplier(self) -> None:; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, fold_router_output_multiplier，涉及 `_supports_router_bf16x3_device, norm_residual_then_norm, fold_router_output_multiplier`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +28/-5 (33 lines); hunks: -5,13 +5,15; -20,10 +22,31; symbols: _device_configs, _config, supports_router_bf16x3
  - `vllm/models/muse_spark/amd/model.py` modified +3/-3 (6 lines); hunks: -94,9 +94,10 @@ def _supports_router_bf16x3_device() -> bool:; -294,7 +295,6 @@ def fold_router_output_multiplier(self) -> None:; symbols: _supports_router_bf16x3_device, norm_residual_then_norm, fold_router_output_multiplier
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/ops/router_bf16x3.py
@@ -5,13 +5,15 @@
+import functools
-# (max tokens, BLOCK_M, BLOCK_N, BLOCK_K, splits, num_warps), tuned on MI350X
-# for the Muse router shape (N=256, K=8192).
-_CONFIGS = (
+# (max tokens, BLOCK_M, BLOCK_N, BLOCK_K, splits, num_warps) for the Muse router
+# shape (N=256, K=8192), tuned on MI350X (CDNA4, gfx950).
diff -- vllm/models/muse_spark/amd/model.py
@@ -94,9 +94,10 @@ def _supports_router_bf16x3_device() -> bool:
-    from vllm.platforms.rocm import on_gfx950
+    from vllm.platforms.rocm import get_cdna_version
-    return on_gfx950()
+    # Tile tables exist for CDNA3 (gfx942) and CDNA4 (gfx950).
+    return get_cdna_version() in (3, 4)
@@ -294,7 +295,6 @@ def fold_router_output_multiplier(self) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +28/-5; `vllm/models/muse_spark/amd/model.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/ops/router_bf16x3.py`, `vllm/models/muse_spark/amd/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67071 - [Doc][Tests] Stop setting `gpu_memory_utilization` in most extensible KV cache cases

- 链接: https://github.com/vllm-project/vllm/pull/67071
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `3b95523ed904`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 153 个文件，+199/-462，可读 patch 2952 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +0/-4 (4 lines); hunks: -139,8 +139,6 @@ variants:; -159,8 +157,6 @@ variants:；`vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM，涉及 `LLM`；`vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization，涉及 `CacheConfig, device_memory_utilization`；`vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len，涉及 `_auto_fit_max_model_len`。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +0/-4 (4 lines); hunks: -139,8 +139,6 @@ variants:; -159,8 +157,6 @@ variants:
  - `vllm/entrypoints/llm.py` modified +4/-0 (4 lines); hunks: -110,6 +110,10 @@ class LLM(; symbols: LLM
  - `vllm/config/cache.py` modified +8/-1 (9 lines); hunks: -224,7 +224,14 @@ class CacheConfig:; symbols: CacheConfig, device_memory_utilization
  - `vllm/v1/core/kv_cache_planning.py` modified +7/-2 (9 lines); hunks: -1498,14 +1498,19 @@ def _auto_fit_max_model_len(; symbols: _auto_fit_max_model_len
  - `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2 (3 lines); hunks: -202,8 +202,7 @@ def _dummy_pooler_run_task(; symbols: _dummy_pooler_run_task, dummy_pooler_run
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -139,8 +139,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.95"
@@ -159,8 +157,6 @@ variants:
-          - "--gpu-memory-utilization"
-          - "0.90"
diff -- vllm/entrypoints/llm.py
@@ -110,6 +110,10 @@ class LLM(
+            With the extensible KV cache (the default on CUDA and ROCm), leave
+            it unset unless the GPU is shared with other processes or
+            something else needs memory that vLLM does not measure; see the
+            "GPU Memory Utilization" section of the optimization guide.
diff -- vllm/config/cache.py
@@ -224,7 +224,14 @@ class CacheConfig:
-    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`."""
+    memory) and 0.92 otherwise; see `resolved_gpu_memory_utilization`.
+    With the extensible KV cache (the default on CUDA and ROCm), leave this
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +0/-4
  - runtime: `vllm/entrypoints/llm.py` modified +4/-0; `vllm/config/cache.py` modified +8/-1; `vllm/v1/core/kv_cache_planning.py` modified +7/-2; `vllm/v1/worker/gpu/pool/pooling_runner.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `vllm/entrypoints/llm.py`, `vllm/config/cache.py`, `vllm/v1/core/kv_cache_planning.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67085 - [Refactor] Remove dead code models

- 链接: https://github.com/vllm-project/vllm/pull/67085
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`；关联提交 `c674476e2d47`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1/-461，可读 patch 568 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-149 (149 lines); hunks: -147,50 +147,6 @@ def load_global_u32x4(; -206,55 +162,6 @@ def load_global_u32x2(pointer: cute.Pointer, *, loc=None, i...; symbols: load_global_u32x4, load_global_u32, load_global_u32_predicated, load_global_u32x2，涉及 `load_global_u32x4, load_global_u32, load_global_u32_predicated`；`vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` modified +0/-14 (14 lines); hunks: -200,20 +200,6 @@ def situ(g: Float32, u: Float32, beta_lb: Float32, inv_beta...; symbols: situ, shared_situ, bits_float，涉及 `situ, shared_situ, bits_float`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-149 (149 lines); hunks: -147,50 +147,6 @@ def load_global_u32x4(; -206,55 +162,6 @@ def load_global_u32x2(pointer: cute.Pointer, *, loc=None, i...; symbols: load_global_u32x4, load_global_u32, load_global_u32_predicated, load_global_u32x2
  - `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` modified +0/-14 (14 lines); hunks: -200,20 +200,6 @@ def situ(g: Float32, u: Float32, beta_lb: Float32, inv_beta...; symbols: situ, shared_situ, bits_float
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py
@@ -147,50 +147,6 @@ def load_global_u32x4(
-@dsl_user_op
-def load_global_u32(pointer: cute.Pointer, *, loc=None, ip=None) -> Uint32:
-    address = pointer.toint(loc=loc, ip=ip)
-    return Uint32(
-        _asm(
-            T.i32(),
diff -- vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py
@@ -200,20 +200,6 @@ def situ(g: Float32, u: Float32, beta_lb: Float32, inv_beta: Float32, inv_lb: Fl
-@cute.jit
-def shared_situ(gate, up, beta, inverse_beta, linear_beta, inverse_linear_beta):
-    denominator = Float32(1) + cute.math.exp(-gate, fastmath=False)
-    sigmoid = Float32(0)
-    if denominator != Float32(float("inf")):
-        sigmoid = Float32(reciprocal64(Float64(denominator)))
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-149; `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py` modified +0/-14
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/glm5next/nvidia/specialized_decode/cutedsl/primitives.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67269 - [Recipe] Enable Muse Spark MegaMoE and B300 specialized decode

- 链接: https://github.com/vllm-project/vllm/pull/67269
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `9573fb500efc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+33/-22，可读 patch 113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +33/-22 (55 lines); hunks: -4,7 +4,7 @@ meta:; -95,10 +95,11 @@ features:。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +33/-22 (55 lines); hunks: -4,7 +4,7 @@ meta:; -95,10 +95,11 @@ features:
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-11-07
+  date_updated: 2026-11-13
@@ -95,10 +95,11 @@ features:
-        description: "Low-concurrency decode path: DSpark verify steps run on fused persistent kernels, other steps on the regular path. Needs the Tensor + Expert Parallel strateg
+        description: "Low-concurrency decode path: DSpark verify steps run on fused persistent kernels, other steps on the regular path. Needs the Tensor + Expert Parallel strateg
+          b300: supported
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +33/-22
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #61452 - [Core][KV Cache] Move KV cache allocation policy out of KVCacheSpecs (RFC #42449 part 2)

- 链接: https://github.com/vllm-project/vllm/pull/61452
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py`；关联提交 `43c1db8c9f30`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 290 个文件，+6665/-8195，可读 patch 32121 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_mono.py` modified +3/-3 (6 lines); hunks: -385,7 +385,7 @@ def tiny_model(checkpoints):; -428,8 +428,8 @@ def tiny_model(checkpoints):; symbols: tiny_model，涉及 `tiny_model`；`tests/models/test_muse_spark_rocm_loading.py` modified +2/-2 (4 lines); hunks: -248,7 +248,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; -273,7 +273,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers，涉及 `test_aiter_kv_workspace_only_for_cache_readers`；`vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment，涉及 `MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec`；`vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__，涉及 `forward, create_whisper_attention_backend_with_block_pooling, __init__`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_mono.py` modified +3/-3 (6 lines); hunks: -385,7 +385,7 @@ def tiny_model(checkpoints):; -428,8 +428,8 @@ def tiny_model(checkpoints):; symbols: tiny_model
  - `tests/models/test_muse_spark_rocm_loading.py` modified +2/-2 (4 lines); hunks: -248,7 +248,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; -273,7 +273,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers
  - `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10 (53 lines); hunks: -13,7 +13,8; -76,11 +77,18 @@ def get_prefill_checkpoint_alignment(self) -> int | None:; symbols: MambaBase, get_prefill_checkpoint_alignment, get_kv_cache_spec, get_kv_cache_checkpoint_alignment
  - `vllm/model_executor/models/whisper_causal.py` modified +15/-21 (36 lines); hunks: -38,7 +38,8; -125,7 +126,6 @@ def forward(self, x: torch.Tensor) -> torch.Tensor:; symbols: forward, create_whisper_attention_backend_with_block_pooling, __init__
  - `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11 (34 lines); hunks: -387,26 +387,26 @@ def prepare_attn(; -718,7 +718,7 @@ def prepare(desc: BatchExecutionDescriptor) -> None:; symbols: prepare_attn, prepare, _agree_across_dp, _init_replay_attn_groups
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -385,7 +385,7 @@ def tiny_model(checkpoints):
-    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
+    from vllm.v1.kv_cache_interface import AttentionSpec
@@ -428,8 +428,8 @@ def tiny_model(checkpoints):
-                "full": FullAttentionSpec(**kv),
-                "swa": SlidingWindowSpec(**kv, sliding_window=2048),
+                "full": AttentionSpec(**kv),
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -248,7 +248,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(
-    from vllm.v1.kv_cache_interface import FullAttentionSpec
+    from vllm.v1.kv_cache_interface import AttentionSpec
@@ -273,7 +273,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(
-    spec = FullAttentionSpec(
+    spec = AttentionSpec(
diff -- vllm/model_executor/layers/mamba/abstract.py
@@ -13,7 +13,8 @@
-from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_mono.py` modified +3/-3; `tests/models/test_muse_spark_rocm_loading.py` modified +2/-2
  - runtime: `vllm/model_executor/layers/mamba/abstract.py` modified +43/-10; `vllm/model_executor/models/whisper_causal.py` modified +15/-21; `vllm/models/deepseek_v41/nvidia/model_state.py` modified +23/-11; `vllm/models/kimi_k3/nvidia/gqa_draft.py` modified +19/-15; `vllm/models/inkling/amd/attention.py` modified +12/-15; `vllm/models/inkling/nvidia/attention.py` modified +12/-15
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_mono.py`, `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #64822 - [Perf][Model] Muse vision encoders: no GPU CPU syncs, build Glimmer's vision prep once per call

- 链接: https://github.com/vllm-project/vllm/pull/64822
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/vision.py`；关联提交 `63e75b2093c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+464/-140，可读 patch 774 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/vision.py` modified +27/-26 (53 lines); hunks: -8,6 +8,7; -27,6 +28,7; symbols: _precompute_rope_freqs_cis, _get_sparse_attention_perm, _seqlens_to_cu_seqlens, NaViTAttention，涉及 `_precompute_rope_freqs_cis, _get_sparse_attention_perm, _seqlens_to_cu_seqlens`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/vision.py` modified +27/-26 (53 lines); hunks: -8,6 +8,7; -27,6 +28,7; symbols: _precompute_rope_freqs_cis, _get_sparse_attention_perm, _seqlens_to_cu_seqlens, NaViTAttention
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/vision.py
@@ -8,6 +8,7 @@
+import numpy as np
@@ -27,6 +28,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -128,21 +130,18 @@ def _get_sparse_attention_perm(
-    device: torch.device,
-) -> tuple[torch.Tensor, torch.Tensor, int]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/vision.py` modified +27/-26
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/common/vision.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #66051 - [ROCm][Muse Spark] DSpark Markov sampling with one launch a round (--monokernel)

- 链接: https://github.com/vllm-project/vllm/pull/66051
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/models/amd/test_muse_spark_fused_markov.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/amd/ops/fused_markov.py`；关联提交 `7f855f605892`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+614/-0，可读 patch 668 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/ops/fused_markov.py` added +349/-0 (349 lines); hunks: -0,0 +1,349; symbols: _markov_round_kernel, _markov_last_kernel, _scratch, _why_not，涉及 `_markov_round_kernel, _markov_last_kernel, _scratch`；`tests/kernels/models/amd/test_muse_spark_fused_markov.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: _MarkovW2, __init__, _Model, compute_draft_logits，涉及 `_MarkovW2, __init__, _Model`；`vllm/models/muse_spark/amd/dspark.py` modified +12/-0 (12 lines); hunks: -31,6 +31,7; -335,6 +336,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, apply_output_logit_transform, load_weights, process_weights_after_loading，涉及 `__init__, apply_output_logit_transform, load_weights`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/ops/fused_markov.py` added +349/-0 (349 lines); hunks: -0,0 +1,349; symbols: _markov_round_kernel, _markov_last_kernel, _scratch, _why_not
  - `tests/kernels/models/amd/test_muse_spark_fused_markov.py` added +247/-0 (247 lines); hunks: -0,0 +1,247; symbols: _MarkovW2, __init__, _Model, compute_draft_logits
  - `vllm/models/muse_spark/amd/dspark.py` modified +12/-0 (12 lines); hunks: -31,6 +31,7; -335,6 +336,14 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, apply_output_logit_transform, load_weights, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/ops/fused_markov.py
@@ -0,0 +1,349 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""The Muse Spark DSpark Markov rounds with one launch a round (--monokernel).
+DSparkSpeculator._sample_sequential runs many small kernels in each of the 7
+draft rounds: the Markov embedding of the previous token, the bias GEMV over
+the 202048-token draft vocabulary (207 MB of markov_w2), the add to the base
diff -- tests/kernels/models/amd/test_muse_spark_fused_markov.py
@@ -0,0 +1,247 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark fused_markov.sample_sequential against vLLM's
+DSparkSpeculator._sample_sequential.
+Both paths run on the same Markov head (random, or the released draft's when
+MUSE_DSPARK_DRAFT names its directory), base logits and sampling state, for 1
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -31,6 +31,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/ops/fused_markov.py` added +349/-0; `vllm/models/muse_spark/amd/dspark.py` modified +12/-0
  - tests: `tests/kernels/models/amd/test_muse_spark_fused_markov.py` added +247/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/models/amd/test_muse_spark_fused_markov.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- 链接: https://github.com/vllm-project/vllm/pull/67297
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_mono.py`, `vllm/models/muse_spark/amd/mono/decoder.py`, `vllm/models/muse_spark/amd/mono/kernels/k3.py`, `vllm/models/muse_spark/amd/mono/kernels/k5.py`, `vllm/models/muse_spark/amd/mono/kernels/k5m.py` 等 10 个文件；关联提交 `ce72586f8ade`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 526 个文件，+995/-966，可读 patch 8539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails，涉及 `__call__, PromptIndex, end`；`tests/models/test_muse_spark_rocm_mono.py` modified +2/-2 (4 lines); hunks: -356,7 +356,7 @@ def _on_gfx950() -> bool:; -624,7 +624,7 @@ def run_layer(self, rows: int, a: dict, b: dict) -> None:; symbols: _on_gfx950, TinyModel, run_layer, _Key，涉及 `_on_gfx950, TinyModel, run_layer`；`vllm/models/muse_spark/amd/mono/decoder.py` modified +2/-2 (4 lines); hunks: -63,7 +63,7; -455,7 +455,7 @@ def batch_refusal(; symbols: MonoDims, batch_refusal, MonoKernels，涉及 `MonoDims, batch_refusal, MonoKernels`；`vllm/models/muse_spark/common/processor.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -343,7 +343,7 @@ def preprocess_video(; symbols: PreprocessConfig, preprocess_video, VideoClipMetadata，涉及 `PreprocessConfig, preprocess_video, VideoClipMetadata`。
- 代码 diff 细节:
  - `vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails
  - `tests/models/test_muse_spark_rocm_mono.py` modified +2/-2 (4 lines); hunks: -356,7 +356,7 @@ def _on_gfx950() -> bool:; -624,7 +624,7 @@ def run_layer(self, rows: int, a: dict, b: dict) -> None:; symbols: _on_gfx950, TinyModel, run_layer, _Key
  - `vllm/models/muse_spark/amd/mono/decoder.py` modified +2/-2 (4 lines); hunks: -63,7 +63,7; -455,7 +455,7 @@ def batch_refusal(; symbols: MonoDims, batch_refusal, MonoKernels
  - `vllm/models/muse_spark/common/processor.py` modified +2/-2 (4 lines); hunks: -48,7 +48,7; -343,7 +343,7 @@ def preprocess_video(; symbols: PreprocessConfig, preprocess_video, VideoClipMetadata
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/draft_boundary.py` modified +2/-2 (4 lines); hunks: -249,7 +249,7 @@ def boundary_fragments(; -267,7 +267,7 @@ def __call__(self, fragments: list, fused: bool, round: int)...; symbols: boundary_fragments, _CtaRowSum, __call__, _StreamStore
- 关键代码摘录:

```diff
diff -- vllm/multimodal/processing/processor.py
@@ -89,7 +89,7 @@ def __call__(
-@dataclass
+@dataclass(slots=True)
@@ -172,7 +172,7 @@ def end() -> PromptIndex:
-@dataclass
+@dataclass(slots=True)
@@ -244,7 +244,7 @@ class UpdateMode(StrEnum):
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -356,7 +356,7 @@ def _on_gfx950() -> bool:
-@dataclasses.dataclass
+@dataclasses.dataclass(slots=True)
@@ -624,7 +624,7 @@ def run_layer(self, rows: int, a: dict, b: dict) -> None:
-@dataclasses.dataclass(frozen=True)
+@dataclasses.dataclass(frozen=True, slots=True)
diff -- vllm/models/muse_spark/amd/mono/decoder.py
@@ -63,7 +63,7 @@
-@dataclass(frozen=True)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/multimodal/processing/processor.py` modified +7/-7; `vllm/models/muse_spark/amd/mono/decoder.py` modified +2/-2; `vllm/models/muse_spark/common/processor.py` modified +2/-2; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/draft_boundary.py` modified +2/-2; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/oproj/draft_all_reduce_boundary.py` modified +2/-2; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/markov.py` modified +2/-2
  - tests: `tests/models/test_muse_spark_rocm_mono.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_mono.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67670 - [Rust Frontend] Bump llm-multimodal version

- 链接: https://github.com/vllm-project/vllm/pull/67670
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；关联提交 `6c7e48049332`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 8 个文件，+61/-27，可读 patch 256 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +7/-7 (14 lines); hunks: -294,10 +294,10 @@ impl ModelProcessorSpec for MuseSparkSpec {; -313,14 +313,14 @@ impl ModelProcessorSpec for MuseSparkSpec {；`rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +5/-5 (10 lines); hunks: -294,7 +294,7 @@ impl VisionPreProcessor for Step3VLProcessor {; -530,7 +530,7 @@ mod tests {；`rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +3/-3 (6 lines); hunks: -594,7 +594,7 @@ impl VisionPreProcessor for MuseSparkVisionProcessor {; -733,7 +733,7 @@ mod tests {。
- 代码 diff 细节:
  - `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +7/-7 (14 lines); hunks: -294,10 +294,10 @@ impl ModelProcessorSpec for MuseSparkSpec {; -313,14 +313,14 @@ impl ModelProcessorSpec for MuseSparkSpec {
  - `rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +5/-5 (10 lines); hunks: -294,7 +294,7 @@ impl VisionPreProcessor for Step3VLProcessor {; -530,7 +530,7 @@ mod tests {
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +3/-3 (6 lines); hunks: -594,7 +594,7 @@ impl VisionPreProcessor for MuseSparkVisionProcessor {; -733,7 +733,7 @@ mod tests {
- 关键代码摘录:

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark.rs
@@ -294,10 +294,10 @@ impl ModelProcessorSpec for MuseSparkSpec {
-    fn default_video_sample_fps_with(&self, config: Option<&PreProcessorConfig>) -> Option<f64> {
+    fn default_video_sample_fps_with(&self, config: &PreProcessorConfig) -> Option<f64> {
-                .and_then(|config| config.get_extra::<f64>("fps"))
+                .get_extra::<f64>("fps")
@@ -313,14 +313,14 @@ impl ModelProcessorSpec for MuseSparkSpec {
-    fn video_frame_sampling_with(&self, config: Option<&PreProcessorConfig>) -> FrameSampling {
diff -- rust/src/chat/src/multimodal/models/step3_vl/processor.rs
@@ -294,7 +294,7 @@ impl VisionPreProcessor for Step3VLProcessor {
-        images: &[DynamicImage],
+        images: &[&DynamicImage],
@@ -530,7 +530,7 @@ mod tests {
-        let out = processor.preprocess(&images).unwrap();
+        let out = processor.preprocess(&images.iter().collect::<Vec<_>>()).unwrap();
@@ -575,7 +575,7 @@ mod tests {
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -594,7 +594,7 @@ impl VisionPreProcessor for MuseSparkVisionProcessor {
```

- 提取文件（未人工审阅）:
  - runtime: `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +7/-7; `rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +5/-5; `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/step3_vl/processor.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67691 - [Bugfix][Muse Spark] Load the model classes lazily so importing the package doesn't initialize CUDA

- 链接: https://github.com/vllm-project/vllm/pull/67691
- 状态/时间: merged / 2026-11-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/__init__.py`；关联提交 `6a587fedcd83`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+23/-8，可读 patch 48 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/__init__.py` modified +23/-8 (31 lines); hunks: -1,24 +1,39; symbols: __getattr__，涉及 `__getattr__`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/__init__.py` modified +23/-8 (31 lines); hunks: -1,24 +1,39; symbols: __getattr__
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/__init__.py
@@ -1,24 +1,39 @@
-"""Muse Spark HF model entry point."""
+"""Muse Spark HF model entry point.
+The model classes load on first access, so importing a submodule such as
+`common.vision` doesn't import the NVIDIA model. Its kernels import FlashInfer,
+which queries the GPU at import and so initializes CUDA in the importing
+process; processes forked from it afterwards can't use CUDA.
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/__init__.py` modified +23/-8
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/__init__.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65985 - [ROCm][Muse Spark] DSpark draft layers as one persistent FlyDSL launch (--monokernel)

- 链接: https://github.com/vllm-project/vllm/pull/65985
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_drafter.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/amd/mono/decoder.py`, `vllm/models/muse_spark/amd/mono/drafter.py`, `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` 等 6 个文件；关联提交 `3b1f19c1e35f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+2422/-20，可读 patch 2568 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/mono/kernels/draft.py` added +1241/-0 (1241 lines); hunks: -0,0 +1,1241; symbols: sfresh, sfresh64, Build, scratch_layout，涉及 `sfresh, sfresh64, Build`；`tests/models/test_muse_spark_rocm_drafter.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: test_config_guard_accepts_only_the_checkpoint_shape, test_draft_kernel_layouts_fit_the_build, TinyDraft, model，涉及 `test_config_guard_accepts_only_the_checkpoint_shape, test_draft_kernel_layouts_fit_the_build, TinyDraft`；`vllm/models/muse_spark/amd/mono/drafter.py` added +555/-0 (555 lines); hunks: -0,0 +1,555; symbols: draft_dims, draft_config_refusals, effective_norm_weight_fp32, _check，涉及 `draft_dims, draft_config_refusals, effective_norm_weight_fp32`；`vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +32/-19 (51 lines); hunks: -123,11 +123,13 @@ def default_cpg(NR, swa):; -194,7 +196,7 @@ def desc(dptr):; symbols: default_cpg, make, desc, geom，涉及 `default_cpg, make, desc`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/mono/kernels/draft.py` added +1241/-0 (1241 lines); hunks: -0,0 +1,1241; symbols: sfresh, sfresh64, Build, scratch_layout
  - `tests/models/test_muse_spark_rocm_drafter.py` added +562/-0 (562 lines); hunks: -0,0 +1,562; symbols: test_config_guard_accepts_only_the_checkpoint_shape, test_draft_kernel_layouts_fit_the_build, TinyDraft, model
  - `vllm/models/muse_spark/amd/mono/drafter.py` added +555/-0 (555 lines); hunks: -0,0 +1,555; symbols: draft_dims, draft_config_refusals, effective_norm_weight_fp32, _check
  - `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +32/-19 (51 lines); hunks: -123,11 +123,13 @@ def default_cpg(NR, swa):; -194,7 +196,7 @@ def desc(dptr):; symbols: default_cpg, make, desc, geom
  - `vllm/models/muse_spark/amd/dspark.py` modified +18/-0 (18 lines); hunks: -31,6 +31,7; -305,6 +306,9 @@ class MuseSparkDSparkForCausalLM(Qwen3DSparkForCausalLM):; symbols: MuseSparkDSparkForCausalLM, __init__, forward, apply_output_logit_transform
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/mono/kernels/draft.py
@@ -0,0 +1,1241 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# mypy: ignore-errors
+# ruff: noqa: B008, E501, SIM102
+"""DSpark draft: the 5 draft layers and the final norm of a draft step as one persistent launch.
+One rank of a TP8 group, 256 CTAs x 512 threads, S = 8 / 16 rows: 1 / 2 requests of 7 query rows
diff -- tests/models/test_muse_spark_rocm_drafter.py
@@ -0,0 +1,562 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Host side of the Muse Spark DSpark draft-layer kernels (`--monokernel`).
+The guards run on the DSpark checkpoint config. The FlyDSL build (kernels/draft.py)
+exists only for the TP8 checkpoint shape, so the step tests run a tiny real
+DSpark draft model on one GPU with the launch replaced by the stock draft
diff -- vllm/models/muse_spark/amd/mono/drafter.py
@@ -0,0 +1,555 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/mono/kernels/draft.py` added +1241/-0; `vllm/models/muse_spark/amd/mono/drafter.py` added +555/-0; `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +32/-19; `vllm/models/muse_spark/amd/dspark.py` modified +18/-0; `vllm/models/muse_spark/amd/mono/decoder.py` modified +10/-1
  - tests: `tests/models/test_muse_spark_rocm_drafter.py` added +562/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_drafter.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67315 - [Config] Make --monokernel and decode_backend=latency_specialized one switch

- 链接: https://github.com/vllm-project/vllm/pull/67315
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/dspark.py`；关联提交 `7f4a9a3cc671`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+69/-7，可读 patch 113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/dspark.py` modified +7/-6 (13 lines); hunks: -110,14 +110,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/dspark.py` modified +7/-6 (13 lines); hunks: -110,14 +110,15 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -110,14 +110,15 @@ def __init__(
-        if (
-            isinstance(vllm_config.additional_config, dict)
-            and vllm_config.additional_config.get("decode_backend")
-            == "latency_specialized"
+        extra = vllm_config.additional_config
+        if vllm_config.kernel_config.monokernel or (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/dspark.py` modified +7/-6
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/dspark.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67067 - [Perf][Muse Spark] FP8 KV cache for the specialized decode

- 链接: https://github.com/vllm-project/vllm/pull/67067
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/test_muse_spark_fp8_kv_decode.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` 等 9 个文件；关联提交 `3ea7fcdc9838`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+939/-190，可读 patch 1963 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` modified +285/-103 (388 lines); hunks: -3,11 +3,11; -31,6 +31,11; symbols: elem_bytes, page_bytes, page_words, _page_ref，涉及 `elem_bytes, page_bytes, page_words`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py` modified +174/-64 (238 lines); hunks: -4,8 +4,10; -22,6 +24,7; symbols: _swizzled, QkvFrontKernel, __init__，涉及 `_swizzled, QkvFrontKernel, __init__`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py` added +90/-0 (90 lines); hunks: -0,0 +1,90; symbols: KvQuant, KvLayout, shift, elem_bytes，涉及 `KvQuant, KvLayout, shift`；`vllm/models/muse_spark/nvidia/specialized_decode/runtime/cute_ops.py` modified +62/-11 (73 lines); hunks: -8,13 +8,14; -50,6 +51,7; symbols: unavailable, unsupported_kv_cache, kv_quant, kv_layout，涉及 `unavailable, unsupported_kv_cache, kv_quant`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` modified +285/-103 (388 lines); hunks: -3,11 +3,11; -31,6 +31,11; symbols: elem_bytes, page_bytes, page_words, _page_ref
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py` modified +174/-64 (238 lines); hunks: -4,8 +4,10; -22,6 +24,7; symbols: _swizzled, QkvFrontKernel, __init__
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py` added +90/-0 (90 lines); hunks: -0,0 +1,90; symbols: KvQuant, KvLayout, shift, elem_bytes
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/cute_ops.py` modified +62/-11 (73 lines); hunks: -8,13 +8,14; -50,6 +51,7; symbols: unavailable, unsupported_kv_cache, kv_quant, kv_layout
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +39/-0 (39 lines); hunks: -344,6 +344,45 @@ def bf16x2_to_f32x2(word: Uint32, *, loc=None, ip=None) ->...; symbols: bf16x2_to_f32x2, e4m3x4_to_bf16x4, quant_e4m3x2, _f32_op
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py
@@ -3,11 +3,11 @@
-head_dim 64, 8 query heads per KV head, BF16 paged cache [pages, HKV, 16, 128]
-(K in columns 0:64, V in 64:128), 8 query rows per request (the last 8 cache
-entries of the request), any context length L >= 8, optionally a sliding
-window. One launch covers the rank's KV heads (grid y); the heads are
-independent.
+head_dim 64, 8 query heads per KV head, BF16 or FP8 (E4M3) paged cache
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py
@@ -4,8 +4,10 @@
-`fused_muse_spark_qknorm_rope_kv_insert` writes for a BF16 KV cache, up to the
-GEMM's summation order.
+`fused_muse_spark_qknorm_rope_kv_insert` writes for a BF16 or FP8 (E4M3) KV
+cache, up to the GEMM's summation order. The cache format (`kv_format`) is
+compile-time: FP8 stores the BF16-rounded k and v times 1 / k_scale and
+1 / v_scale, saturated.
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py
@@ -0,0 +1,90 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py` modified +285/-103; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py` modified +174/-64; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py` added +90/-0; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/cute_ops.py` modified +62/-11; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +39/-0; `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py` modified +25/-9
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/attn2.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/qkv_front.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/attention/kv_format.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63085 - [ROCm][Perf] Muse Spark Open Shard residual stream across TP

- 链接: https://github.com/vllm-project/vllm/pull/63085
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/distributed/test_muse_spark_token_shard.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `c26c9bfeb7ee`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+352/-25，可读 patch 665 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/model.py` modified +153/-19 (172 lines); hunks: -10,13 +10,17; -74,6 +78,7; symbols: _supports_router_bf16x3_device, token_sharded_stream_supported, TokenShard, __init__，涉及 `_supports_router_bf16x3_device, token_sharded_stream_supported, TokenShard`；`vllm/models/muse_spark/amd/muse_moe_runner.py` modified +52/-5 (57 lines); hunks: -2,7 +2,8; -69,6 +70,24; symbols: token_sharded_moe_output, _validate_tp_post_norm_deployment, apply, _token_sharded_finalize，涉及 `token_sharded_moe_output, _validate_tp_post_norm_deployment, apply`；`tests/models/test_muse_spark_rocm_loading.py` modified +29/-0 (29 lines); hunks: -280,3 +280,32 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers, test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction，涉及 `test_aiter_kv_workspace_only_for_cache_readers, test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction`；`tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +61/-1 (62 lines); hunks: -62,6 +62,7; -425,7 +426,12 @@ def test_finalize_is_chunk_invariant() -> None:; symbols: _parallel_config, test_finalize_is_chunk_invariant, test_unsupported_deployments_fail_closed, test_expert_parallel_moe_may_leave_the_final_reduce_to_the_model，涉及 `_parallel_config, test_finalize_is_chunk_invariant, test_unsupported_deployments_fail_closed`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/model.py` modified +153/-19 (172 lines); hunks: -10,13 +10,17; -74,6 +78,7; symbols: _supports_router_bf16x3_device, token_sharded_stream_supported, TokenShard, __init__
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +52/-5 (57 lines); hunks: -2,7 +2,8; -69,6 +70,24; symbols: token_sharded_moe_output, _validate_tp_post_norm_deployment, apply, _token_sharded_finalize
  - `tests/models/test_muse_spark_rocm_loading.py` modified +29/-0 (29 lines); hunks: -280,3 +280,32 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers, test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +61/-1 (62 lines); hunks: -62,6 +62,7; -425,7 +426,12 @@ def test_finalize_is_chunk_invariant() -> None:; symbols: _parallel_config, test_finalize_is_chunk_invariant, test_unsupported_deployments_fail_closed, test_expert_parallel_moe_may_leave_the_final_reduce_to_the_model
  - `tests/distributed/test_muse_spark_token_shard.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: token_shard_round_trip, test_muse_spark_token_shard
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/model.py
@@ -10,13 +10,17 @@
+from vllm import envs
+    get_tensor_model_parallel_rank,
+    tensor_model_parallel_all_reduce,
+    tensor_model_parallel_reduce_scatter,
@@ -74,6 +78,7 @@
+    token_sharded_moe_output,
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -2,7 +2,8 @@
-from collections.abc import Callable, Iterable
+from collections.abc import Callable, Iterable, Iterator
+from contextlib import contextmanager
@@ -69,6 +70,24 @@
+# Set while the model's residual stream is token-sharded across the TP ranks.
+_token_sharded_output = False
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -280,3 +280,32 @@ def test_aiter_kv_workspace_only_for_cache_readers(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +153/-19; `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +52/-5
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +29/-0; `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +61/-1; `tests/distributed/test_muse_spark_token_shard.py` added +47/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/distributed/test_muse_spark_token_shard.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68110 - [Recipe] Refresh nightly requirements after v0.34.0

- 链接: https://github.com/vllm-project/vllm/pull/68110
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `96b0d1466d6b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 22 个文件，+102/-168，可读 patch 851 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-4 (6 lines); hunks: -4,7 +4,7 @@ meta:; -23,10 +23,8 @@ meta:。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-4 (6 lines); hunks: -4,7 +4,7 @@ meta:; -23,10 +23,8 @@ meta:
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-11-13
+  date_updated: 2026-11-17
@@ -23,10 +23,8 @@ meta:
-  # Support is not upstream yet: vllm-project/vllm#61879 lands it in the nightly
-  # wheel. Revise to the release that actually carries the merge.
+  # vllm-project/vllm#61879 shipped in v0.33.0.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-4
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #68011 - [Doc] Remove stale install_deepgemm.sh references

- 链接: https://github.com/vllm-project/vllm/pull/68011
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/mega_moe.py`；关联提交 `c7d27607f4a0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+10/-20，可读 patch 114 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ def _get_deep_gemm():; symbols: _get_deep_gemm，涉及 `_get_deep_gemm`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +1/-1 (2 lines); hunks: -57,7 +57,7 @@ def _get_deep_gemm():; symbols: _get_deep_gemm
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -57,7 +57,7 @@ def _get_deep_gemm():
-            "Install it with tools/install_deepgemm.sh or rebuild the vLLM wheel."
+            "Reinstall or rebuild the vLLM wheel."
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/mega_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63254 - [ROCm][Perf] Muse Spark: finalize the token-sharded MoE reduction in one reduce-scatter

- 链接: https://github.com/vllm-project/vllm/pull/63254
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `e3036e896604`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+37/-18，可读 patch 109 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +37/-18 (55 lines); hunks: -7,6 +7,7; -15,6 +16,7; symbols: apply, _token_sharded_finalize，涉及 `apply, _token_sharded_finalize`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +37/-18 (55 lines); hunks: -7,6 +7,7; -15,6 +16,7; symbols: apply, _token_sharded_finalize
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -7,6 +7,7 @@
+import torch.distributed as dist
@@ -15,6 +16,7 @@
+    get_tp_group,
@@ -250,42 +252,53 @@ def apply(
-        chunk_size = self._chunk_size(top_k, hidden_dim)
+        token_sharded = (
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +37/-18
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/muse_moe_runner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67191 - [ROCm][Muse Spark] Online MXFP4 target for the BF16 first/last-layer experts

- 链接: https://github.com/vllm-project/vllm/pull/67191
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `78c938b84093`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+295/-9，可读 patch 453 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +76/-8 (84 lines); hunks: -2,6 +2,7; -45,6 +46,9; symbols: _quantize_experts_to_mxfp4, MuseSparkOnlineMXFP4FusedMoE, __init__, create_weights，涉及 `_quantize_experts_to_mxfp4, MuseSparkOnlineMXFP4FusedMoE, __init__`；`tests/models/test_muse_spark_rocm_loading.py` modified +37/-0 (37 lines); hunks: -9,6 +9,12; -309,3 +315,34 @@ def test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction(; symbols: test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction, test_online_quantization_of_bf16_checkpoints_only_targets_experts，涉及 `test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction, test_online_quantization_of_bf16_checkpoints_only_targets_experts`；`vllm/models/muse_spark/amd/model.py` modified +28/-1 (29 lines); hunks: -26,12 +26,16; -977,6 +981,23 @@ def after_attention(; symbols: after_attention, _reject_online_quantized_linears, _drop_gate_up_stacking, MuseSparkForCausalLM，涉及 `after_attention, _reject_online_quantized_linears, _drop_gate_up_stacking`；`tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +147/-0 (147 lines); hunks: -10,8 +10,12; -34,6 +38,10; symbols: _reduce_scatter, muse_vllm_config, _muse_moe, test_mxfp4_target_rounds_a_bf16_edge_layer，涉及 `_reduce_scatter, muse_vllm_config, _muse_moe`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +76/-8 (84 lines); hunks: -2,6 +2,7; -45,6 +46,9; symbols: _quantize_experts_to_mxfp4, MuseSparkOnlineMXFP4FusedMoE, __init__, create_weights
  - `tests/models/test_muse_spark_rocm_loading.py` modified +37/-0 (37 lines); hunks: -9,6 +9,12; -309,3 +315,34 @@ def test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction(; symbols: test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction, test_online_quantization_of_bf16_checkpoints_only_targets_experts
  - `vllm/models/muse_spark/amd/model.py` modified +28/-1 (29 lines); hunks: -26,12 +26,16; -977,6 +981,23 @@ def after_attention(; symbols: after_attention, _reject_online_quantized_linears, _drop_gate_up_stacking, MuseSparkForCausalLM
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +147/-0 (147 lines); hunks: -10,8 +10,12; -34,6 +38,10; symbols: _reduce_scatter, muse_vllm_config, _muse_moe, test_mxfp4_target_rounds_a_bf16_edge_layer
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -2,6 +2,7 @@
+import time
@@ -45,6 +46,9 @@
+from vllm.model_executor.layers.quantization.online.base import (
+    OnlineQuantizationConfig,
+)
@@ -55,7 +59,11 @@
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -9,6 +9,12 @@
+from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
+from vllm.config.quantization import QuantizationConfigArgs
+from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.quantization.online.base import (
+    OnlineQuantizationConfig,
+)
diff -- vllm/models/muse_spark/amd/model.py
@@ -26,12 +26,16 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +76/-8; `vllm/models/muse_spark/amd/model.py` modified +28/-1
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +37/-0; `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +147/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67133 - [ROCm][Attention] AITER FA: dedicated split-KV kernels for decode and speculative-decode verify (GQA 8, head 64, FP8 KV)

- 链接: https://github.com/vllm-project/vllm/pull/67133
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`；关联提交 `a87e3a655489`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+2058/-4，可读 patch 2167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_loading.py` modified +2/-1 (3 lines); hunks: -253,9 +253,10 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers，涉及 `test_aiter_kv_workspace_only_for_cache_readers`；`vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py` added +1014/-0 (1014 lines); hunks: -0,0 +1,1014; symbols: _raw, _f32, _fence, _swap，涉及 `_raw, _f32, _fence`；`vllm/v1/attention/ops/rocm_gqa_verify.py` added +263/-0 (263 lines); hunks: -0,0 +1,263; symbols: supports_layer, uniform_query_len, layout_supported, _fly，涉及 `supports_layer, uniform_query_len, layout_supported`；`vllm/v1/attention/backends/rocm_aiter_fa.py` modified +88/-3 (91 lines); hunks: -8,7 +8,11; -34,6 +38,7; symbols: _uses_fast_verify, AiterFlashAttentionDecodeMetadata, __init__，涉及 `_uses_fast_verify, AiterFlashAttentionDecodeMetadata, __init__`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_loading.py` modified +2/-1 (3 lines); hunks: -253,9 +253,10 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers
  - `vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py` added +1014/-0 (1014 lines); hunks: -0,0 +1,1014; symbols: _raw, _f32, _fence, _swap
  - `vllm/v1/attention/ops/rocm_gqa_verify.py` added +263/-0 (263 lines); hunks: -0,0 +1,263; symbols: supports_layer, uniform_query_len, layout_supported, _fly
  - `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +88/-3 (91 lines); hunks: -8,7 +8,11; -34,6 +38,7; symbols: _uses_fast_verify, AiterFlashAttentionDecodeMetadata, __init__
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -253,9 +253,10 @@ def test_aiter_kv_workspace_only_for_cache_readers(
-    layer.impl.sliding_window = None
+    layer.impl.sliding_window = (-1, -1)
+    layer.impl._fast_verify = False
diff -- vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py
@@ -0,0 +1,1014 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from https://github.com/sgl-project/sglang/pull/47371
+"""Speculative-decode verify (full or sliding-window attention) on gfx950 in FlyDSL.
+Up to 8 verify tokens x GQA 8 (64 query columns) per KV head (for fewer tokens the
+unused columns duplicate the last token and their tiles are trimmed), one wave per KV
diff -- vllm/v1/attention/ops/rocm_gqa_verify.py
@@ -0,0 +1,263 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Decode and speculative-decode verify attention for `ROCM_AITER_FA` (gfx950) on
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +2/-1
  - runtime: `vllm/v1/attention/ops/flydsl_kernels/gqa_verify.py` added +1014/-0; `vllm/v1/attention/ops/rocm_gqa_verify.py` added +263/-0; `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +88/-3
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68510 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/68510
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py`；关联提交 `4ae51478154c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+2/-305，可读 patch 430 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-83 (83 lines); hunks: -482,17 +482,6 @@ def packed_u32x4_to_f16x8(packed, *, loc=None, ip=None):; -665,78 +654,6 @@ def load_shared_u32x4_unpacked(address: Int32, *, loc=None,...; symbols: packed_u32x4_to_f16x8, packed_u32_to_bf16x2, packed_u32x2_to_bf16x4, load_shared_u32x4_unpacked，涉及 `packed_u32x4_to_f16x8, packed_u32_to_bf16x2, packed_u32x2_to_bf16x4`；`vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +1/-30 (31 lines); hunks: -6,8 +6,7; -1547,11 +1546,6 @@ def __init__(; symbols: __init__, step_variants, _step, pick，涉及 `__init__, step_variants, _step`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-83 (83 lines); hunks: -482,17 +482,6 @@ def packed_u32x4_to_f16x8(packed, *, loc=None, ip=None):; -665,78 +654,6 @@ def load_shared_u32x4_unpacked(address: Int32, *, loc=None,...; symbols: packed_u32x4_to_f16x8, packed_u32_to_bf16x2, packed_u32x2_to_bf16x4, load_shared_u32x4_unpacked
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +1/-30 (31 lines); hunks: -6,8 +6,7; -1547,11 +1546,6 @@ def __init__(; symbols: __init__, step_variants, _step, pick
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py
@@ -482,17 +482,6 @@ def packed_u32x4_to_f16x8(packed, *, loc=None, ip=None):
-@dsl_user_op
-def packed_u32_to_bf16x2(packed: Uint32, *, loc=None, ip=None):
-    values = llvm.bitcast(
-        ir.VectorType.get([2], BFloat16.mlir_type, loc=loc),
-        packed.ir_value(loc=loc, ip=ip),
-        loc=loc,
diff -- vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py
@@ -6,8 +6,7 @@
-the token, and `markov_pick` picks the winner from the gathered per-rank
-packets; `cache_fill` scatters the gathered draft-logits shards after the
+the token; `cache_fill` scatters the gathered draft-logits shards after the
@@ -1547,11 +1546,6 @@ def __init__(
-    @property
-    def step_variants(self) -> frozenset[tuple[int, bool, bool]]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py` modified +0/-83; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py` modified +1/-30
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py`, `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/draft/markov.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68479 - [Bugfix][Offload] Offload Transformers backend vision towers with --cpu-offload-gb

- 链接: https://github.com/vllm-project/vllm/pull/68479
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/omni.py`；关联提交 `d07dc0dab966`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+65/-26，可读 patch 228 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/omni.py` modified +1/-0 (1 lines); hunks: -164,6 +164,7 @@ def _mark_tower_model(; symbols: _mark_tower_model，涉及 `_mark_tower_model`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/omni.py` modified +1/-0 (1 lines); hunks: -164,6 +164,7 @@ def _mark_tower_model(; symbols: _mark_tower_model
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/omni.py
@@ -164,6 +164,7 @@ def _mark_tower_model(
+            auto_offload: bool = True,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/omni.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/common/omni.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68012 - [ROCm] Warm the AITER FA extend kernels from the attention backend

- 链接: https://github.com/vllm-project/vllm/pull/68012
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`；关联提交 `920e4f4e5921`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+221/-0，可读 patch 265 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_loading.py` modified +3/-0 (3 lines); hunks: -260,8 +260,11 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers，涉及 `test_aiter_kv_workspace_only_for_cache_readers`；`vllm/v1/attention/backends/rocm_aiter_fa.py` modified +128/-0 (128 lines); hunks: -16,6 +16,7; -477,6 +478,123 @@ def get(; symbols: get, AiterFlashAttentionExtendKernel, CompileKey, get_warmup_keys，涉及 `get, AiterFlashAttentionExtendKernel, CompileKey`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_loading.py` modified +3/-0 (3 lines); hunks: -260,8 +260,11 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers
  - `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +128/-0 (128 lines); hunks: -16,6 +16,7; -477,6 +478,123 @@ def get(; symbols: get, AiterFlashAttentionExtendKernel, CompileKey, get_warmup_keys
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -260,8 +260,11 @@ def test_aiter_kv_workspace_only_for_cache_readers(
+    layer.impl.num_heads = 1
+    layer.impl.alibi_slopes = None
+    layer.impl.sinks = None
diff -- vllm/v1/attention/backends/rocm_aiter_fa.py
@@ -16,6 +16,7 @@
+from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
@@ -477,6 +478,123 @@ def get(
+class AiterFlashAttentionExtendKernel(
+    VllmJitKernel["AiterFlashAttentionExtendKernel.CompileKey"]
+):
+    """Warm the AITER varlen kernels that only an extend step reaches.
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +3/-0
  - runtime: `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +128/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63725 - [ROCm][Perf][Muse Spark] Run the pooler and unpooler through the default ROCm GEMM dispatch on gfx942 and gfx950

- 链接: https://github.com/vllm-project/vllm/pull/63725
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py`, `vllm/models/muse_spark/amd/model.py`；关联提交 `c98006ee675c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+63/-16，可读 patch 113 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/model.py` modified +23/-16 (39 lines); hunks: -109,6 +109,25 @@ def _supports_router_bf16x3_device() -> bool:; -275,24 +294,12 @@ def __init__(; symbols: _supports_router_bf16x3_device, _pooling_uses_default_gemm, _pooling_projection, token_sharded_stream_supported，涉及 `_supports_router_bf16x3_device, _pooling_uses_default_gemm, _pooling_projection`；`tests/models/test_muse_spark_rocm_loading.py` modified +27/-0 (27 lines); hunks: -3,6 +3,7; -347,3 +348,29 @@ def test_online_quantization_of_bf16_checkpoints_only_targe...; symbols: test_online_quantization_of_bf16_checkpoints_only_targets_experts, test_pooler_gemm_dispatch_follows_the_cdna_version，涉及 `test_online_quantization_of_bf16_checkpoints_only_targets_experts, test_pooler_gemm_dispatch_follows_the_cdna_version`；`tests/models/test_muse_spark_rocm_mono.py` modified +13/-0 (13 lines); hunks: -449,6 +449,19 @@ def test_layer_guards_follow_the_weight_finalize(tiny_model...; symbols: test_layer_guards_follow_the_weight_finalize, test_pooler_uses_the_default_gemm_dispatch_on_the_tiny_model, test_weight_views_alias_the_rank_slices，涉及 `test_layer_guards_follow_the_weight_finalize, test_pooler_uses_the_default_gemm_dispatch_on_the_tiny_model, test_weight_views_alias_the_rank_slices`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/model.py` modified +23/-16 (39 lines); hunks: -109,6 +109,25 @@ def _supports_router_bf16x3_device() -> bool:; -275,24 +294,12 @@ def __init__(; symbols: _supports_router_bf16x3_device, _pooling_uses_default_gemm, _pooling_projection, token_sharded_stream_supported
  - `tests/models/test_muse_spark_rocm_loading.py` modified +27/-0 (27 lines); hunks: -3,6 +3,7; -347,3 +348,29 @@ def test_online_quantization_of_bf16_checkpoints_only_targe...; symbols: test_online_quantization_of_bf16_checkpoints_only_targets_experts, test_pooler_gemm_dispatch_follows_the_cdna_version
  - `tests/models/test_muse_spark_rocm_mono.py` modified +13/-0 (13 lines); hunks: -449,6 +449,19 @@ def test_layer_guards_follow_the_weight_finalize(tiny_model...; symbols: test_layer_guards_follow_the_weight_finalize, test_pooler_uses_the_default_gemm_dispatch_on_the_tiny_model, test_weight_views_alias_the_rank_slices
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/model.py
@@ -109,6 +109,25 @@ def _supports_router_bf16x3_device() -> bool:
+def _pooling_uses_default_gemm() -> bool:
+    # Importing a foreign platform can reload torch extension libraries.
+    from vllm.platforms.rocm import get_cdna_version
+    # FYI: AITER's gfx950 split-K rows are less exact than F.linear, within tolerance.
+    return get_cdna_version() in (3, 4)
+def _pooling_projection(
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -3,6 +3,7 @@
+import sys
@@ -347,3 +348,29 @@ def test_online_quantization_of_bf16_checkpoints_only_targets_experts(
+@pytest.mark.parametrize(
+    "cdna, default_gemm",
+    [(2, False), (3, True), (4, True), (5, False)],
+    ids=["cdna2", "cdna3", "cdna4", "cdna5"],
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -449,6 +449,19 @@ def test_layer_guards_follow_the_weight_finalize(tiny_model) -> None:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +23/-16
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +27/-0; `tests/models/test_muse_spark_rocm_mono.py` modified +13/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69099 - [Bugfix][Multimodal] Accept NumPy images and PIL frame videos in Muse Spark Open

- 链接: https://github.com/vllm-project/vllm/pull/69099
- 状态/时间: merged / 2026-11-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/processor.py`；关联提交 `cb85c4e9efc2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-2，可读 patch 34 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/processor.py` modified +5/-2 (7 lines); hunks: -13,6 +13,7; -243,14 +244,14 @@ def find_resize_target(; symbols: find_resize_target, preprocess_image, _preprocess_single_video，涉及 `find_resize_target, preprocess_image, _preprocess_single_video`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/processor.py` modified +5/-2 (7 lines); hunks: -13,6 +13,7; -243,14 +244,14 @@ def find_resize_target(; symbols: find_resize_target, preprocess_image, _preprocess_single_video
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/processor.py
@@ -13,6 +13,7 @@
+from transformers.image_transforms import to_pil_image
@@ -243,14 +244,14 @@ def find_resize_target(
-    image: Image.Image,
+    image: Image.Image | np.ndarray | torch.Tensor,
-    image = _to_rgb(image)
+    image = _to_rgb(to_pil_image(image))
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/processor.py` modified +5/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/common/processor.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #64552 - [Model] Quantize Muse Spark BF16 routed experts with online nvfp4_per_token

- 链接: https://github.com/vllm-project/vllm/pull/64552
- 状态/时间: merged / 2026-11-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/muse_spark_utils.py`, `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`；关联提交 `306f47fcfb2b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+171/-15，可读 patch 303 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +63/-10 (73 lines); hunks: -6,7 +6,7; -54,7 +54,10; symbols: _get_quant_method, __init__, process_weights_after_loading, _prepared_nvfp4_experts，涉及 `_get_quant_method, __init__, process_weights_after_loading`；`tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +83/-0 (83 lines); hunks: -28,9 +28,19; -388,6 +398,79 @@ def quant_gemm2_input(inter: torch.Tensor) -> torch.Tensor:; symbols: quant_gemm2_input, test_muse_spark_online_nvfp4_moe_numeric, quantized, test_muse_spark_rejects_unsupported_online_moe，涉及 `quant_gemm2_input, test_muse_spark_online_nvfp4_moe_numeric, quantized`；`tests/kernels/moe/muse_spark_utils.py` modified +12/-5 (17 lines); hunks: -16,7 +16,10; -30,12 +33,12; symbols: nvfp4_quant_config, make_runner，涉及 `nvfp4_quant_config, make_runner`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +63/-10 (73 lines); hunks: -6,7 +6,7; -54,7 +54,10; symbols: _get_quant_method, __init__, process_weights_after_loading, _prepared_nvfp4_experts
  - `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +83/-0 (83 lines); hunks: -28,9 +28,19; -388,6 +398,79 @@ def quant_gemm2_input(inter: torch.Tensor) -> torch.Tensor:; symbols: quant_gemm2_input, test_muse_spark_online_nvfp4_moe_numeric, quantized, test_muse_spark_rejects_unsupported_online_moe
  - `tests/kernels/moe/muse_spark_utils.py` modified +12/-5 (17 lines); hunks: -16,7 +16,10; -30,12 +33,12; symbols: nvfp4_quant_config, make_runner
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -6,7 +6,7 @@
-from typing import Any, cast
+from typing import Any
@@ -54,7 +54,10 @@
-from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
+from vllm.model_executor.layers.quantization.base_config import (
+    QuantizationConfig,
diff -- tests/kernels/moe/test_muse_spark_trtllm_moe.py
@@ -28,9 +28,19 @@
+from vllm.config.quantization import QuantizationConfigArgs
+from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
+from vllm.model_executor.layers.quantization.online.base import (
+    OnlineQuantizationConfig,
+)
+from vllm.model_executor.layers.quantization.online.nvfp4 import (
diff -- tests/kernels/moe/muse_spark_utils.py
@@ -16,7 +16,10 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +63/-10
  - tests: `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +83/-0; `tests/kernels/moe/muse_spark_utils.py` modified +12/-5
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `tests/kernels/moe/muse_spark_utils.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67382 - [ROCm][Spec Decode][Muse Spark] Fuse the DSpark Markov sampling steps

- 链接: https://github.com/vllm-project/vllm/pull/67382
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_fused_markov_sampling.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/amd/ops/fused_markov_sampling.py`；关联提交 `836a8139988b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+889/-0，可读 patch 935 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` added +477/-0 (477 lines); hunks: -0,0 +1,477; symbols: _MarkovHead, __init__, _DraftModel, compute_draft_logits，涉及 `_MarkovHead, __init__, _DraftModel`；`vllm/models/muse_spark/amd/ops/fused_markov_sampling.py` added +397/-0 (397 lines); hunks: -0,0 +1,397; symbols: use_fused_markov_sampling, _markov_round_kernel, MuseSparkFusedMarkov, __init__，涉及 `use_fused_markov_sampling, _markov_round_kernel, MuseSparkFusedMarkov`；`vllm/models/muse_spark/amd/dspark.py` modified +7/-0 (7 lines); hunks: -33,6 +33,10; -349,6 +353,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` added +477/-0 (477 lines); hunks: -0,0 +1,477; symbols: _MarkovHead, __init__, _DraftModel, compute_draft_logits
  - `vllm/models/muse_spark/amd/ops/fused_markov_sampling.py` added +397/-0 (397 lines); hunks: -0,0 +1,397; symbols: use_fused_markov_sampling, _markov_round_kernel, MuseSparkFusedMarkov, __init__
  - `vllm/models/muse_spark/amd/dspark.py` modified +7/-0 (7 lines); hunks: -33,6 +33,10; -349,6 +353,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_fused_markov_sampling.py
@@ -0,0 +1,477 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark's fused ROCm DSpark Markov sampling against the stock loop.
+The stock loop (`DSparkSpeculator._sample_sequential` without a
+`sample_sequential` hook) and the fused launches run on the same random Markov
+head, base logits and sampling state. They share the bias GEMM, so the drafted
diff -- vllm/models/muse_spark/amd/ops/fused_markov_sampling.py
@@ -0,0 +1,397 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark DSpark sequential Markov sampling, fused for ROCm gfx950.
+`DSparkSpeculator._sample_markov_chain` runs many small kernels for each of
+its draft steps: the Markov embedding of the previous token, the bias GEMM over
+the draft vocabulary, the bias add, the output logit transform (Muse Spark:
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -33,6 +33,10 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` added +477/-0
  - runtime: `vllm/models/muse_spark/amd/ops/fused_markov_sampling.py` added +397/-0; `vllm/models/muse_spark/amd/dspark.py` modified +7/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_fused_markov_sampling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67306 - [ROCm][Muse Spark] Decode MoE on native routes

- 链接: https://github.com/vllm-project/vllm/pull/67306
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/distributed/test_muse_spark_decode_moe.py`, `tests/kernels/test_muse_spark_rocm_decode_moe.py`, `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/ops/compact_moe.py` 等 7 个文件；关联提交 `98e35c3e09c0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 10 个文件，+2056/-6，可读 patch 2164 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/decode_moe.py` added +461/-0 (461 lines); hunks: -0,0 +1,461; symbols: StageKernels, _aiter_kernels_available, MuseSparkDecodeMoE, create，涉及 `StageKernels, _aiter_kernels_available, MuseSparkDecodeMoE`；`vllm/models/muse_spark/amd/ops/compact_moe.py` added +452/-0 (452 lines); hunks: -0,0 +1,452; symbols: TileConfig, tile_config, _on_gfx950, supports_compact_moe，涉及 `TileConfig, tile_config, _on_gfx950`；`vllm/models/muse_spark/amd/ops/decode_moe.py` added +370/-0 (370 lines); hunks: -0,0 +1,370; symbols: _decode_moe_prep_kernel, supports_decode_moe_prep, decode_moe_prep, _sort_quant_kernel，涉及 `_decode_moe_prep_kernel, supports_decode_moe_prep, decode_moe_prep`；`vllm/models/muse_spark/amd/model.py` modified +12/-2 (14 lines); hunks: -77,6 +77,7; -347,6 +348,7 @@ def __init__(; symbols: __init__, _load_router_weight, fold_router_output_multiplier, _router_logits，涉及 `__init__, _load_router_weight, fold_router_output_multiplier`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/decode_moe.py` added +461/-0 (461 lines); hunks: -0,0 +1,461; symbols: StageKernels, _aiter_kernels_available, MuseSparkDecodeMoE, create
  - `vllm/models/muse_spark/amd/ops/compact_moe.py` added +452/-0 (452 lines); hunks: -0,0 +1,452; symbols: TileConfig, tile_config, _on_gfx950, supports_compact_moe
  - `vllm/models/muse_spark/amd/ops/decode_moe.py` added +370/-0 (370 lines); hunks: -0,0 +1,370; symbols: _decode_moe_prep_kernel, supports_decode_moe_prep, decode_moe_prep, _sort_quant_kernel
  - `vllm/models/muse_spark/amd/model.py` modified +12/-2 (14 lines); hunks: -77,6 +77,7; -347,6 +348,7 @@ def __init__(; symbols: __init__, _load_router_weight, fold_router_output_multiplier, _router_logits
  - `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +10/-4 (14 lines); hunks: -118,15 +118,18 @@ def _reduce_splits_kernel(; -142,6 +145,9 @@ def router_bf16x3_gemm(x: torch.Tensor, planes: torch.Tensor...; symbols: _reduce_splits_kernel, router_bf16x3_gemm
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/decode_moe.py
@@ -0,0 +1,461 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark decode-size MoE layer on native routes (ROCm gfx950, EP AITER MXFP4).
+The AITER MoE path repeats each token's pre-expert-normed row once per route and
+runs the experts on `T * top_k` rows. Here a call of at most `MAX_TOKENS` tokens
+runs the whole layer on the layer's own weights:
diff -- vllm/models/muse_spark/amd/ops/compact_moe.py
@@ -0,0 +1,452 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Adapted from SGLang's compact A4 MoE kernels
+# (python/sglang/kernels/ops/moe/mxfp4_compact_a4_moe.py, Apache-2.0).
+"""Compact MXFP4 experts for small Muse Spark decode calls (ROCm gfx950).
+For the `[T, top_k]` routes of T MXFP4-quantized rows over this rank's local
diff -- vllm/models/muse_spark/amd/ops/decode_moe.py
@@ -0,0 +1,370 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/decode_moe.py` added +461/-0; `vllm/models/muse_spark/amd/ops/compact_moe.py` added +452/-0; `vllm/models/muse_spark/amd/ops/decode_moe.py` added +370/-0; `vllm/models/muse_spark/amd/model.py` modified +12/-2; `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +10/-4
  - tests: `tests/kernels/test_muse_spark_rocm_decode_moe.py` added +558/-0; `tests/distributed/test_muse_spark_decode_moe.py` added +183/-0
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/test_muse_spark_rocm_decode_moe.py`, `tests/distributed/test_muse_spark_decode_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67340 - [Spec Decode][ROCm][Muse Spark] FP8 DSpark draft through the speculative config

- 链接: https://github.com/vllm-project/vllm/pull/67340
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_draft_fp8.py`, `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/common/layers.py`；关联提交 `9b1d98140f2a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+505/-15，可读 patch 703 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_draft_fp8.py` added +353/-0 (353 lines); hunks: -0,0 +1,353; symbols: _checkpoint_tensors, checkpoints, _vllm_config, _load_draft，涉及 `_checkpoint_tensors, checkpoints, _vllm_config`；`vllm/models/muse_spark/amd/dspark.py` modified +49/-4 (53 lines); hunks: -10,10 +10,16; -84,6 +90,24 @@ def forward( # type: ignore[override]; symbols: forward, _weight_rows, MuseSparkDSparkModel, __init__，涉及 `forward, _weight_rows, MuseSparkDSparkModel`；`vllm/models/muse_spark/common/layers.py` modified +5/-1 (6 lines); hunks: -413,7 +413,11 @@ def load_weights(; symbols: load_weights，涉及 `load_weights`；`vllm/model_executor/models/qwen3_dspark.py` modified +3/-0 (3 lines); hunks: -25,6 +25,7; -67,6 +68,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_draft_fp8.py` added +353/-0 (353 lines); hunks: -0,0 +1,353; symbols: _checkpoint_tensors, checkpoints, _vllm_config, _load_draft
  - `vllm/models/muse_spark/amd/dspark.py` modified +49/-4 (53 lines); hunks: -10,10 +10,16; -84,6 +90,24 @@ def forward( # type: ignore[override]; symbols: forward, _weight_rows, MuseSparkDSparkModel, __init__
  - `vllm/models/muse_spark/common/layers.py` modified +5/-1 (6 lines); hunks: -413,7 +413,11 @@ def load_weights(; symbols: load_weights
  - `vllm/model_executor/models/qwen3_dspark.py` modified +3/-0 (3 lines); hunks: -25,6 +25,7; -67,6 +68,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_draft_fp8.py
@@ -0,0 +1,353 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Online FP8 weights of the Muse Spark DSpark draft on ROCm.
+`speculative_config.quantization="fp8_per_channel"` (`fc` and the decoder
+linears) and `draft_lm_head_quantization="fp8"` (the draft's own lm_head and
+Markov head): a tiny draft checkpoint loaded through the real loader against the
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -10,10 +10,16 @@
+from vllm.distributed import get_tensor_model_parallel_world_size
-from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.linear import LinearBase, ReplicatedLinear
+from vllm.model_executor.layers.quantization.online.lm_head import (
+    lm_head_padding_size,
+    lm_head_quant_method,
diff -- vllm/models/muse_spark/common/layers.py
@@ -413,7 +413,11 @@ def load_weights(
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_draft_fp8.py` added +353/-0
  - runtime: `vllm/models/muse_spark/amd/dspark.py` modified +49/-4; `vllm/models/muse_spark/common/layers.py` modified +5/-1; `vllm/model_executor/models/qwen3_dspark.py` modified +3/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_draft_fp8.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #69975 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/69975
- 状态/时间: merged / 2026-11-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py`；关联提交 `848b88cdebd0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 18 个文件，+1/-432，可读 patch 642 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py` modified +0/-20 (20 lines); hunks: -102,15 +102,6 @@ def run(; -121,17 +112,6 @@ def run(; symbols: run, AttentionProvider, AttentionBoundaryProvider，涉及 `run, AttentionProvider, AttentionBoundaryProvider`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py` modified +0/-20 (20 lines); hunks: -102,15 +102,6 @@ def run(; -121,17 +112,6 @@ def run(; symbols: run, AttentionProvider, AttentionBoundaryProvider
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py
@@ -102,15 +102,6 @@ def run(
-class AttentionProvider(Provider, Protocol):
-    """The attention: QKV front (QKV GEMM, QK norm, RoPE, KV insert), the
-    attention core with o-norm and sigmoid gate, and o_proj. `x` bf16 [b, H]
-    in; returns the bf16 [b, H] tensor holding this rank's row-parallel o_proj
-    partial (before the all-reduce)."""
-    def run(self, step: Step, metadata: Any, x: torch.Tensor) -> torch.Tensor: ...
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py` modified +0/-20
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/providers.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #63078 - [Bugfix][Muse Spark] Keep the FP32 RoPE tables in FP32

- 状态/时间: merged / 2026-11-26T01:54:37Z
- 人工通读全部 10 个文件的改动，+382/−10，完整 diff 共 534 行。[上游 PR](https://github.com/vllm-project/vllm/pull/63078)

DSpark 草稿模型与第 0 层共用 RoPE 表。关闭自定义 RoPE 时，原先预计算上下文 KV 会通过模块调用把 FP32 表替换成 BF16 副本，后续旋转会读到已经舍入的表。

NVIDIA 与 AMD 的 MuseSparkDSparkModel.precompute_and_store_context_kv 都改为显式调用 forward_cuda。RotaryEmbedding.forward_cuda 直接传入同设备上的原始表。vLLM C++ provider 允许 BF16 Q/K 配二维 FP32 表。按模型精度计算的 provider 仍可能在旋转时对取出的行舍入。 [固定版本源码](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/muse_spark/nvidia/dspark.py#L399)

```python
all_k_flat, _ = self._rotary_emb.forward_cuda(
```

改动涉及两套 dspark.py、rotary_embedding/base.py、kernels/vllm_c.py、两份 Buildkite 配置和四份测试。tests/models/test_muse_spark_fp32_rope.py 在选中 kernel provider 时，以 FP64 参考实现校验上下文 K 和未融合的 Q/K。编译测试检查表的对象和内容是否保留。CUDA 和 ROCm 应分别覆盖对应的 provider。

### PR #62891 - [MyPy][9/N] Parent rollups and enable `tests/`

- 链接: https://github.com/vllm-project/vllm/pull/62891
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_nvidia_shared_rope.py`, `tests/models/test_muse_spark_rocm_draft_fp8.py`, `tests/models/test_muse_spark_rocm_drafter.py`, `tests/models/test_muse_spark_rocm_fused_markov_sampling.py`, `tests/models/test_muse_spark_rocm_loading.py` 等 7 个文件；关联提交 `deeb0ad9511b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 93 个文件，+433/-348，可读 patch 2703 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_loading.py` modified +11/-6 (17 lines); hunks: -215,7 +215,12 @@ def test_router_weight_reload_refolds_and_preserves_planes(...; -260,13 +265,13 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_router_weight_reload_refolds_and_preserves_planes, test_aiter_kv_workspace_only_for_cache_readers，涉及 `test_router_weight_reload_refolds_and_preserves_planes, test_aiter_kv_workspace_only_for_cache_readers`；`tests/models/test_muse_spark_rocm_mono.py` modified +7/-4 (11 lines); hunks: -276,11 +276,14 @@ def test_kv_cache_guard_accepts_only_dense_bf16_lbhnc() ->...; -566,7 +569,7 @@ def __init__(self, model, dims: MonoDims, bnd: int) -> None:; symbols: test_kv_cache_guard_accepts_only_dense_bf16_lbhnc, __init__，涉及 `test_kv_cache_guard_accepts_only_dense_bf16_lbhnc, __init__`；`tests/models/test_muse_spark_rocm_drafter.py` modified +2/-2 (4 lines); hunks: -474,7 +474,7 @@ def _run_drafter(tiny: TinyDraft, step: DraftStep, **kw):; -522,7 +522,7 @@ def test_second_step_reuses_the_descriptor_table(tiny_draft)...; symbols: _run_drafter, test_second_step_reuses_the_descriptor_table，涉及 `_run_drafter, test_second_step_reuses_the_descriptor_table`；`tests/models/test_muse_spark_rocm_fused_markov_sampling.py` modified +2/-0 (2 lines); hunks: -367,6 +367,7 @@ def test_fused_markov_is_deterministic(fp64):; -459,6 +460,7 @@ def test_fused_markov_hook_drafts_what_the_stock_loop_drafts...; symbols: test_fused_markov_is_deterministic, test_fused_markov_hook_drafts_what_the_stock_loop_drafts, run，涉及 `test_fused_markov_is_deterministic, test_fused_markov_hook_drafts_what_the_stock_loop_drafts, run`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_loading.py` modified +11/-6 (17 lines); hunks: -215,7 +215,12 @@ def test_router_weight_reload_refolds_and_preserves_planes(...; -260,13 +265,13 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_router_weight_reload_refolds_and_preserves_planes, test_aiter_kv_workspace_only_for_cache_readers
  - `tests/models/test_muse_spark_rocm_mono.py` modified +7/-4 (11 lines); hunks: -276,11 +276,14 @@ def test_kv_cache_guard_accepts_only_dense_bf16_lbhnc() ->...; -566,7 +569,7 @@ def __init__(self, model, dims: MonoDims, bnd: int) -> None:; symbols: test_kv_cache_guard_accepts_only_dense_bf16_lbhnc, __init__
  - `tests/models/test_muse_spark_rocm_drafter.py` modified +2/-2 (4 lines); hunks: -474,7 +474,7 @@ def _run_drafter(tiny: TinyDraft, step: DraftStep, **kw):; -522,7 +522,7 @@ def test_second_step_reuses_the_descriptor_table(tiny_draft)...; symbols: _run_drafter, test_second_step_reuses_the_descriptor_table
  - `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` modified +2/-0 (2 lines); hunks: -367,6 +367,7 @@ def test_fused_markov_is_deterministic(fp64):; -459,6 +460,7 @@ def test_fused_markov_hook_drafts_what_the_stock_loop_drafts...; symbols: test_fused_markov_is_deterministic, test_fused_markov_hook_drafts_what_the_stock_loop_drafts, run
  - `tests/models/test_muse_spark_nvidia_shared_rope.py` modified +1/-0 (1 lines); hunks: -44,4 +44,5 @@ def test_target_layers_share_fp32_rope_cache(monkeypatch, defa...; symbols: test_target_layers_share_fp32_rope_cache
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -215,7 +215,12 @@ def test_router_weight_reload_refolds_and_preserves_planes(monkeypatch) -> None:
-    moe.router.weight_loader = ReplicatedLinear.weight_loader.__get__(moe.router)
+    monkeypatch.setattr(
+        moe.router,
+        "weight_loader",
+        ReplicatedLinear.weight_loader.__get__(moe.router),
+        raising=False,
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -276,11 +276,14 @@ def test_kv_cache_guard_accepts_only_dense_bf16_lbhnc() -> None:
-    assert kv_cache_refusal(lhbnc.transpose(0, 1), 2).startswith("kv:stride")
+    assert (reason := kv_cache_refusal(lhbnc.transpose(0, 1), 2)) is not None
+    assert reason.startswith("kv:stride")
-    assert kv_cache_refusal(fp8, 2).startswith("kv:torch.float8")
+    assert (reason := kv_cache_refusal(fp8, 2)) is not None
+    assert reason.startswith("kv:torch.float8")
diff -- tests/models/test_muse_spark_rocm_drafter.py
@@ -474,7 +474,7 @@ def _run_drafter(tiny: TinyDraft, step: DraftStep, **kw):
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +11/-6; `tests/models/test_muse_spark_rocm_mono.py` modified +7/-4; `tests/models/test_muse_spark_rocm_drafter.py` modified +2/-2; `tests/models/test_muse_spark_rocm_fused_markov_sampling.py` modified +2/-0; `tests/models/test_muse_spark_nvidia_shared_rope.py` modified +1/-0; `tests/models/test_muse_spark_rocm_draft_fp8.py` modified +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`, `tests/models/test_muse_spark_rocm_mono.py`, `tests/models/test_muse_spark_rocm_drafter.py`, `tests/models/test_muse_spark_rocm_fused_markov_sampling.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67380 - [ROCm][Muse Spark] Ulysses sequence parallelism for TEP prefill

- 链接: https://github.com/vllm-project/vllm/pull/67380
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/kernels/moe/test_muse_spark_router.py`, `tests/kernels/test_muse_spark_rocm_decode_moe.py`, `tests/models/test_muse_spark_rocm_ulysses_sp.py`, `vllm/models/muse_spark/amd/decode_moe.py` 等 10 个文件；关联提交 `16fef5a2524a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1617/-37，可读 patch 1947 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_ulysses_sp.py` added +482/-0 (482 lines); hunks: -0,0 +1,482; symbols: _config, _all_steps_captured, test_ulysses_prefill_rejects_invalid_options, test_ulysses_prefill_refuses_lora，涉及 `_config, _all_steps_captured, test_ulysses_prefill_rejects_invalid_options`；`vllm/models/muse_spark/amd/ulysses_sp.py` added +391/-0 (391 lines); hunks: -0,0 +1,391; symbols: _mode, _enabled_option, output_only, _eager_min_tokens，涉及 `_mode, _enabled_option, output_only`；`vllm/models/muse_spark/amd/model.py` modified +181/-11 (192 lines); hunks: -77,6 +77,7; -178,6 +179,13 @@ def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:; symbols: reduce_scatter, UlyssesShard, norm_residual_then_norm, _pool，涉及 `reduce_scatter, UlyssesShard, norm_residual_then_norm`；`vllm/models/muse_spark/amd/ops/fp8_a2a.py` added +162/-0 (162 lines); hunks: -0,0 +1,162; symbols: row_bytes, _quant_pack_kernel, _dequant_unpack_kernel, quant_pack，涉及 `row_bytes, _quant_pack_kernel, _dequant_unpack_kernel`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_ulysses_sp.py` added +482/-0 (482 lines); hunks: -0,0 +1,482; symbols: _config, _all_steps_captured, test_ulysses_prefill_rejects_invalid_options, test_ulysses_prefill_refuses_lora
  - `vllm/models/muse_spark/amd/ulysses_sp.py` added +391/-0 (391 lines); hunks: -0,0 +1,391; symbols: _mode, _enabled_option, output_only, _eager_min_tokens
  - `vllm/models/muse_spark/amd/model.py` modified +181/-11 (192 lines); hunks: -77,6 +77,7; -178,6 +179,13 @@ def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:; symbols: reduce_scatter, UlyssesShard, norm_residual_then_norm, _pool
  - `vllm/models/muse_spark/amd/ops/fp8_a2a.py` added +162/-0 (162 lines); hunks: -0,0 +1,162; symbols: row_bytes, _quant_pack_kernel, _dequant_unpack_kernel, quant_pack
  - `vllm/models/muse_spark/amd/decode_moe.py` modified +133/-17 (150 lines); hunks: -19,6 +19,9; -82,6 +85,18 @@ def _aiter_kernels_available() -> bool:; symbols: _aiter_kernels_available, _prequant_kernels_available, MuseSparkDecodeMoE, native_routes_moe
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_ulysses_sp.py
@@ -0,0 +1,482 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark ROCm Ulysses prefill: option parsing, the all-to-all layouts on a
+`TokenShard` (gloo, CPU) and, on gfx950 at TEP2, a random-weight model against
+the token-sharded stream without Ulysses."""
+import json
diff -- vllm/models/muse_spark/amd/ulysses_sp.py
@@ -0,0 +1,391 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Ulysses attention for Muse Spark prefill on ROCm.
+Enabled with `additional_config={"ulysses_prefill": "full"}` (default "off"). It runs
+on eager steps whose residual stream is token-sharded across the TP group
+(`TokenShard` in `model.py`) and replaces what that stream does around attention
diff -- vllm/models/muse_spark/amd/model.py
@@ -77,6 +77,7 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_ulysses_sp.py` added +482/-0; `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +128/-0
  - runtime: `vllm/models/muse_spark/amd/ulysses_sp.py` added +391/-0; `vllm/models/muse_spark/amd/model.py` modified +181/-11; `vllm/models/muse_spark/amd/ops/fp8_a2a.py` added +162/-0; `vllm/models/muse_spark/amd/decode_moe.py` modified +133/-17; `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +40/-9; `vllm/models/muse_spark/common/moe.py` modified +27/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_ulysses_sp.py`, `tests/kernels/test_muse_spark_rocm_decode_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #70963 - [CI][ROCm] Fix mypy in Muse Spark Ulysses tests

- 链接: https://github.com/vllm-project/vllm/pull/70963
- 状态/时间: merged / 2026-12-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_ulysses_sp.py`；关联提交 `926791a3fec9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+18/-12，可读 patch 74 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_ulysses_sp.py` modified +18/-12 (30 lines); hunks: -6,6 +6,8; -28,6 +30,9; symbols: _random_weights, _tiny_llm, _prompt_logprobs, test_ulysses_prefill_matches_the_token_sharded_stream，涉及 `_random_weights, _tiny_llm, _prompt_logprobs`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_ulysses_sp.py` modified +18/-12 (30 lines); hunks: -6,6 +6,8; -28,6 +30,9; symbols: _random_weights, _tiny_llm, _prompt_logprobs, test_ulysses_prefill_matches_the_token_sharded_stream
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_ulysses_sp.py
@@ -6,6 +6,8 @@
+from pathlib import Path
+from typing import TYPE_CHECKING
@@ -28,6 +30,9 @@
+if TYPE_CHECKING:
+    from vllm import LLM
@@ -262,11 +267,13 @@ def _random_weights(model: torch.nn.Module) -> int:
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_ulysses_sp.py` modified +18/-12
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_ulysses_sp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71226 - [Model][Muse Spark] Run online-quantized experts on TRT-LLM MoE under MegaMoE

- 链接: https://github.com/vllm-project/vllm/pull/71226
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/model.py`；关联提交 `c4a5319a5854`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+19/-5，可读 patch 39 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/model.py` modified +19/-5 (24 lines); hunks: -433,8 +433,23 @@ def __init__(; -528,10 +543,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/model.py` modified +19/-5 (24 lines); hunks: -433,8 +433,23 @@ def __init__(; -528,10 +543,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -433,8 +433,23 @@ def __init__(
-        self.use_mega_moe = mega_backend
-        self.is_nvfp4_mega_moe = mega_backend and layer_is_nvfp4
+        # The NVFP4 megakernel needs static GEMM2 input scales, so experts
+        # quantized online (nvfp4_per_token) run the stock TRT-LLM experts.
+        online_config = getattr(quant_config, "online_quantization_config", None)
+        online_experts = online_config is not None and bool(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/model.py` modified +19/-5
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/model.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #67392 - [ROCm][Perf][Muse Spark] Run the PTPC FP8 routed experts through AITER with `--moe-backend aiter`

- 链接: https://github.com/vllm-project/vllm/pull/67392
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/kernels/test_muse_spark_rocm_decode_moe.py`, `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `9b17e4f68854`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+218/-59，可读 patch 602 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +39/-15 (54 lines); hunks: -28,6 +28,8; -145,9 +147,9 @@ def validate_mxfp4_deployment(moe_config: FusedMoEConfig) ->...; symbols: validate_mxfp4_deployment, validate_fp8_deployment, get_fused_moe_quant_config, MuseSparkAiterExperts，涉及 `validate_mxfp4_deployment, validate_fp8_deployment, get_fused_moe_quant_config`；`vllm/models/muse_spark/amd/model.py` modified +16/-6 (22 lines); hunks: -82,7 +82,8; -402,22 +403,31 @@ def _router_logits(; symbols: _router_logits, _experts_take_expanded_input, _pool，涉及 `_router_logits, _experts_take_expanded_input, _pool`；`vllm/models/muse_spark/amd/decode_moe.py` modified +5/-3 (8 lines); hunks: -39,7 +39,7; -140,7 +140,7 @@ def kernels(self, moe: "MuseSparkMoE", num_tokens: int) -> S...; symbols: kernels, native_routes_token_counts，涉及 `kernels, native_routes_token_counts`；`tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +111/-32 (143 lines); hunks: -25,15 +25,18; -49,15 +52,20; symbols: _rms_norm, _route_launcher, launch, test_muse_aiter_experts_expand_routes_with_unit_weights，涉及 `_rms_norm, _route_launcher, launch`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +39/-15 (54 lines); hunks: -28,6 +28,8; -145,9 +147,9 @@ def validate_mxfp4_deployment(moe_config: FusedMoEConfig) ->...; symbols: validate_mxfp4_deployment, validate_fp8_deployment, get_fused_moe_quant_config, MuseSparkAiterExperts
  - `vllm/models/muse_spark/amd/model.py` modified +16/-6 (22 lines); hunks: -82,7 +82,8; -402,22 +403,31 @@ def _router_logits(; symbols: _router_logits, _experts_take_expanded_input, _pool
  - `vllm/models/muse_spark/amd/decode_moe.py` modified +5/-3 (8 lines); hunks: -39,7 +39,7; -140,7 +140,7 @@ def kernels(self, moe: "MuseSparkMoE", num_tokens: int) -> S...; symbols: kernels, native_routes_token_counts
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +111/-32 (143 lines); hunks: -25,15 +25,18; -49,15 +52,20; symbols: _rms_norm, _route_launcher, launch, test_muse_aiter_experts_expand_routes_with_unit_weights
  - `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +47/-3 (50 lines); hunks: -2,6 +2,8; -10,7 +12,12; symbols: _per_route_and_native, test_decode_moe_takes_only_the_mxfp4_experts, rocm_aiter_moe, test_rocm_prefill_moe_prequant_rows_match_the_bf16_rows
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -28,6 +28,8 @@
+    AiterExperts,
+    AiterFp8ChannelExperts,
@@ -145,9 +147,9 @@ def validate_mxfp4_deployment(moe_config: FusedMoEConfig) -> None:
-    if moe_config.moe_backend != "triton":
+    if moe_config.moe_backend not in ("triton", "aiter"):
-            "Muse Spark FP8 on ROCm requires the Triton MoE backend; got "
diff -- vllm/models/muse_spark/amd/model.py
@@ -82,7 +82,8 @@
-    MuseSparkQuarkOCPMXFusedMoE,
+    MuseSparkAiterMxfp4Experts,
+    MuseSparkAiterRouteExperts,
@@ -402,22 +403,31 @@ def _router_logits(
-        """Whether the experts consume one input row per route (AITER MXFP4)."""
+        """Whether the experts consume one input row per route (AITER)."""
diff -- vllm/models/muse_spark/amd/decode_moe.py
@@ -39,7 +39,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +39/-15; `vllm/models/muse_spark/amd/model.py` modified +16/-6; `vllm/models/muse_spark/amd/decode_moe.py` modified +5/-3
  - tests: `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +111/-32; `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +47/-3
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/kernels/test_muse_spark_rocm_decode_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #63729 - [ROCm][Muse Spark] Support EPLB with FP8 and BF16 experts

- 链接: https://github.com/vllm-project/vllm/pull/63729
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`, `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/model.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`, `vllm/models/muse_spark/common/moe.py`；关联提交 `62c5e884da90`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+506/-34，可读 patch 637 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/moe.py` modified +36/-27 (63 lines); hunks: -6,6 +6,7; -169,9 +170,39 @@ class MuseSparkConsolidatedRoutedExperts(RoutedExperts):; symbols: MuseSparkConsolidatedRoutedExperts, _physical_slots, load_weights, _load_expert，涉及 `MuseSparkConsolidatedRoutedExperts, _physical_slots, load_weights`；`tests/models/test_muse_spark_rocm_loading.py` modified +36/-0 (36 lines); hunks: -208,6 +208,42 @@ def _per_expert(self, weights):; symbols: _per_expert, test_consolidated_loader_fills_every_initial_redundant_replica, weight_loader, test_router_weight_reload_refolds_and_preserves_planes，涉及 `_per_expert, test_consolidated_loader_fills_every_initial_redundant_replica, weight_loader`；`vllm/models/muse_spark/amd/model.py` modified +16/-2 (18 lines); hunks: -266,8 +266,20 @@ def __init__(; -346,6 +358,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/models/muse_spark/amd/muse_moe_runner.py` modified +7/-4 (11 lines); hunks: -112,10 +112,6 @@ def _validate_tp_post_norm_deployment(; -140,6 +136,8 @@ def validate_bf16_deployment(moe_config: FusedMoEConfig) ->...; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment，涉及 `_validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/moe.py` modified +36/-27 (63 lines); hunks: -6,6 +6,7; -169,9 +170,39 @@ class MuseSparkConsolidatedRoutedExperts(RoutedExperts):; symbols: MuseSparkConsolidatedRoutedExperts, _physical_slots, load_weights, _load_expert
  - `tests/models/test_muse_spark_rocm_loading.py` modified +36/-0 (36 lines); hunks: -208,6 +208,42 @@ def _per_expert(self, weights):; symbols: _per_expert, test_consolidated_loader_fills_every_initial_redundant_replica, weight_loader, test_router_weight_reload_refolds_and_preserves_planes
  - `vllm/models/muse_spark/amd/model.py` modified +16/-2 (18 lines); hunks: -266,8 +266,20 @@ def __init__(; -346,6 +358,8 @@ def __init__(; symbols: __init__
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +7/-4 (11 lines); hunks: -112,10 +112,6 @@ def _validate_tp_post_norm_deployment(; -140,6 +136,8 @@ def validate_bf16_deployment(moe_config: FusedMoEConfig) ->...; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, validate_mxfp4_deployment, validate_fp8_deployment
  - `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +132/-1 (133 lines); hunks: -14,9 +14,15; -1265,3 +1271,128 @@ def test_unsupported_online_expert_targets_raise(; symbols: test_unsupported_online_expert_targets_raise, _eplb_checkpoint, test_eplb_replicas_and_moved_experts_keep_the_layer_output, _layer
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/moe.py
@@ -6,6 +6,7 @@
+from vllm.distributed.eplb.eplb_state import EplbState
@@ -169,9 +170,39 @@ class MuseSparkConsolidatedRoutedExperts(RoutedExperts):
+    def _physical_slots(self) -> list[list[int]]:
+        """Each logical expert's initial physical slots; [[0], [1], ...] without
+        redundant experts."""
+        num_logical = self.moe_config.num_logical_experts
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -208,6 +208,42 @@ def _per_expert(self, weights):
+@pytest.mark.parametrize("num_physical", [4, 6])
+def test_consolidated_loader_fills_every_initial_redundant_replica(
+    num_physical: int,
+) -> None:
+    """Slots filled match EplbState.build_initial_global_physical_to_logical_map;
+    without redundant experts that is one call per expert, as before EPLB."""
diff -- vllm/models/muse_spark/amd/model.py
@@ -266,8 +266,20 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/moe.py` modified +36/-27; `vllm/models/muse_spark/amd/model.py` modified +16/-2; `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +7/-4
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +36/-0; `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py` modified +132/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`, `tests/kernels/moe/test_muse_spark_rocm_bf16_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #70858 - [CI] Add pre-commit dead code check using unref

- 链接: https://github.com/vllm-project/vllm/pull/70858
- 状态/时间: merged / 2026-12-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/omni.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`；关联提交 `0e7d89931640`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 194 个文件，+1870/-581，可读 patch 4925 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/common/omni.py` modified +0/-4 (4 lines); hunks: -18,7 +18,6; -42,9 +41,6；`vllm/models/muse_spark/nvidia/mega_moe.py` modified +0/-2 (2 lines); hunks: -21,7 +21,6; -36,7 +35,6。
- 代码 diff 细节:
  - `vllm/models/muse_spark/common/omni.py` modified +0/-4 (4 lines); hunks: -18,7 +18,6; -42,9 +41,6
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +0/-2 (2 lines); hunks: -21,7 +21,6; -36,7 +35,6
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/common/omni.py
@@ -18,7 +18,6 @@
-from vllm.logger import init_logger
@@ -42,9 +41,6 @@
-logger = init_logger(__name__)
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -21,7 +21,6 @@
-from vllm.logger import init_logger
@@ -36,7 +35,6 @@
-logger = init_logger(__name__)
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/common/omni.py` modified +0/-4; `vllm/models/muse_spark/nvidia/mega_moe.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/common/omni.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #62530 - [ROCm][CI] Bump the ROCm 10.1 image to torch 2.14

- 链接: https://github.com/vllm-project/vllm/pull/62530
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/ulysses_sp.py`；关联提交 `eca2dfecd062`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+77/-69，可读 patch 234 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/ulysses_sp.py` modified +4/-1 (5 lines); hunks: -292,7 +292,10 @@ def a2a_heads_to_tokens(; symbols: a2a_heads_to_tokens，涉及 `a2a_heads_to_tokens`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/ulysses_sp.py` modified +4/-1 (5 lines); hunks: -292,7 +292,10 @@ def a2a_heads_to_tokens(; symbols: a2a_heads_to_tokens
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/ulysses_sp.py
@@ -292,7 +292,10 @@ def a2a_heads_to_tokens(
-        dist.all_to_all_single(recv, send, group=_group())
+        # torch >= 2.14 requires dim 0 to split evenly across the group.
+        dist.all_to_all_single(
+            recv.view(shard.world, -1), send.view(shard.world, -1), group=_group()
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/ulysses_sp.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/amd/ulysses_sp.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #71117 - [Model] Add Ergo support

- 链接: https://github.com/vllm-project/vllm/pull/71117
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_moe_finalize.py`, `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`；关联提交 `d6ee23fd2e8e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+6840/-279，可读 patch 8220 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +3/-3 (6 lines); hunks: -42,6 +42,9; -75,9 +78,6；`vllm/models/muse_spark/amd/decode_moe.py` modified +2/-2 (4 lines); hunks: -34,10 +34,10；`vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +3/-1 (4 lines); hunks: -49,6 +49,9; -90,7 +93,6；`tests/kernels/moe/test_muse_spark_moe_finalize.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +3/-3 (6 lines); hunks: -42,6 +42,9; -75,9 +78,6
  - `vllm/models/muse_spark/amd/decode_moe.py` modified +2/-2 (4 lines); hunks: -34,10 +34,10
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +3/-1 (4 lines); hunks: -49,6 +49,9; -90,7 +93,6
  - `tests/kernels/moe/test_muse_spark_moe_finalize.py` modified +1/-1 (2 lines); hunks: -5,7 +5,7
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -42,6 +42,9 @@
+from vllm.model_executor.layers.fused_moe.post_expert_norm import (
+    fused_post_expert_finalize,
+)
@@ -75,9 +78,6 @@
-from vllm.models.muse_spark.common.ops.fused_finalize import (
-    fused_post_expert_finalize,
diff -- vllm/models/muse_spark/amd/decode_moe.py
@@ -34,10 +34,10 @@
-from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm
-from vllm.models.muse_spark.common.ops.fused_finalize import (
+from vllm.model_executor.layers.fused_moe.post_expert_norm import (
+from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -49,6 +49,9 @@
+from vllm.model_executor.layers.fused_moe.post_expert_norm import (
+    fused_post_expert_finalize,
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +3/-3; `vllm/models/muse_spark/amd/decode_moe.py` modified +2/-2; `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +3/-1
  - tests: `tests/kernels/moe/test_muse_spark_moe_finalize.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_moe_finalize.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67145 - [ROCm][Attention] AITER FA: FP8-query prefill attention (use_prefill_query_quantization)

- 链接: https://github.com/vllm-project/vllm/pull/67145
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`；关联提交 `199f4e5a95d2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+325/-9，可读 patch 488 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_loading.py` modified +1/-0 (1 lines); hunks: -305,6 +305,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers，涉及 `test_aiter_kv_workspace_only_for_cache_readers`；`vllm/v1/attention/backends/rocm_aiter_fa.py` modified +114/-7 (121 lines); hunks: -7,17 +7,20; -46,6 +49,8; symbols: AiterChunkSlidingWindowMetadata, AiterChunkContextMetadata, __init__，涉及 `AiterChunkSlidingWindowMetadata, AiterChunkContextMetadata, __init__`；`vllm/config/attention.py` modified +6/-1 (7 lines); hunks: -89,7 +89,12 @@ class AttentionConfig:; symbols: AttentionConfig，涉及 `AttentionConfig`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_loading.py` modified +1/-0 (1 lines); hunks: -305,6 +305,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(; symbols: test_aiter_kv_workspace_only_for_cache_readers
  - `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +114/-7 (121 lines); hunks: -7,17 +7,20; -46,6 +49,8; symbols: AiterChunkSlidingWindowMetadata, AiterChunkContextMetadata, __init__
  - `vllm/config/attention.py` modified +6/-1 (7 lines); hunks: -89,7 +89,12 @@ class AttentionConfig:; symbols: AttentionConfig
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -305,6 +305,7 @@ def test_aiter_kv_workspace_only_for_cache_readers(
+    layer.impl.use_fp8_extend_query = False  # type: ignore[attr-defined]
diff -- vllm/v1/attention/backends/rocm_aiter_fa.py
@@ -7,17 +7,20 @@
+from vllm import _custom_ops as ops
+from vllm.logger import init_logger
+from vllm.platforms.rocm import get_cdna_version
@@ -46,6 +49,8 @@
+logger = init_logger(__name__)
@@ -377,7 +382,7 @@ class AiterChunkSlidingWindowMetadata:
diff -- vllm/config/attention.py
@@ -89,7 +89,12 @@ class AttentionConfig:
-    """If set, quantize query for attention in prefill."""
+    """If set, quantize query for attention in prefill. On ROCM_AITER_FA
+    (gfx942 and gfx950, FP8 KV cache) this applies to the full-attention
+    layers. As in the attention backends that quantize the query with an FP8
+    KV cache, the query uses the layer's static q scale, 1.0 unless the
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +1/-0
  - runtime: `vllm/v1/attention/backends/rocm_aiter_fa.py` modified +114/-7; `vllm/config/attention.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65716 - [ROCm] More gfx1250 models, di, and perf fixes

- 链接: https://github.com/vllm-project/vllm/pull/65716
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_loading.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；关联提交 `1a3421c7ee22`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 26 个文件，+789/-134，可读 patch 1481 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +140/-6 (146 lines); hunks: -5,7 +5,7; -27,6 +27,10; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, MuseSparkAiterFp8Experts, MuseSparkAiterW4A4Experts，涉及 `_validate_tp_post_norm_deployment, validate_bf16_deployment, MuseSparkAiterFp8Experts`；`tests/models/test_muse_spark_rocm_loading.py` modified +1/-1 (2 lines); hunks: -409,7 +409,7 @@ def test_pooler_gemm_dispatch_follows_the_cdna_version(; symbols: test_pooler_gemm_dispatch_follows_the_cdna_version，涉及 `test_pooler_gemm_dispatch_follows_the_cdna_version`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +140/-6 (146 lines); hunks: -5,7 +5,7; -27,6 +27,10; symbols: _validate_tp_post_norm_deployment, validate_bf16_deployment, MuseSparkAiterFp8Experts, MuseSparkAiterW4A4Experts
  - `tests/models/test_muse_spark_rocm_loading.py` modified +1/-1 (2 lines); hunks: -409,7 +409,7 @@ def test_pooler_gemm_dispatch_follows_the_cdna_version(; symbols: test_pooler_gemm_dispatch_follows_the_cdna_version
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -5,7 +5,7 @@
-from dataclasses import dataclass, fields
+from dataclasses import dataclass, fields, replace
@@ -27,6 +27,10 @@
+from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (
+    aiter_triton_kernel_w4a4_moe_forward,
+    shuffle_w4a4_moe_weights,
diff -- tests/models/test_muse_spark_rocm_loading.py
@@ -409,7 +409,7 @@ def test_pooler_gemm_dispatch_follows_the_cdna_version(
-        SimpleNamespace(get_cdna_version=lambda: cdna),
+        SimpleNamespace(get_cdna_version=lambda: cdna, on_gfx1250=lambda: False),
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +140/-6
  - tests: `tests/models/test_muse_spark_rocm_loading.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_loading.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67381 - [ROCm][Muse Spark] Online fp8_per_channel dense linears on gfx950

- 链接: https://github.com/vllm-project/vllm/pull/67381
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_fp8_dense.py`, `tests/models/test_muse_spark_rocm_ulysses_sp.py`, `vllm/models/muse_spark/amd/decode_moe.py`, `vllm/models/muse_spark/amd/fp8_dense.py`, `vllm/models/muse_spark/amd/model.py` 等 7 个文件；关联提交 `f8d351340508`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+1625/-80，可读 patch 2249 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/models/test_muse_spark_rocm_fp8_dense.py` added +634/-0 (634 lines); hunks: -0,0 +1,634; symbols: checkpoint, two_layer_checkpoint, config, _config，涉及 `checkpoint, two_layer_checkpoint, config`；`vllm/models/muse_spark/amd/model.py` modified +227/-36 (263 lines); hunks: -65,6 +65,8; -77,6 +79,7; symbols: _pooling_uses_default_gemm, _pooling_projection, norm_residual_then_norm, _norm_residual_norm_fp8，涉及 `_pooling_uses_default_gemm, _pooling_projection, norm_residual_then_norm`；`vllm/models/muse_spark/amd/fp8_dense.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: online_quant_config, online_target, use_online_fp8, is_fp8，涉及 `online_quant_config, online_target, use_online_fp8`；`vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +138/-7 (145 lines); hunks: -31,6 +31,16 @@ def _effective_weight(w_ptr, d, dm, gain_center):; -70,6 +80,7 @@ def _blend_and_store(; symbols: _effective_weight, _quant_rows_store, _blend_and_store, _rmsnorm_fwd_kernel，涉及 `_effective_weight, _quant_rows_store, _blend_and_store`。
- 代码 diff 细节:
  - `tests/models/test_muse_spark_rocm_fp8_dense.py` added +634/-0 (634 lines); hunks: -0,0 +1,634; symbols: checkpoint, two_layer_checkpoint, config, _config
  - `vllm/models/muse_spark/amd/model.py` modified +227/-36 (263 lines); hunks: -65,6 +65,8; -77,6 +79,7; symbols: _pooling_uses_default_gemm, _pooling_projection, norm_residual_then_norm, _norm_residual_norm_fp8
  - `vllm/models/muse_spark/amd/fp8_dense.py` added +195/-0 (195 lines); hunks: -0,0 +1,195; symbols: online_quant_config, online_target, use_online_fp8, is_fp8
  - `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +138/-7 (145 lines); hunks: -31,6 +31,16 @@ def _effective_weight(w_ptr, d, dm, gain_center):; -70,6 +80,7 @@ def _blend_and_store(; symbols: _effective_weight, _quant_rows_store, _blend_and_store, _rmsnorm_fwd_kernel
  - `tests/models/test_muse_spark_rocm_ulysses_sp.py` modified +65/-27 (92 lines); hunks: -271,9 +271,12 @@ def _tiny_llm(; -303,8 +306,9 @@ def _tiny_llm(; symbols: _tiny_llm, _prompt_logprobs, _bits, _parts
- 关键代码摘录:

```diff
diff -- tests/models/test_muse_spark_rocm_fp8_dense.py
@@ -0,0 +1,634 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Muse Spark ROCm FP8 dense linears: the Ulysses weight gather (gloo; one device
+per rank) and, on gfx950, the online `fp8_per_channel` mapping, the GEMMs on BF16
+and pre-quantized input, the fused-norm numerics and prompt logprobs against the
+BF16 path."""
diff -- vllm/models/muse_spark/amd/model.py
@@ -65,6 +65,8 @@
+    fused_norm_residual_norm_quant_fwd,
+    fused_rmsnorm_fwd,
@@ -77,6 +79,7 @@
+from . import fp8_dense
@@ -121,12 +124,17 @@ def _pooling_uses_default_gemm() -> bool:
-    input_size: int, output_size: int, prefix: str
diff -- vllm/models/muse_spark/amd/fp8_dense.py
@@ -0,0 +1,195 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/models/test_muse_spark_rocm_fp8_dense.py` added +634/-0; `tests/models/test_muse_spark_rocm_ulysses_sp.py` modified +65/-27
  - runtime: `vllm/models/muse_spark/amd/model.py` modified +227/-36; `vllm/models/muse_spark/amd/fp8_dense.py` added +195/-0; `vllm/models/muse_spark/common/ops/fused_rmsnorm.py` modified +138/-7; `vllm/models/muse_spark/amd/ulysses_sp.py` modified +47/-5; `vllm/models/muse_spark/amd/decode_moe.py` modified +5/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_fp8_dense.py`, `tests/models/test_muse_spark_rocm_ulysses_sp.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71884 - [Refactor] Remove dead code in models

- 链接: https://github.com/vllm-project/vllm/pull/71884
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py`；关联提交 `2503f10dbfce`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 14 个文件，+0/-219，可读 patch 352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +0/-6 (6 lines); hunks: -594,12 +594,6 @@ def _context_norm_constants(; symbols: _context_norm_constants, context_kv_unsupported, plan_context_kv，涉及 `_context_norm_constants, context_kv_unsupported, plan_context_kv`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +0/-6 (6 lines); hunks: -594,12 +594,6 @@ def _context_norm_constants(; symbols: _context_norm_constants, context_kv_unsupported, plan_context_kv
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py
@@ -594,12 +594,6 @@ def _context_norm_constants(
-def context_kv_unsupported(model: "MuseSparkDSparkModel") -> str | None:
-    """Why the fused context K/V chain is not bitwise the stock one for this
-    draft (the draft keeps the stock method), or None."""
-    return _context_norm_constants(model)[1]
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py` modified +0/-6
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/draft.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- 链接: https://github.com/vllm-project/vllm/pull/72092
- 状态/时间: merged / 2026-12-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/dspark.py`, `vllm/models/muse_spark/common/audio.py`, `vllm/models/muse_spark/common/moe.py`, `vllm/models/muse_spark/nvidia/dspark.py`, `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py`；关联提交 `b0372ea0b95e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 130 个文件，+54/-799，可读 patch 2348 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/models/phimoe.py` modified +1/-75 (76 lines); hunks: -62,80 +62,6; -341,7 +267,7 @@ def forward(; symbols: PhiMoEConfig, __init__, sparsemixer, forward，涉及 `PhiMoEConfig, __init__, sparsemixer`；`vllm/model_executor/models/phi4mm_audio.py` modified +0/-22 (22 lines); hunks: -30,7 +30,6; -353,7 +352,6 @@ def __init__(; symbols: __init__, forward_embeddings, get_offset, ConformerEncoder，涉及 `__init__, forward_embeddings, get_offset`；`vllm/models/hy_v4/nvidia/moe.py` modified +1/-9 (10 lines); hunks: -7,7 +7,7; -170,16 +170,8 @@ def __init__(; symbols: __init__，涉及 `__init__`；`vllm/models/muse_spark/amd/dspark.py` modified +0/-9 (9 lines); hunks: -57,12 +57,6 @@ class MuseSparkDSparkDecoderLayer(MuseSparkDecoderLayer):; -466,6 +460,3 @@ def process_weights_after_loading(self) -> None:; symbols: MuseSparkDSparkDecoderLayer, __init__, process_weights_after_loading，涉及 `MuseSparkDSparkDecoderLayer, __init__, process_weights_after_loading`。
- 代码 diff 细节:
  - `vllm/model_executor/models/phimoe.py` modified +1/-75 (76 lines); hunks: -62,80 +62,6; -341,7 +267,7 @@ def forward(; symbols: PhiMoEConfig, __init__, sparsemixer, forward
  - `vllm/model_executor/models/phi4mm_audio.py` modified +0/-22 (22 lines); hunks: -30,7 +30,6; -353,7 +352,6 @@ def __init__(; symbols: __init__, forward_embeddings, get_offset, ConformerEncoder
  - `vllm/models/hy_v4/nvidia/moe.py` modified +1/-9 (10 lines); hunks: -7,7 +7,7; -170,16 +170,8 @@ def __init__(; symbols: __init__
  - `vllm/models/muse_spark/amd/dspark.py` modified +0/-9 (9 lines); hunks: -57,12 +57,6 @@ class MuseSparkDSparkDecoderLayer(MuseSparkDecoderLayer):; -466,6 +460,3 @@ def process_weights_after_loading(self) -> None:; symbols: MuseSparkDSparkDecoderLayer, __init__, process_weights_after_loading
  - `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` modified +0/-9 (9 lines); hunks: -338,15 +338,6 @@ def rows_f32():; symbols: rows_f32, fits, __call__
- 关键代码摘录:

```diff
diff -- vllm/model_executor/models/phimoe.py
@@ -62,80 +62,6 @@
-class PhiMoEConfig(PreTrainedConfig):
-    model_type = "phimoe"
-    keys_to_ignore_at_inference = ["past_key_values"]
-    def __init__(
-        self,
-        vocab_size=32000,
diff -- vllm/model_executor/models/phi4mm_audio.py
@@ -30,7 +30,6 @@
-    get_offset,
@@ -353,7 +352,6 @@ def __init__(
-        self.attention_dim = attention_dim
@@ -661,15 +659,6 @@ def forward_embeddings(
-    def get_offset(self) -> int:
-        """Returns offset used when retaining inputs for decoding.
diff -- vllm/models/hy_v4/nvidia/moe.py
@@ -7,7 +7,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/models/phimoe.py` modified +1/-75; `vllm/model_executor/models/phi4mm_audio.py` modified +0/-22; `vllm/models/hy_v4/nvidia/moe.py` modified +1/-9; `vllm/models/muse_spark/amd/dspark.py` modified +0/-9; `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` modified +0/-9; `vllm/model_executor/models/mimo_audio.py` modified +0/-5
- 验证与风险: runtime 路径改动集中在 `vllm/model_executor/models/phimoe.py`, `vllm/model_executor/models/phi4mm_audio.py`, `vllm/models/hy_v4/nvidia/moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #72174 - [Rust Frontend] Replace the multimodal model tables with a `MultimodalRegistry`

- 状态/时间: merged / 2026-12-07T11:10:22Z

Rust 聊天前端通过 MultimodalRegistry 统一组织模型的多模态处理，集中注册内置模型接受的模态与处理函数。应从部署使用的 HTTP/gRPC 路径测试图片、音频转换及拒绝不支持模态的行为。

`pub use self::registry::MultimodalRegistry;` · [改动源码: `rust/src/chat/src/multimodal.rs`](https://github.com/vllm-project/vllm/blob/46996afaef52b75cc74132d197b55ecf4899395b/rust/src/chat/src/multimodal.rs) · [完整补丁 694 行，12 个文件，+311/−96](https://github.com/vllm-project/vllm/pull/72174/files)

### PR #62951 - [Cleanup][Attention] Remove unused slot_mapping from 4 backend metadata classes

- 状态/时间: merged / 2026-12-07T13:27:54Z

多个注意力后端元数据重复保存 slot_mapping。本次删除重复字段，由公共元数据与 forward 上下文维护实际所需的映射。改动此接口时应核验池化 token 展开和实时模型用例；共享后端清理本身不能用来推断某个模型的 KV 地址变化。

`context.slot_mapping = {model.layer_name: common.slot_mapping}` · [改动源码: `tests/compile/passes/test_rocm_aiter_qk_norm_rope_kvcache_fusion.py`](https://github.com/vllm-project/vllm/blob/26fef55e2ad5c8a8e68af1221535e7ea14d1c54d/tests/compile/passes/test_rocm_aiter_qk_norm_rope_kvcache_fusion.py) · [完整补丁 401 行，12 个文件，+60/−54](https://github.com/vllm-project/vllm/pull/62951/files)

### PR #69187 - [Test] Run the TRTLLM-Gen MoE tests only on SM10x

- 状态/时间: merged / 2026-12-07T16:40:22Z

以计算能力数值下界选卡会让其他架构误跑 TRTLLM-Gen FP8 MoE 测试。通用 FlashInfer 和 Muse Spark 测试都按 SM10x 家族选卡，后者还检查算子是否已安装。验证时同时查看运行与跳过的测试，在实际进入内核的设备上核对输出。

`current_platform.is_device_capability_family(100)` · [改动源码: `tests/kernels/moe/test_flashinfer.py`](https://github.com/vllm-project/vllm/blob/72e544e17c2521c74cf77c5cbe19ef5f27b1f6d2/tests/kernels/moe/test_flashinfer.py) · [完整补丁 42 行，2 个文件，+7/−4](https://github.com/vllm-project/vllm/pull/69187/files)

### PR #71718 - [Perf][MoE] Route 256-expert top-8 biased sigmoid with muse_spark_routing

- 状态/时间: merged / 2026-12-07T19:11:22Z

通用带偏置 sigmoid top-k 路由可在 256 专家、top-8 且 logits、偏置、索引类型及归一化方式兼容时复用 Muse Spark 内核。应对照 topk_sigmoid 验证 ID、权重和 padding，并检查不满足条件的形状仍走原路径。

`and gating_output.dtype == torch.float32` · [改动源码: `vllm/model_executor/layers/fused_moe/router/muse_spark_routing.py`](https://github.com/vllm-project/vllm/blob/066f907cfc8427682f34bbc970616e02df6bb75d/vllm/model_executor/layers/fused_moe/router/muse_spark_routing.py) · [完整补丁 271 行，4 个文件，+202/−5](https://github.com/vllm-project/vllm/pull/71718/files)

### PR #71024 - [Spec Decode][PP] Let models declare the dtype of their aux hidden states

- 状态/时间: merged / 2026-12-07T21:42:52Z

EAGLE 的 PP 接收端以前按模型 dtype 分配辅助张量，Muse Spark 两种设备实现读取的残差却是 FP32。现在解码器声明辅助 dtype，PPHandler 只据此分配 tap 缓冲。CPU 测试核对各 tap 的形状与类型，并保留普通 hidden state 的原精度。

`dtype=decoder.aux_hidden_state_dtype or dtype,` · [改动源码: `vllm/v1/worker/gpu/pp_utils.py`](https://github.com/vllm-project/vllm/blob/b0cc85e6a8ac3b587820db833822003a97ee9613/vllm/v1/worker/gpu/pp_utils.py) · [完整补丁 105 行，5 个文件，+42/−1](https://github.com/vllm-project/vllm/pull/71024/files)

### PR #72370 - [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert

- 链接: https://github.com/vllm-project/vllm/pull/72370
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`；关联提交 `fb87fa1c2650`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+234/-43，可读 patch 426 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` modified +86/-0 (86 lines); hunks: -527,3 +527,89 @@ def attend(q, k, v, output, *args, **kwargs):; symbols: attend, test_norm_weights_match_qk_norm_rope_then_cache，涉及 `attend, test_norm_weights_match_qk_norm_rope_then_cache`；`vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert，涉及 `__init__, forward, _qk_norm_rope_kv_insert`；`vllm/_custom_ops.py` modified +6/-1 (7 lines); hunks: -2838,9 +2838,12 @@ def fused_muse_spark_qknorm_rope_kv_insert(; -2861,6 +2864,8 @@ def fused_muse_spark_qknorm_rope_kv_insert(; symbols: fused_muse_spark_qknorm_rope_kv_insert，涉及 `fused_muse_spark_qknorm_rope_kv_insert`。
- 代码 diff 细节:
  - `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` modified +86/-0 (86 lines); hunks: -527,3 +527,89 @@ def attend(q, k, v, output, *args, **kwargs):; symbols: attend, test_norm_weights_match_qk_norm_rope_then_cache
  - `vllm/models/ergo/nvidia/attention.py` modified +61/-1 (62 lines); hunks: -7,8 +7,9; -84,9 +85,32 @@ def __init__(; symbols: __init__, forward, _qk_norm_rope_kv_insert
  - `vllm/_custom_ops.py` modified +6/-1 (7 lines); hunks: -2838,9 +2838,12 @@ def fused_muse_spark_qknorm_rope_kv_insert(; -2861,6 +2864,8 @@ def fused_muse_spark_qknorm_rope_kv_insert(; symbols: fused_muse_spark_qknorm_rope_kv_insert
- 关键代码摘录:

```diff
diff -- tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py
@@ -527,3 +527,89 @@ def attend(q, k, v, output, *args, **kwargs):
+@pytest.mark.skipif(
+    current_platform.is_rocm() and current_platform.fp8_dtype() != torch.float8_e4m3fn,
+    reason="Fused E4M3FN Q output cannot be compared with ROCm FNUZ quantization",
+)
+@pytest.mark.parametrize("num_tokens", [1, 37, 3073])
+@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "nope"])
diff -- vllm/models/ergo/nvidia/attention.py
@@ -7,8 +7,9 @@
-from vllm.config import CacheConfig
+from vllm.config import CacheConfig, get_current_vllm_config
+from vllm.model_executor.layers.attention.attention import get_attention_context
@@ -84,9 +85,32 @@ def __init__(
+        # The QK-norm/RoPE kernel can also write K/V to the cache and, for an
+        # FP8 KV cache, emit the FP8 query the attention layer would otherwise
diff -- vllm/_custom_ops.py
@@ -2838,9 +2838,12 @@ def fused_muse_spark_qknorm_rope_kv_insert(
```

- 提取文件（未人工审阅）:
  - tests: `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py` modified +86/-0
  - runtime: `vllm/models/ergo/nvidia/attention.py` modified +61/-1; `vllm/_custom_ops.py` modified +6/-1
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/test_fused_muse_spark_qknorm_rope_kv_insert.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72322 - [ROCm] Bump AITER to v0.1.31.post1

- 链接: https://github.com/vllm-project/vllm/pull/72322
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/test_muse_spark_rocm_decode_moe.py`；关联提交 `db8f03fe87c8`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 5 个文件，+33/-31，可读 patch 183 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +9/-7 (16 lines); hunks: -133,6 +133,12 @@ def stages(num_tokens: int) -> str | None:; -295,11 +301,7 @@ def test_native_routes_match_the_per_route_path(; symbols: stages, _assert_close_to_per_route, _per_route_and_native, test_native_routes_match_the_per_route_path，涉及 `stages, _assert_close_to_per_route, _per_route_and_native`。
- 代码 diff 细节:
  - `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +9/-7 (16 lines); hunks: -133,6 +133,12 @@ def stages(num_tokens: int) -> str | None:; -295,11 +301,7 @@ def test_native_routes_match_the_per_route_path(; symbols: stages, _assert_close_to_per_route, _per_route_and_native, test_native_routes_match_the_per_route_path
- 关键代码摘录:

```diff
diff -- tests/kernels/test_muse_spark_rocm_decode_moe.py
@@ -133,6 +133,12 @@ def stages(num_tokens: int) -> str | None:
+def _assert_close_to_per_route(actual: torch.Tensor, per_route: torch.Tensor) -> None:
+    """Allow for rounding discrepancies"""
+    error = (actual.float() - per_route.float()).norm()
+    assert error <= 5e-2 * per_route.float().norm()
@@ -295,11 +301,7 @@ def test_native_routes_match_the_per_route_path(
-    # The per-route path may take other AITER kernels for its repeated rows,
```

- 提取文件（未人工审阅）:
  - tests: `tests/kernels/test_muse_spark_rocm_decode_moe.py` modified +9/-7
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/test_muse_spark_rocm_decode_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72653 - [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups)

- 链接: https://github.com/vllm-project/vllm/pull/72653
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/amd/muse_moe_runner.py`, `vllm/models/muse_spark/nvidia/muse_moe_runner.py`；关联提交 `0b7e4fefc40b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 54 个文件，+142/-850，可读 patch 2098 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +12/-11 (23 lines); hunks: -480,17 +480,6 @@ def _finalize_chunk(; -882,6 +871,18 @@ def _setup_kernel(; symbols: _finalize_chunk, _attach_post_expert_finalize, MuseSparkNvFp4MoEQuantConfig, _setup_kernel，涉及 `_finalize_chunk, _attach_post_expert_finalize, MuseSparkNvFp4MoEQuantConfig`；`vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -91,7 +91,7; symbols: token_sharded_moe_output，涉及 `token_sharded_moe_output`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +12/-11 (23 lines); hunks: -480,17 +480,6 @@ def _finalize_chunk(; -882,6 +871,18 @@ def _setup_kernel(; symbols: _finalize_chunk, _attach_post_expert_finalize, MuseSparkNvFp4MoEQuantConfig, _setup_kernel
  - `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -91,7 +91,7; symbols: token_sharded_moe_output
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/muse_moe_runner.py
@@ -480,17 +480,6 @@ def _finalize_chunk(
-def _attach_post_expert_finalize(
-    quant_method: "MuseSparkModelOptNvFp4FusedMoE | MuseSparkUnquantizedFusedMoE "
-    "| MuseSparkFp8FusedMoE",
-) -> None:
-    """Hand the layer's finalizer to its experts, which exist only now."""
-    assert quant_method.moe_kernel is not None
diff -- vllm/models/muse_spark/amd/muse_moe_runner.py
@@ -3,7 +3,7 @@
-from collections.abc import Callable, Iterable, Iterator
+from collections.abc import Callable, Generator, Iterable
@@ -91,7 +91,7 @@
-def token_sharded_moe_output() -> Iterator[None]:
+def token_sharded_moe_output() -> Generator[None]:
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/muse_moe_runner.py` modified +12/-11; `vllm/models/muse_spark/amd/muse_moe_runner.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `vllm/models/muse_spark/nvidia/muse_moe_runner.py`, `vllm/models/muse_spark/amd/muse_moe_runner.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #68505 - [Refactor][Quantization] Split FP8 and int8 linear kernels into fp8/ and int8/, drop ScaledMM names

- 链接: https://github.com/vllm-project/vllm/pull/68505
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_fp8_dense.py`, `vllm/models/muse_spark/amd/fp8_dense.py`；关联提交 `70d00f8b312e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+1950/-1962，可读 patch 6628 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/amd/fp8_dense.py` modified +4/-4 (8 lines); hunks: -18,8 +18,8; -42,8 +42,8；`tests/models/test_muse_spark_rocm_fp8_dense.py` modified +2/-2 (4 lines); hunks: -507,7 +507,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:; -538,7 +538,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:; symbols: _random_weights_fp8，涉及 `_random_weights_fp8`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/amd/fp8_dense.py` modified +4/-4 (8 lines); hunks: -18,8 +18,8; -42,8 +42,8
  - `tests/models/test_muse_spark_rocm_fp8_dense.py` modified +2/-2 (4 lines); hunks: -507,7 +507,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:; -538,7 +538,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:; symbols: _random_weights_fp8
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/amd/fp8_dense.py
@@ -18,8 +18,8 @@
-    AiterPerTokenFp8ScaledMMLinearKernel,
-    RowWiseTorchFP8ScaledMMLinearKernel,
+    AiterPerTokenFp8LinearKernel,
+    RowWiseTorchFp8LinearKernel,
@@ -42,8 +42,8 @@
-    AiterPerTokenFp8ScaledMMLinearKernel,
diff -- tests/models/test_muse_spark_rocm_fp8_dense.py
@@ -507,7 +507,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:
-        AiterPerTokenFp8ScaledMMLinearKernel,
+        AiterPerTokenFp8LinearKernel,
@@ -538,7 +538,7 @@ def _random_weights_fp8(model: torch.nn.Module) -> int:
-            method.fp8_linear = AiterPerTokenFp8ScaledMMLinearKernel(
+            method.fp8_linear = AiterPerTokenFp8LinearKernel(
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/amd/fp8_dense.py` modified +4/-4
  - tests: `tests/models/test_muse_spark_rocm_fp8_dense.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/models/test_muse_spark_rocm_fp8_dense.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #72275 - [Rust][Frontend] Match Muse Spark grid-fit ties to the reference

- 链接: https://github.com/vllm-project/vllm/pull/72275
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；关联提交 `8860e18ced8b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+64/-23，可读 patch 122 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +64/-23 (87 lines); hunks: -185,21 +185,13 @@ fn least_distortion_fit(; -219,6 +211,47 @@ fn least_distortion_fit(。
- 代码 diff 细节:
  - `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +64/-23 (87 lines); hunks: -185,21 +185,13 @@ fn least_distortion_fit(; -219,6 +211,47 @@ fn least_distortion_fit(
- 关键代码摘录:

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -185,21 +185,13 @@ fn least_distortion_fit(
-    let mut candidates: Vec<(i64, i64)> = Vec::with_capacity(4);
-    for nph in [i_nph.floor() as i64, i_nph.ceil() as i64] {
-        for npw in [i_npw.floor() as i64, i_npw.ceil() as i64] {
-            if !candidates.contains(&(nph, npw)) {
-                candidates.push((nph, npw));
-            }
```

- 提取文件（未人工审阅）:
  - runtime: `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +64/-23
- 验证与风险: runtime 路径改动集中在 `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #73273 - [Recipe] Muse Spark Open: keep prefix caching on for AMD

- 链接: https://github.com/vllm-project/vllm/pull/73273
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；关联提交 `98228786898d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-3，可读 patch 19 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-3 (5 lines); hunks: -200,7 +200,6 @@ hardware_overrides:; -304,8 +303,8 @@ guide: |。
- 代码 diff 细节:
  - `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-3 (5 lines); hunks: -200,7 +200,6 @@ hardware_overrides:; -304,8 +303,8 @@ guide: |
- 关键代码摘录:

```diff
diff -- recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml
@@ -200,7 +200,6 @@ hardware_overrides:
-      - "--no-enable-prefix-caching"
@@ -304,8 +303,8 @@ guide: |
-  V2 model runner, disable prefix caching, enable chunked prefill, and request
-  breakable `FULL_AND_PIECEWISE` graphs. The ROCm MoE path supports the Tensor
+  V2 model runner, enable chunked prefill, and request breakable
+  `FULL_AND_PIECEWISE` graphs. The ROCm MoE path supports the Tensor
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml` modified +2/-3
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/meta-models/Muse-Spark-Open-816B-A42B.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #69037 - [Bugfix][Muse] Keep MegaMoE expert storage across direct weight reloads

- 链接: https://github.com/vllm-project/vllm/pull/69037
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`, `vllm/models/muse_spark/nvidia/hybrid_moe.py`, `vllm/models/muse_spark/nvidia/mega_moe.py`；关联提交 `d4167fa44dcd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+160/-110，可读 patch 425 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +69/-80 (149 lines); hunks: -23,7 +23,12; -188,12 +193,6 @@ def param(*shape: int, dtype: torch.dtype) -> nn.Parameter:; symbols: param, load_weights, finalize_weights, sf_to_kernel_layout，涉及 `param, load_weights, finalize_weights`；`vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +6/-6 (12 lines); hunks: -11,6 +11,7; -54,18 +55,17 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, finalize_weights, use_trtllm，涉及 `__init__, finalize_weights, use_trtllm`；`tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +85/-24 (109 lines); hunks: -42,6 +42,7; -197,7 +198,8 @@ def test_megamoe_bf16_nvfp4_shared_buffer(; symbols: test_megamoe_bf16_nvfp4_shared_buffer, test_muse_spark_moe_cudagraph, test_megamoe_trtllm_weight_layout_matches_native，涉及 `test_megamoe_bf16_nvfp4_shared_buffer, test_muse_spark_moe_cudagraph, test_megamoe_trtllm_weight_layout_matches_native`。
- 代码 diff 细节:
  - `vllm/models/muse_spark/nvidia/mega_moe.py` modified +69/-80 (149 lines); hunks: -23,7 +23,12; -188,12 +193,6 @@ def param(*shape: int, dtype: torch.dtype) -> nn.Parameter:; symbols: param, load_weights, finalize_weights, sf_to_kernel_layout
  - `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +6/-6 (12 lines); hunks: -11,6 +11,7; -54,18 +55,17 @@ def __init__(self, *args, **kwargs) -> None:; symbols: __init__, finalize_weights, use_trtllm
  - `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +85/-24 (109 lines); hunks: -42,6 +42,7; -197,7 +198,8 @@ def test_megamoe_bf16_nvfp4_shared_buffer(; symbols: test_megamoe_bf16_nvfp4_shared_buffer, test_muse_spark_moe_cudagraph, test_megamoe_trtllm_weight_layout_matches_native
- 关键代码摘录:

```diff
diff -- vllm/models/muse_spark/nvidia/mega_moe.py
@@ -23,7 +23,12 @@
-from vllm.model_executor.utils import set_weight_attrs
+from vllm.model_executor.utils import (
+    is_weights_pre_processed,
+    refill_derived,
+    replace_parameter,
+    set_weight_attrs,
diff -- vllm/models/muse_spark/nvidia/hybrid_moe.py
@@ -11,6 +11,7 @@
+from vllm.model_executor.utils import refill_derived
@@ -54,18 +55,17 @@ def __init__(self, *args, **kwargs) -> None:
-        if self._transformed_l1 is not None:
-            return
-            self._input_global_scale = a13.reciprocal()
-            self._g1_gate = (a13 * self.w13_weight_scale_2[:, 0]).contiguous()
diff -- tests/kernels/moe/test_muse_spark_trtllm_moe.py
@@ -42,6 +42,7 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/muse_spark/nvidia/mega_moe.py` modified +69/-80; `vllm/models/muse_spark/nvidia/hybrid_moe.py` modified +6/-6
  - tests: `tests/kernels/moe/test_muse_spark_trtllm_moe.py` modified +85/-24
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_muse_spark_trtllm_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #71778 - [ROCm][Muse Spark] Monokernel: compile launchers once, fail-stop on peer timeouts, lower HM / HA fixed costs

- 链接: https://github.com/vllm-project/vllm/pull/71778
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_mono.py`, `vllm/models/muse_spark/amd/mono/README.md`, `vllm/models/muse_spark/amd/mono/decoder.py`, `vllm/models/muse_spark/amd/mono/drafter.py`, `vllm/models/muse_spark/amd/mono/kernels/__init__.py` 等 10 个文件；关联提交 `a68008c2756f`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+514/-188，可读补丁 1106 行。

- `vllm/models/muse_spark/amd/mono/decoder.py` modified +95/-44 (139 lines); hunks: -39,19 +39,65; -532,23 +578,23 @@ def table(; symbols: register_health_check, HealthWords, __init__, _copy
- `vllm/models/muse_spark/amd/mono/kernels/k5m.py` modified +90/-49 (139 lines); hunks: -50,10 +50,10; -73,6 +73,7; symbols: build, gu_loads, issue_rows_h, store_rows_h
- `tests/models/test_muse_spark_rocm_mono.py` modified +137/-0 (137 lines); hunks: -37,6 +37,7; -898,3 +899,139 @@ def test_other_steps_run_stock(tiny_model, query_lens, mod...; symbols: test_other_steps_run_stock, test_health_poll_raises_after_a_timeout, test_compiled_once_traces_the_launcher_once, fill
- `vllm/models/muse_spark/amd/mono/kernels/k3.py` modified +91/-6 (97 lines); hunks: -61,6 +61,7; -272,6 +273,67 @@ def route_token(tkns, bias_v, lgss, tid, lane, rt):; symbols: route_token, route_token_reg, sel_peer, load_ac
- `vllm/models/muse_spark/amd/mono/kernels/dev.py` modified +44/-24 (68 lines); hunks: -297,12 +297,13 @@ def ld_i32_if(ok, ptr, i, nbytes, cm=0):; -359,39 +360,50 @@ def mb_put2(tag, base, i, w0, w1):; symbols: ld_i32_if, _spin_bounded, mb_put2, mb_poll
- `vllm/models/muse_spark/amd/mono/drafter.py` modified +21/-33 (54 lines); hunks: -32,10 +32,10; -196,6 +196,7 @@ def __init__(; symbols: __init__, _slot_table, poll_health
- `vllm/models/muse_spark/amd/mono/kernels/k5.py` modified +23/-28 (51 lines); hunks: -34,7 +34,7; -64,6 +64,7; symbols: build, ax_loads, stage_route_h, stage_route
- `vllm/models/muse_spark/amd/mono/kernels/__init__.py` modified +8/-0 (8 lines); hunks: -12,3 +12,11; symbols: compiled_once

```diff
diff -- vllm/models/muse_spark/amd/mono/decoder.py
@@ -39,19 +39,65 @@
-HEALTH_POLL_INTERVAL = 64
-_HEALTH_CHECKS: dict[int, Callable[[], None]] = {}
+_HEALTH_CHECKS: dict[int, Callable[[bool], None]] = {}
-def register_health_check(key: int, check: Callable[[], None]) -> None:
+def register_health_check(key: int, check: Callable[[bool], None]) -> None:
+class HealthWords:
diff -- vllm/models/muse_spark/amd/mono/kernels/k5m.py
@@ -50,10 +50,10 @@
-from flydsl.expr import gpu, range_constexpr, rocdl
+from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
-from . import k5
+from . import compiled_once, k5
@@ -73,6 +73,7 @@
+    mb_issue,
diff -- tests/models/test_muse_spark_rocm_mono.py
@@ -37,6 +37,7 @@
```

### PR #71788 - [ROCm][Muse Spark] Monokernel: FP8 dense weights and FP8 (e4m3) KV cache for the decoder and the DSpark drafter

- 链接: https://github.com/vllm-project/vllm/pull/71788
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/distributed/test_muse_spark_drafter_fp8_kv.py`, `tests/models/test_muse_spark_rocm_drafter.py`, `tests/models/test_muse_spark_rocm_fp8_dense.py`, `tests/models/test_muse_spark_rocm_mono.py`, `tests/models/test_muse_spark_rocm_mono_fp8.py` 等 15 个文件；关联提交 `437f8a35215e`
- 自动提取（不是人工审计）: GitHub files API，18 个文件，+1324/-202，可读补丁 2917 行。

- `tests/models/test_muse_spark_rocm_mono_fp8.py` added +377/-0 (377 lines); hunks: -0,0 +1,377; symbols: _on_gfx950, Rank, __init__, rn
- `vllm/models/muse_spark/amd/mono/kernels/k3.py` modified +146/-28 (174 lines); hunks: -76,12 +76,15; -186,6 +189,44 @@ def bf_tile_load(wbase, row16, ldk, k, lane):; symbols: bf_tile_load, f8_tile_load, f8_mma_operand, kofs
- `vllm/models/muse_spark/amd/mono/decoder.py` modified +139/-33 (172 lines); hunks: -26,6 +26,7; -39,6 +40,9; symbols: poll, LayerWeights, fp8, __post_init__
- `tests/models/test_muse_spark_rocm_mono.py` modified +130/-32 (162 lines); hunks: -33,6 +33,7; -215,16 +216,30 @@ def _checkpoint_config(text: dict[str, Any]) -> dict[str,...; symbols: _checkpoint_config, _vllm_config, test_buckets_pad_rows_up_to_the_next_build, test_kv_cache_guard_accepts_only_dense_bf16_lbhnc
- `vllm/models/muse_spark/amd/mono/kernels/k5.py` modified +133/-24 (157 lines); hunks: -77,8 +77,10; -95,7 +97,18; symbols: Build, bnd, build, wtile
- `vllm/models/muse_spark/amd/mono/kernels/attn_frag.py` modified +51/-14 (65 lines); hunks: -29,7 +29,7; -55,7 +55,12; symbols: default_cpg, make, desc
- `tests/models/test_muse_spark_rocm_drafter.py` modified +39/-24 (63 lines); hunks: -178,6 +178,7 @@ class TinyDraft:; -188,15 +189,33 @@ def names(self) -> list[str]:; symbols: TinyDraft, model, names, load_draft
- `vllm/models/muse_spark/amd/mono/kernels/draft.py` modified +30/-13 (43 lines); hunks: -54,9 +54,11; -148,6 +150,7 @@ def sfresh64(v):; symbols: sfresh64, Build, scratch_layout, build

```diff
diff -- tests/models/test_muse_spark_rocm_mono_fp8.py
@@ -0,0 +1,377 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""FP8 dense weights (`fp8_per_channel`, W8A16) in the Muse Spark monokernel.
+A launch with e4m3 qkv / pooler / unpooler weights and fp32 row scales must
+match the bf16 build run on the dequantized weights. The scales are powers of
+two, so the dequantized weights are exact and the outputs differ only by MFMA
diff -- vllm/models/muse_spark/amd/mono/kernels/k3.py
@@ -76,12 +76,15 @@
+    e4m3_dword,
+    e4m3x4_bf16,
+    inv_kv_scale,
@@ -186,6 +189,44 @@ def bf_tile_load(wbase, row16, ldk, k, lane):
+def f8_tile_load(wbase, row16, ldk, k, lane, sbase):
+    """16 rows (row16 ..) x 128 K (k ..) of a row-major e4m3 [*, ldk] weight with fp32 row
diff -- vllm/models/muse_spark/amd/mono/decoder.py
@@ -26,6 +26,7 @@
```

### PR #71458 - [ROCm] Fit the Muse Spark router's 257-1024 token tile in LDS on Triton 3.9 for ROCm 10.2

- 链接: https://github.com/vllm-project/vllm/pull/71458
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/kernels/test_muse_spark_router_bf16x3.py`, `vllm/models/muse_spark/amd/ops/router_bf16x3.py`；关联提交 `0a3d6f7038a7`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+24/-2，可读补丁 47 行。

- `vllm/models/muse_spark/amd/ops/router_bf16x3.py` modified +7/-1 (8 lines); hunks: -9,6 +9,7; -18,7 +19,12
- `tests/kernels/test_muse_spark_router_bf16x3.py` modified +17/-1 (18 lines); hunks: -17,7 +17,23; symbols: test_router_bf16x3_gemm_is_fp32_exact

```diff
diff -- vllm/models/muse_spark/amd/ops/router_bf16x3.py
@@ -9,6 +9,7 @@
+from vllm.platforms import current_platform
@@ -18,7 +19,12 @@
-    (1024, 128, 64, 128, 16, 8),
+    # 128/64/128 exceeds the 160 KiB of LDS on Triton 3.9, so ROCm splits it.
+    *(
+        ((512, 128, 64, 64, 16, 8), (1024, 128, 128, 64, 16, 8))
diff -- tests/kernels/test_muse_spark_router_bf16x3.py
@@ -17,7 +17,23 @@
-@pytest.mark.parametrize("num_tokens", [1, 33, 300, 1100, 5000])
+@pytest.mark.parametrize(
+    "num_tokens",
+    [
+        1,
+        33,
```

### PR #69574 - [Quantization][Online] Add `quantization_config.lm_head` and `draft_lm_head`

- 链接: https://github.com/vllm-project/vllm/pull/69574
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/test_muse_spark_rocm_draft_fp8.py`, `vllm/models/muse_spark/amd/dspark.py`；关联提交 `9b353b77168d`
- 自动提取（不是人工审计）: GitHub files API，23 个文件，+350/-174，可读补丁 1169 行。

- `vllm/models/muse_spark/amd/dspark.py` modified +6/-7 (13 lines); hunks: -16,7 +16,7; -191,13 +191,12 @@ def __init__(; symbols: __init__
- `tests/models/test_muse_spark_rocm_draft_fp8.py` modified +3/-1 (4 lines); hunks: -342,11 +342,13 @@ def test_fp8_draft_tracks_the_bf16_draft(drafts) -> None:; symbols: test_fp8_draft_tracks_the_bf16_draft, test_fp8_draft_keeps_its_head_when_the_target_head_is_equal
- `vllm/model_executor/models/qwen3_dspark.py` modified +0/-3 (3 lines); hunks: -24,7 +24,6; -65,7 +64,6 @@ def __init__(; symbols: __init__

```diff
diff -- vllm/models/muse_spark/amd/dspark.py
@@ -16,7 +16,7 @@
-    lm_head_quant_method,
+    lm_head_quant_config,
@@ -191,13 +191,12 @@ def __init__(
-            quant_config=self.quant_config,
-            quant_method=(
-                None
diff -- tests/models/test_muse_spark_rocm_draft_fp8.py
@@ -342,11 +342,13 @@ def test_fp8_draft_tracks_the_bf16_draft(drafts) -> None:
+    from vllm.config.quantization import QuantizationConfigArgs
-    share_target_lm_head(fp8, bf16.lm_head, "fp8")
+    spec = QuantizationConfigArgs(lm_head="fp8_per_channel").lm_head
+    share_target_lm_head(fp8, bf16.lm_head, spec)
diff -- vllm/model_executor/models/qwen3_dspark.py
@@ -24,7 +24,6 @@
-from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
@@ -65,7 +64,6 @@ def __init__(
```

### PR #75857 - [Bugfix][Muse Spark] Set _half_elements in AllReduceDualNorm for FlashInfer 0.7.7

- 链接: https://github.com/vllm-project/vllm/pull/75857
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py`；关联提交 `0f3b2a0f9db5`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+2/-0，可读补丁 9 行。

- `vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py` modified +2/-0 (2 lines); hunks: -282,6 +282,8 @@ def __init__(; symbols: __init__

```diff
diff -- vllm/models/muse_spark/nvidia/ops/all_reduce_dual_norm.py
@@ -282,6 +282,8 @@ def __init__(
+        # Read by LLColumnGather._publish(), no push_plane in mailbox mode.
+        self._half_elements = Int64(0)  # unref: ignore[unused-attribute]
```

### PR #74909 - [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder

- 链接: https://github.com/vllm-project/vllm/pull/74909
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/omni.py`, `vllm/models/muse_spark/common/vision.py`；关联提交 `a77e54fa180c`
- 自动提取（不是人工审计）: GitHub files API，47 个文件，+636/-1054，可读补丁 3062 行。

- `vllm/models/muse_spark/common/omni.py` modified +15/-21 (36 lines); hunks: -205,27 +205,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- `vllm/models/muse_spark/common/vision.py` modified +4/-18 (22 lines); hunks: -13,12 +13,9; -331,15 +328,15 @@ def __init__(; symbols: __init__, forward, NaViTEncoder
- `vllm/model_executor/models/mimo_v2_omni.py` modified +3/-3 (6 lines); hunks: -374,8 +374,8 @@ def __init__(; -455,7 +455,7 @@ def __init__(; symbols: __init__

```diff
diff -- vllm/models/muse_spark/common/omni.py
@@ -205,27 +205,21 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
-            with self._mark_tower_model(vllm_config, "audio"):
-                with set_model_tag("AutoEncoder", is_encoder=True):
-                    self.audio_encoder = AutoEncoder(
-                        latent_channels=audio_config.out_hidden_size,
-                        patch_size=math.prod(audio_config.patch_sizes),
-                        patchify_sizes=tuple(audio_config.patch_sizes),
diff -- vllm/models/muse_spark/common/vision.py
@@ -13,12 +13,9 @@
-from vllm.compilation.decorators import (
-    should_torch_compile_mm_encoder,
-    support_torch_compile,
-)
+from vllm.model_executor.layers.layernorm import LayerNorm
@@ -331,15 +328,15 @@ def __init__(
diff -- vllm/model_executor/models/mimo_v2_omni.py
@@ -374,8 +374,8 @@ def __init__(
```

### PR #75217 - [Rust Frontend] Bump llm-multimodal to 2.0.2 plus the MiniMax-M3 video fix

- 链接: https://github.com/vllm-project/vllm/pull/75217
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/audio.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；关联提交 `25da154960f9`
- 自动提取（不是人工审计）: GitHub files API，22 个文件，+198/-75，可读补丁 737 行。

- `rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs` modified +15/-14 (29 lines); hunks: -41,19 +41,20; -122,8 +123,8 @@ impl HyV4VisionParams {
- `rust/src/chat/src/multimodal/models/step3_vl/processor.rs` modified +13/-5 (18 lines); hunks: -18,11 +18,14; -285,11 +288,11 @@ impl Step3VLProcessor {
- `rust/src/chat/src/multimodal/models/muse_spark/audio.rs` modified +1/-1 (2 lines); hunks: -172,7 +172,7 @@ mod tests {
- `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +1/-0 (1 lines); hunks: -39,6 +39,7 @@ use llm_multimodal::{
- `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +1/-0 (1 lines); hunks: -29,6 +29,7 @@ use llm_multimodal::{

```diff
diff -- rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs
@@ -41,19 +41,20 @@
-//! [`resize_bicubic_torch_aa`] / [`resize_bicubic_torch_aa_rgb`], which mirror
-//! that resampler bit-exactly, rather than the Pillow-exact bicubic variant.
+//! [`resize_bicubic_torch_aa_rgb`], which mirrors that resampler bit-exactly,
+//! rather than the Pillow-exact bicubic variant.
-use llm_multimodal::vision::transforms::{
-    resize_bicubic_torch_aa, resize_bicubic_torch_aa_rgb, round_half_to_even,
diff -- rust/src/chat/src/multimodal/models/step3_vl/processor.rs
@@ -18,11 +18,14 @@
-use llm_multimodal::vision::transforms::{resize, stack_batch, to_tensor_and_normalize};
+use llm_multimodal::vision::transforms::{resize, to_tensor_and_normalize};
+use ndarray::Axis;
+use crate::multimodal::models::{CLIP_MEAN, CLIP_STD, PreProcessorConfigExt};
@@ -285,11 +288,11 @@ impl Step3VLProcessor {
-        PreProcessorConfig::CLIP_MEAN
diff -- rust/src/chat/src/multimodal/models/muse_spark/audio.rs
@@ -172,7 +172,7 @@ mod tests {
```

### PR #70094 - [Models][LoRA] Support Muse Spark packed attention projections

- 链接: https://github.com/vllm-project/vllm/pull/70094
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/common/layers.py`, `vllm/models/muse_spark/nvidia/model.py`；关联提交 `bd5a6a751a11`
- 自动提取（不是人工审计）: GitHub files API，7 个文件，+130/-8，可读补丁 237 行。

- `vllm/models/muse_spark/nvidia/model.py` modified +19/-8 (27 lines); hunks: -49,7 +49,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; -59,6 +59,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:; symbols: supports_o_norm_sigmoid_gate, compute_attn_temperature_scale, can_fuse_sp_gather, MuseSparkForCausalLM
- `vllm/models/muse_spark/common/layers.py` modified +2/-0 (2 lines); hunks: -372,6 +372,8 @@ def __init__(; symbols: __init__, weight_loader
- `tests/lora/test_layers.py` modified +49/-0 (49 lines); hunks: -2561,3 +2561,52 @@ def test_dsv4_rope_quant_is_off_with_lora():; symbols: test_dsv4_rope_quant_is_off_with_lora, test_muse_spark_qkv_gate_adapter_shards

```diff
diff -- vllm/models/muse_spark/nvidia/model.py
@@ -49,7 +49,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
-from vllm.config import CacheConfig, VllmConfig
+from vllm.config import CacheConfig, LoRAConfig, VllmConfig
@@ -59,6 +59,7 @@ def supports_o_norm_sigmoid_gate(*_args: object) -> bool:
+from vllm.lora.layers.base import BaseLayerWithLoRA
@@ -1283,7 +1284,8 @@ def compute_attn_temperature_scale(
-            isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
diff -- vllm/models/muse_spark/common/layers.py
@@ -372,6 +372,8 @@ def __init__(
+        q, kv = total_num_heads * head_size, total_num_kv_heads * head_size
+        self.output_sizes = [q, kv, kv, q]
diff -- tests/lora/test_layers.py
@@ -2561,3 +2561,52 @@ def test_dsv4_rope_quant_is_off_with_lora():
+@pytest.mark.parametrize("tp_rank", [0, 1])
+@pytest.mark.parametrize("fully_sharded", [False, True])
+def test_muse_spark_qkv_gate_adapter_shards(
+    default_vllm_config, dist_init, tp_rank, fully_sharded
```

### PR #74430 - [Bugfix][Distributed] Bound FlashInfer all-reduce rows per input width

- 链接: https://github.com/vllm-project/vllm/pull/74430
- 状态/时间: merged / 2026-12-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py`；关联提交 `f233ea9f55f5`
- 自动提取（不是人工审计）: GitHub files API，4 个文件，+37/-20，可读补丁 139 行。

- `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py` modified +1/-1 (2 lines); hunks: -542,7 +542,7 @@ def stock_all_reduce(communicator) -> tuple[Any, str | None]:; symbols: stock_all_reduce

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py
@@ -542,7 +542,7 @@ def stock_all_reduce(communicator) -> tuple[Any, str | None]:
-        max_token_num=wrapper.max_num_tokens,
+        max_token_num=wrapper.max_num_tokens(HIDDEN, torch.bfloat16),
```

### PR #76901 - [Bugfix][Distributed] Use one FlashInfer all-reduce workspace per row size

- 链接: https://github.com/vllm-project/vllm/pull/76901
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py`；关联提交 `3b4cf1b9943c`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+118/-263，可读补丁 638 行。

- `vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py` modified +1/-1 (2 lines); hunks: -520,7 +520,7 @@ def stock_all_reduce(communicator) -> tuple[Any, str | None]:; symbols: stock_all_reduce

```diff
diff -- vllm/models/muse_spark/nvidia/specialized_decode/runtime/flashinfer_ops.py
@@ -520,7 +520,7 @@ def stock_all_reduce(communicator) -> tuple[Any, str | None]:
-    over the TP group, as the stock path does; vLLM keeps one per process, so
+    over the TP group, as the stock path does; vLLM keeps one per row size, so
```

### PR #76246 - [Rust Frontend] Build the Muse output grammar and label Muse commentary

- 链接: https://github.com/vllm-project/vllm/pull/76246
- 状态/时间: merged / 2026-12-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/tests/grammar_replay/Muse-Spark-Open-816B-A42B-Quark-MXFP4.txt`；关联提交 `fbc2ff24c1cc`
- 自动提取（不是人工审计）: GitHub files API，6 个文件，+1535/-78，可读补丁 1847 行。

- `rust/src/chat/tests/grammar_replay/Muse-Spark-Open-816B-A42B-Quark-MXFP4.txt` added +550/-0 (550 lines); hunks: -0,0 +1,550

```diff
diff -- rust/src/chat/tests/grammar_replay/Muse-Spark-Open-816B-A42B-Quark-MXFP4.txt
@@ -0,0 +1,550 @@
+# auto (from_token_zero)
+sequence
+  star
+    or
+      sequence
+        sequence
```

### PR #77059 - [Rust Frontend][Multimodal] Stamp Muse Spark clips with their source time

- 链接: https://github.com/vllm-project/vllm/pull/77059
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `rust/src/chat/src/multimodal/models/muse_spark.rs`, `rust/src/chat/src/multimodal/models/muse_spark/processor.rs`；关联提交 `87ed82ecf603`
- 自动提取（不是人工审计）: GitHub files API，3 个文件，+119/-85，可读补丁 403 行。

- `rust/src/chat/src/multimodal/models/muse_spark.rs` modified +110/-35 (145 lines); hunks: -32,7 +32,7 @@ use llm_multimodal::registry::{; -138,10 +138,31 @@ impl MuseSparkSpec {
- `rust/src/chat/src/multimodal/models/muse_spark/processor.rs` modified +6/-45 (51 lines); hunks: -13,8 +13,8; -72,7 +72,6 @@ pub struct MuseSparkVisionParams {

```diff
diff -- rust/src/chat/src/multimodal/models/muse_spark.rs
@@ -32,7 +32,7 @@ use llm_multimodal::registry::{
-    AudioPreProcessor, EncoderFieldLayouts, FieldLayout, FrameSampling, Modality,
+    AudioPreProcessor, EncoderFieldLayouts, FieldLayout, FrameSampling, MediaItemInfo, Modality,
@@ -138,10 +138,31 @@ impl MuseSparkSpec {
+    fn sample_fps(config: &PreProcessorConfig) -> f64 {
+        config
+            .get_extra::<f64>("fps")
diff -- rust/src/chat/src/multimodal/models/muse_spark/processor.rs
@@ -13,8 +13,8 @@
-//!   across all frames, and carry per-clip timestamps/positions for the
-//!   placeholder expansion in [`super::MuseSparkSpec`].
+//!   across all frames, and carry per-clip counts for the placeholder
+//!   expansion in [`super::MuseSparkSpec`].
@@ -72,7 +72,6 @@ pub struct MuseSparkVisionParams {
-    pub sampling_fps: Option<f64>,
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
