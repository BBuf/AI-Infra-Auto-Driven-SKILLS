# Upstream source contracts

## December 26, 2026

### Two throughput numbers in one SGLang run

With [`--steady-state-concurrency-ratio`](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/benchmark/traffic_args.py#L461-L469),
SGLang keeps the [full run and a separate window](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/benchmark/server_traffic.py#L485-L497).
The [window](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/benchmark/steady_state.py#L49-L102)
is the longest continuous interval with at least
`ceil(peak concurrency × ratio)` successful requests in flight. The client
[apportions output tokens by event timestamps](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/benchmark/steady_state.py#L115-L146).
It counts prompts by arrival time and completions by finish time.

A CPU example makes the denominators visible. Start two successful requests at
0 s and 1 s. Give them four and two tokens respectively, one token per second,
with the first token arriving one second after each start. At a ratio of 0.8
the window runs from 1 s to 3 s. Both endpoints count for output events.
The first request contributes three tokens, the second two. Only the second
request finishes in the window. The result is **2.5 tokens/s** in the window
and **1.5 tokens/s** across all four seconds. The
[normalizer](../skills/llm-serving-auto-benchmark/references/result-schema.md#import-a-raw-serving-client-result)
keeps the full-run rate for ranking. This example uses synthetic timestamps.

### Failed requests and token weights

- **vLLM** groups [failed requests by HTTP status](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/benchmarks/serve.py#L1340-L1351).
  Keep `unknown` for requests that lack a status. The
  [client test](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/tests/benchmarks/test_serve_failures.py#L22-L70)
  returns 502 during warmup. The saved run has two 429s, one 503 and one
  unknown. Counting warmup would add a fifth failure.
- **TokenSpeed** drains [weighted TPOT samples](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/tokenspeed-engine/crates/ts-control/src/event_loop.rs#L2088-L2138).
  A chunk with three tokens after a 30 ms gap adds three 10 ms observations
  and 30 ms to the [histogram sum](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/tokenspeed-engine/crates/ts-metrics/src/lib.rs#L429-L446).
  The [end-to-end TPOT series](https://github.com/lightseekorg/tokenspeed/blob/eb8571a7da6a5612c7503c629325c41357b965cc/tokenspeed-engine/crates/ts-metrics/src/lib.rs#L1604-L1631)
  still has one sample per finished request. Compare percentiles within a series.

### Before starting a profiler

- **TensorRT-LLM** checks the [runtime control key on both endpoints](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/serve/openai_server.py#L1837-L1858).
  The local helper sends an explicit directory. For unsigned requests the server
  [resolves it under `TLLM_TORCH_PROFILER_DIR`](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/serve/openai_server.py#L752-L793).
  Use the deployed server's signed client when required and analyze its
  exported trace with `--input`. A [trace name](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/executor/request.py#L68-L71)
  contains the profile ID and rank, optionally preceded by a prefix.
- **SGLang** coordinates by-stage decode across attention-DP ranks in the
  [non-v2 manager](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/managers/scheduler_components/profiler_manager.py#L549-L589).
  The first capture step waits for every rank to release its hold. With a
  positive `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS`, an idle rank can keep
  the window from starting. Check how the probe requests reached each rank
  before extending the capture.

## December 12 source cut

These checks use source revisions pinned on December 12, 2026. The H200 and B300
examples below retain their original measurement dates and software versions.

### Keep the unit of observation when comparing clients

- **SGLang** [c062b3f132ff](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/benchmark/serving.py#L1-L21)
  forwards the former serving module to `sglang.benchmark.server_traffic`.
  Its [metrics path](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/benchmark/traffic_metrics.py#L102-L134)
  can divide a chunk interval across its retokenized text when the acceptance
  length is positive on the two SGLang OpenAI-compatible generation backends.
  Keep the backend, acceptance length and raw intervals with the run.
  [Server counters](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/observability/metrics_collector.py#L2220-L2256)
  distinguish streaming requests through `is_streaming`. Compare like labels
  across scrapes before aggregating deltas. An idle series supplies no latency samples.
- **vLLM** [5f121cffb499](https://github.com/vllm-project/vllm/blob/5f121cffb49909094ea8bc34ed6523656296afb0/vllm/benchmarks/serve.py#L650-L686)
  pools ITL entries from successful requests. TPOT uses one value per successful
  response longer than one token. A long response can contribute many intervals
  and one TPOT sample. For a [KV capacity estimate](https://github.com/vllm-project/vllm/blob/5f121cffb49909094ea8bc34ed6523656296afb0/vllm/v1/core/kv_cache_utils.py#L1146-L1171),
  sum required blocks by pool first. A host-resident group has a separate
  limit. The lower of the host and device ratios bounds concurrency at the
  configured maximum length.

### Locate each rank and stage before running a trace analyzer

- **TensorRT-LLM** [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/blob/5ca4b6f8579528218bab3286deb1a70df9c33de8/tensorrt_llm/_torch/pyexecutor/profiling.py#L587-L598)
  names runtime captures by profile ID and rank with a `.json` suffix.
  [Export can fail](https://github.com/NVIDIA/TensorRT-LLM/blob/5ca4b6f8579528218bab3286deb1a70df9c33de8/tensorrt_llm/_torch/pyexecutor/profiling.py#L862-L875).
  Check the requested ID, rank and a parseable nonempty trace before accepting
  the capture. A directory search limited to gzip files misses this path.
- **TokenSpeed** [d7261b01b962](https://github.com/lightseekorg/tokenspeed/blob/d7261b01b9626ac04e12c3f8becded104a4cf68c/python/tokenspeed/runtime/engine/profiler.py#L518-L528)
  embeds profile ID, rank tag and a stage suffix in a compressed trace path.
  [Per-stage collection](https://github.com/lightseekorg/tokenspeed/blob/d7261b01b9626ac04e12c3f8becded104a4cf68c/python/tokenspeed/runtime/engine/profiler.py#L601-L615)
  can close an EXTEND capture at the switch to DECODE. Keep both artifacts
  and report the step labels separately.

### A replayable dispatch check

[Four H200 excerpts](../skills/llm-torch-profiler-analysis/examples/qwen4-ple/)
hold 2,337 and 2,345 timed prefill kernels with fusion on and off,
respectively. The corresponding decode counts are 1,230 and 1,294.
The packed convolution takes 3.104 microseconds in the enabled prefill,
with a separate 8.352 microsecond state writeback. Those are summed kernel
durations for a single recorded workload. They cannot predict the effect
on unprofiled request latency.

## December 8 source cut

The four model-history inventories use these immutable revisions. A model whose last matching PR predates the cut keeps that PR date. Open-PR watch entries are proposals.

| Framework | Source commit | Example to inspect |
| --- | --- | --- |
| sgl-project/sglang | [`1e14b05c1741`](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c) | [Qwen4 release support](../model-pr-optimization-history/sglang/qwen4/README.en.md) |
| vllm-project/vllm | [`b57e6c4dfb6b`](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9) | [Phi-4 vision history](../model-pr-optimization-history/vllm/phi4-reasoning-vision/README.en.md) |
| NVIDIA/TensorRT-LLM | [`a08399bed391`](https://github.com/NVIDIA/TensorRT-LLM/commit/a08399bed39147c05f87b7aefe81bf9f8ecc6ecc) | [DeepSeek V4.1](../model-pr-optimization-history/tensorrt_llm/deepseek-v41/README.en.md) |
| lightseekorg/tokenspeed | [`8573652c428e`](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c) | [Qwen4](../model-pr-optimization-history/tokenspeed/qwen4/README.en.md) |

For Qwen4-35B-A3B the public model name, compatibility tokenizer and runtime model class are distinct. Match the native checkpoint's 36-token reference prompt and test the tool/visible-content split at the serving boundary. Query the named [release diagram](../skills/model-architecture-diagram/SKILL.md) for its sparse-attention schedule, and use the [Day-0 validation matrix](../skills/model-optimization/sglang-model-day0-support/references/day0-contract.md#qwen4-35b-a3b-release-gates) for processor and speculation dependencies.

The pinned HyperFrames assembler emits the main runtime and individual voice intervals. The export can have an apparently valid overall duration while one media track ends early. Compare the selected MP4 playback streams with the mounted project and allow silent intros or outros. [Voice mounts and timing](https://github.com/heygen-com/hyperframes/blob/d0b551d0330d4d2cd932348a911b5457ed1ed3c8/skills/pr-to-video/scripts/assemble-index.mjs#L386-L412) · [Publishing check](../skills/sglang-explainer-video/references/publishing.md).

SGLang, vLLM and TokenSpeed each published distinct launch and cache requirements for Qwen4. The AMD TokenSpeed recipe expects the Quark MXFP4 expert layout. The NVIDIA QSA cache has its own payload and scale layout. Consult the hardware-specific recipe when reusing an experimental-model trace. [SGLang config normalization](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/configs/qwen4_exp.py) · [vLLM model recipe](https://github.com/vllm-project/vllm/blob/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [TokenSpeed hardware matrix](https://github.com/lightseekorg/tokenspeed/blob/8573652c428e41d8c5c735fe502534092c20108c/docs/recipes/qwen4.md).

### Qwen4 serving check on one B300

On December 8 an NVIDIA B300 SXM6 ran the pinned [Qwen4-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c) with the Qwen4 release image, SGLang `0.5.24.dev1+gcd1dc28`, PyTorch `2.14.1+cu130`, FlashInfer `0.7.4` and Transformers `5.19.0`. The base run used TP1, a 4,096-token context, FlashInfer GDN, FP8 QSA indices, TRT-LLM attention and eager execution. The installed build logged `Qwen4ExpForConditionalGeneration` and FP8 weight dispatch.

The HTTP tokenizer matched all 36 high-effort and 37 thinking-off IDs from the native tokenizer. Greedy chat returned 42, 8 and 56 on three arithmetic prompts, SSE produced visible text `42`, a tool call returned an integer `id` of 7, and the vision path identified a red PNG. Two additional requests recorded independent EXTEND and DECODE traces. Sampling and trace collection used separate requests.

A separate NEXTN run used three speculative steps, top-k 1 and four draft slots. The same three prompts reproduced the base answers. A repetitive 64-token continuation accepted 48 of 48 proposed extra drafts across 16 verification rounds, as reported by the request's `spec_num_correct_drafts` and `spec_num_proposed_drafts`. Those 48 exclude the guaranteed token per round. A 2,454-token retrieval prompt and its 2,451-token follow-up both returned the code word. The warm prefill logged 2,432 cached and 19 new tokens. The compiler emitted a TileLang data-race analysis warning during the long case. These checks cover the observed responses and cache reuse. The warning's kernel-level cause is unresolved.

### Serving recipes, capacity and metrics

SGLang's interactive CLI selects a hardware cell from the package's `_commands` catalog and combines its environment with the launch command. The frozen tree contains 155 checkpoints and 967 cells, including 578 marked verified by SGLang. The benchmark can query every cell offline and renders 25 pinned single-node text plans. Its client tokenizer is a separate input. The pinned native tokenizers for all 25 checkpoints encoded a multilingual prompt and rendered a chat turn offline. The three Qwen4 clients used the root Python tokenizer with tiktoken, blobfile and xgrammar. Two Qwen4 plans also render the published TokenSpeed B300 commands with a local tokenizer passed through to SMG. Laguna-S-2.1 TP8/H200 and Step-5-Preview TP4/B300 use matched vLLM layouts. [SGLang selection](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/cli/interactive.py) · [SGLang benchmark tokenizer](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/benchmark/utils.py) · [TokenSpeed Qwen4 variants](https://github.com/lightseekorg/tokenspeed/blob/8573652c428e41d8c5c735fe502534092c20108c/docs/.vitepress/theme/recipes.ts#L1205-L1246) · [vLLM Laguna](https://github.com/vllm-project/recipes/blob/068d1ea14ddb63cd7ba1852702e1beef0ea74e13/models/poolside/Laguna-S-2.1.yaml) · [vLLM Step-5](https://github.com/vllm-project/recipes/blob/068d1ea14ddb63cd7ba1852702e1beef0ea74e13/models/stepfun-ai/Step-5-Preview.yaml)

SGLang's scheduler logger prints the enabled DP, PP, attention-CP, MoE-DP, TP and EP coordinates with an optional PID. The startup summary is emitted by TP0. Join worker allocations to TP0 only within their pipeline stage and data replica. An archived B300 PP2×TP2 Qwen3 log contained two TP1 weight allocations of 3.86 GiB each. The previous parser combined them into 7.72 GiB. Scrape comparisons use per-series counter differences and histogram sum/count differences. Eleven archived DeepSeek-V4.1 before/after scrape pairs each showed one request, 337,833 prompt tokens and 1,362 generated tokens. Histogram means matched independent arithmetic on the raw samples. [Scheduler prefix](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/managers/scheduler.py#L7938-L7965) · [TP0 capacity log](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/managers/scheduler.py#L1434-L1447) · [SGLang metrics](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/observability/metrics_collector.py) · [Prometheus histograms](https://prometheus.io/docs/practices/histograms/)

On the Qwen4 B300 run the model has 30 GDN and 10 QSA layers. The eager log showed 100.18 GiB of primary FP4 K/V and 95.17 GiB of recurrent state. The 195.35 GiB sum is a lower bound because the compressed FP8 index and BF16 pending ring are allocated separately. The base and NEXTN runs logged 18,676,160 and 23,368,576 pooled tokens respectively. Both admission caps were four requests with a 4,096-token context. [Qwen4 memory layout and logged allocations](../skills/llm-serving-capacity-planner/references/log-patterns.md).

### Profiler and compute verification

The trace merger rewrites worker PIDs. An H200 Kimi K3.1 capture with 96,057 raw events identified four runs per worker, each with 93 layers and a closing norm outside the decoder stack. The layer track produced 744 guides across both workers. Archived B300 MiniCPM5 and Qwen2.5 captures preserved 24,551 original events and 1,948 correlation flows after Perfetto import. [SGLang trace merger](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/utils/profile_merger.py) · [Kimi decoder](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/kimi_k3.py).

The fresh Qwen4-FP8 B300 traces contain 60,378 events and 4,968 kernels across three eager forward passes. Each pass has 84 grouped norms for 40 layers: L1 contributes three extra PLE norms and the output mixer contributes one. Pairing each attention and FFN HC combine with the model's expected GDN or QSA branch assigned all 4,540 in-layer kernels and excluded post-stack work. All 120 layer intervals agreed with the raw kernel names, timestamps and durations. The augmented traces retained every original event. The raw gzip SHA-256 hashes were `b4008297374f0bebe6960db7ddfc7e5ac1b90b9bdd036bd75f1a274314cdd126` for DECODE and `7829028882ec70491ef2e843ee65f565e428beb969a328629f352c5dfd4f03ca` for EXTEND. [Layer boundary rules](../skills/llm-pipeline-analysis/SKILL.md) · [GPU tracks](../skills/torch-profiler-layer-track/SKILL.md).

The Qwen4 BF16, FP8 and NVFP4 checkpoints share 40 target text layers. Five shapes per checkpoint exercised QSA prefix and tail handling, per-layer embeddings and the two gated residual sites. A meta-device check found read projections of 8192→256→8192 and an inject projection of 8192→4. The output mixer only reads. [QSA implementation](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/layers/attention/qsa/kernel.py) · [Qwen4 decoder](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/qwen4_exp.py) · [Gated residual implementation](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/layers/hyperconnection.py).

For Gemma 4 31B, 26B-A4B, unified 12B, E2B and E4B, upstream modules on the meta device and independently enumerated attention windows gave 430 comparisons across 215 layers. The estimates cover logical text-model work. Fused QKV projection kernels can perform additional work. [Gemma 4 modules](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/gemma4/modeling_gemma4.py) · [Unified model modules](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py).

## December 6 interface audit

Source inspection on **2026-12-06** covered the serving interfaces and dispatch
paths cited below. The per-model histories retain their own audit dates.
Record the deployed image digest, framework commit, CUDA/Triton/FlashInfer
versions and actual dispatch before applying a source-level conclusion.

| Source | Ref | Inspected commit |
|---|---|---|
| SGLang | `main` | [`5bd6a3dd0c7d`](https://github.com/sgl-project/sglang/commit/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34) |
| vLLM | `main` | [`8a2b2f0de14c`](https://github.com/vllm-project/vllm/commit/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1) |
| TensorRT-LLM | `main` | [`1bcac92769bc`](https://github.com/NVIDIA/TensorRT-LLM/commit/1bcac92769bc061558e00264fd40630c7e80e44e) |
| TokenSpeed | `main` | [`7f1070fbed42`](https://github.com/lightseekorg/tokenspeed/commit/7f1070fbed420011bb0acca656a5080ba7752cca) |
| FlashInfer | `main` | [`2842ff6c3909`](https://github.com/flashinfer-ai/flashinfer/commit/2842ff6c3909f6f76a6f26d1cbf68635644744b8) |

The [October audit](refresh-2026-10-05.md), model PR dossiers and GPU experiment
tables keep their original dates. The deleted SGLang `dsv4.1` branch at
[`f238b3cae10d`](https://github.com/sgl-project/sglang/commit/f238b3cae10db1575a632855fc69b2d1fe003142)
is historical evidence; current V4.1 code lives on main.

## Model history through December 7

The model dossiers trace first-parent history through the four main heads read
on 2026-12-07 at 07:18 UTC. A dossier can have an earlier last PR. Merged,
open and closed entries retain their individual dates. The December 6 serving
interface inspection above has its own source revisions.

| Framework and history | Frozen source and model boundary |
|---|---|
| [SGLang](../model-pr-optimization-history/sglang/README.md) | [`ea9480eae519` · MiniCPM-V resampler](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/models/minicpmv.py). In 4.5, visual keys carry the 2-D positional term and values carry the unmodified features. Version-specific template selection separately controls the thinking suffix. [Reviewed change](../model-pr-optimization-history/sglang/minicpm/README.en.md) |
| [vLLM](../model-pr-optimization-history/vllm/README.md) | [`486a9b171d0e` · Muse Spark DSpark context KV](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/muse_spark/nvidia/dspark.py). The drafter shares layer 0's RoPE table. Preserving that FP32 buffer and measuring the rotation precision of the selected provider are separate checks. [Reviewed change](../model-pr-optimization-history/vllm/muse-spark/README.en.md) |
| [TensorRT-LLM](../model-pr-optimization-history/tensorrt_llm/README.md) | [`7a6a9d4fb713` · DeepSeek V4.1 constructor](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/models/modeling_deepseekv41.py). A lowered CSA2 layout with a candidate publisher and consuming index layers checks SM100-family support, sparse DeepGEMM and index geometry before serving. [Consumer requirements](https://github.com/NVIDIA/TensorRT-LLM/blob/7a6a9d4fb7137f52e61e8f981620b260a0f1281d/tensorrt_llm/_torch/attention/backends/sparse/csa2/indexer.py) |
| [TokenSpeed](../model-pr-optimization-history/tokenspeed/README.md) | [`43493ad44cd7` · Muse Spark logits](https://github.com/lightseekorg/tokenspeed/blob/43493ad44cd7ae7246d04e2bff9548f9c23250df/python/tokenspeed/runtime/models/muse_spark.py). Attention DP can place the LM head on a different group from attention TP. Check which ranks own vocabulary shards and compare full-vocabulary logits for unequal row counts before sampling. [Reviewed change](../model-pr-optimization-history/tokenspeed/muse-spark/README.en.md) |

Ling 2.5 and Ring 2.5 both declare `BailingMoeV2_5ForCausalLM`. Their histories
include changes to the same `bailing_moe_linear.py` implementation. Model-specific
recipes and evaluations still belong to the checkpoint exercised.
[Ling config](https://huggingface.co/inclusionAI/Ling-2.5-1T/blob/9c9d569b9183743eadee7f5ff13c15526fd0c751/config.json) ·
[Ring config](https://huggingface.co/inclusionAI/Ring-2.5-1T/blob/3461a277cce382c664f619569f5e7d4bcb23efd1/config.json) ·
[vLLM registry](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/registry.py)

Later on December 7, the SGLang LFM and Nemotron Decision dossiers were
traced through `71f4cf9dd5ab`, and vLLM Nemotron Shortcut through
`4064369ebcca`. LFM's multi-tile prefill now writes convolution history
from the first tile. Check the first output tokens as well as the final
state when resuming a cached chunk. For Shortcut, deterministic top-k expert
accumulation and indexer validation during bucketed sparse-weight reloads
are separate changes, with different acceptance tests.
[LFM patch and caller](../model-pr-optimization-history/sglang/lfm/README.en.md#pr-54336---fix-lfm2_moe-write-back-shortconv-state-in-the-first-prefill-tile)
· [Shortcut changes](../model-pr-optimization-history/vllm/nemotron-shortcut/README.en.md).

The TensorRT-LLM GLM-5.3-Flash GB300 cases at `ac7dba0aa5d9` configure a
fixed draft acceptance length. Use those cases to compare the configured
serving workloads. A natural acceptance length requires a separate run.
On TokenSpeed at `e6bbb65f5755`, Kimi K3.1's direct FP8 query projection
lives in the shared DSA code in `glm5.py`. Its K3.1 regression test exercises
the projection through the model's decode path.
[GLM perf-sanity cases](../model-pr-optimization-history/tensorrt_llm/glm5-glm51/README.en.md)
· [Kimi decode and graph coverage](../model-pr-optimization-history/tokenspeed/kimi/README.en.md).

At the same TensorRT-LLM head, DeepSeek V4.1 Flash NVFP4's ModelingV2
router selects a two-rank GB300 target for context workers. Generation
workers use attention DP at 8 or 32 ranks, or attention TP at 8 ranks.
The two-node disaggregated stress case uses four ranks per worker and checks
native KV transfer, cancellation and post-stress GSM8K. Read the worker layout and
checkpoint alongside any reported acceptance length or accuracy.
[ModelingV2 targets and two-node QA](../model-pr-optimization-history/tensorrt_llm/deepseek-v41/README.en.md).

At vLLM `c1cfda79fab0`, check both the destination parameters and the
already-captured scale reads after a Nemotron Shortcut expert refit. They
exercise different stages of the loader. The same head enables uint8 page
and crop transfer for DeepSeek-OCR and the two Baidu Unlimited-OCR
checkpoints. DeepSeek-OCR-2 has its own vision implementation. At SGLang
`52dd39189390`, check that Jet-Nemotron's strided recurrent pool receives
the writes from prefill before evaluating the next decode step.
[Shortcut reload](../model-pr-optimization-history/vllm/nemotron-shortcut/README.en.md)
· [DeepSeek-OCR](../model-pr-optimization-history/vllm/deepseek-ocr/README.en.md)
· [Baidu processor differences](../model-pr-optimization-history/vllm/unlimited-ocr/README.en.md)
· [Jet state layout](../model-pr-optimization-history/sglang/nemotron-super/README.en.md).

At SGLang `1a4459760000`, a DeepSeek-V4 disaggregated decode worker clears
a recycled row's request state after the previous forward and before the peer
can write its replacement. The same head includes the Ling-3.2-Flash cookbook.
Its published measurements used source builds with model and template changes
that were still open at this cutoff. At vLLM `6c22c50e23c2`, Kimi K3's Triton
prefill can gather from a dense state row whose start address or stride lacks
16-byte alignment. Check both cases and the zero-state path.
[DeepSeek-V4 state release](../model-pr-optimization-history/sglang/deepseek-v4/README.en.md)
· [Ling-3.2-Flash recipe and measurements](../model-pr-optimization-history/sglang/ling3/README.en.md)
· [Kimi gather alignment](../model-pr-optimization-history/vllm/kimi/README.en.md).

vLLM Nemotron Shortcut can reuse logical SDSA key positions across MTP draft steps.
When evaluating reuse, include the draft-key policy, acceptance per position and
DCP size alongside the speculator settings. The frozen and fresh-key modes have
different inputs to the next draft. [MTP selection history](../model-pr-optimization-history/vllm/nemotron-shortcut/README.en.md).

## Comparing serving-client results

Both clients serialize zero milliseconds for an empty TPOT distribution.
For workloads with single-token outputs, retain the throughput and whole-request
latency. Only apply a TPOT SLA when the raw result supports a measurement.
The actual attempt count determines the success fraction. vLLM exposes failures
directly. An SGLang summary may require the detailed output lengths or the
measured count from the client log. The normalizer accepts the client format
separately from the framework that served the requests.
[SGLang metrics](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/benchmark/serving.py#L1158-L1313)
· [vLLM result export](https://github.com/vllm-project/vllm/blob/4064369ebcca527d8a38bffc38090d50cd81561b/vllm/benchmarks/serve.py#L1392-L1525)
· [Field mapping and replay command](../skills/llm-serving-auto-benchmark/references/result-schema.md).

Streaming requests can deliver several tokens in a single chunk. Both clients
emit zeros for an empty inter-token latency distribution. Keep measured ITL
separate from per-request TPOT; omit an all-zero summary when it gives no
evidence of a measured interval. [SGLang collection](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/benchmark/serving.py#L1176-L1186) · [vLLM summary](https://github.com/vllm-project/vllm/blob/6c22c50e23c20b2fe80ee912246b2e1a377a91ec/vllm/benchmarks/serve.py#L822-L832).

The December 7 SGLang client reads the first decode worker's acceptance
length from the final server-info snapshot, or the first worker for a
colocated server. vLLM reads server counters before and after the run. With
draft steps in the window, its mean length is one plus accepted tokens per
draft step. Its acceptance percentage uses drafted tokens as the denominator.
Keep the client and measurement scope with each result, especially on a shared server.
[SGLang snapshot](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/benchmark/serving.py#L1666-L1686)
· [vLLM counter deltas](https://github.com/vllm-project/vllm/blob/6c22c50e23c20b2fe80ee912246b2e1a377a91ec/vllm/benchmarks/serve.py#L1200-L1245).

The [SGLang Mistral Large 4 history](../model-pr-optimization-history/sglang/mistral-large-4/README.en.md) traces the October cookbook and December mainline support separately. The runtime resolves the checkpoint’s shared latent KV rows before allocating consumer buffers.

For Mistral Large 4, match precision to both the checkpoint and the hardware.
SGLang publishes the FP8 target-only and DSpark commands for eight B300s.
The NVFP4 low-latency command uses four GB300s, the bundled draft head and
a 64-request scheduler cap. The cookbook's 1,000- and 8,000-token input
scenarios have their own SLAs. Upstream's speed table used 1,024 input and
512 output tokens.
[FP8 commands](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json)
· [NVFP4 commands](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json)
· [Upstream benchmark shapes](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx).

Kimi-K2.5 converts to RGB before resize. Kimi K3 applies its source-mode resize
before compositing the background. Validate pixel bytes and rounded normalized
patch values, including transparent images and video frames. The upstream H200
and ROCm paths have different processor dispatch. [Serving history](../model-pr-optimization-history/sglang/kimi/README.en.md).

## Checkpoint identity in model planning

SGLang's Mistral Large 4 parser and loader both inspect the weight layout.
The FP8 release has a Transformers config alongside native shards. Its NVFP4
counterpart has native shards and a per-layer mixed-precision map. Inspect
the file list at the pinned revision before testing a converted checkpoint.
[Native parser selection](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/hf_transformers/mistral_utils.py#L746-L781)
· [Day-0 loading and state checks](../skills/model-optimization/sglang-model-day0-support/references/day0-contract.md#mistral-large-4-native-checkpoint-layout).

When pinning a GitHub-hosted renderer or template, the Contents API can
return a raw download URL for the same repository, revision and path.
Compare a pinned `ref` or raw path with the release-lock commit. The
Contents response's file `sha` identifies its blob.
[GitHub Contents API](https://docs.github.com/en/rest/repos/contents#get-repository-content)
· [Release lock](../skills/model-optimization/sglang-model-day0-support/references/day0-contract.md).

For Qwen3-VL-Reranker-2B, compare the model and server templates using
the arguments each expects. Supplying role-tagged messages and supplying
separate query/document fields can render different prompts from the same
inputs. Check rendered tokens and image placeholders before comparing
scores. SGLang's generation-based scorer reads the first token's top 50
logprobs. If a label is missing, the reported score can saturate even
when the checkpoint reference has two finite logits.
[Day-0 validation](../skills/model-optimization/sglang-model-day0-support/references/day0-contract.md#qwen3-vl-reranker-2b)
· [Score calculation](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/entrypoints/openai/serving_rerank.py#L634-L708).

For DeepSeek V4.1 Flash, count the local attention window and the compressed
rows visible to each query. With ratio two, the first token in a pair has no
access to that pair's compressed row. The KV source projects an index key
when the group completes. Indexers downstream of the publisher can score
up to 2,048 candidate blocks of eight keys. These limits apply to the
static FLOP estimate for the base, 1017 and corresponding NVFP4 exports.
[Visible rows](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_sparse_decode.py#L77-L88)
· [Publisher and consumer](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py#L562-L576)
· [Checkpoint revisions and model scope](../skills/model-compute-simulation/SKILL.md).

SGLang's Nemotron 3.5 Decision 8B scores single-token labels after one
bidirectional prefill. The two decision APIs share the checkpoint encoder.
Comparing their answers requires checking the prompt and label IDs, the
calibrated candidate probabilities and the original label mass. A successful
long-input read establishes capacity for that configuration. The upstream
131,072-token marker test recovered one of three expected answers on both
SGLang and the reference implementation.
[Reviewed PR and validation limits](../model-pr-optimization-history/sglang/nemotron-decision/README.en.md)
· [Scoring caller at the inspected head](https://github.com/sgl-project/sglang/blob/71f4cf9dd5ab17dc7ea796b7740bf803cfe2efd4/python/sglang/srt/entrypoints/openai/serving_decisions.py#L432-L477).

Qwen3.5 full attention packs an additional output gate alongside the query
and normalizes Q and K. Its linear-attention layers use a different input
projection. Qwen3.5-35B-A3B also applies a width-512 shared expert
alongside the eight selected routed experts. The text-decoder FLOP estimate
includes that branch even if the serving backend fuses it.
[Checkpoint config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json),
[SGLang QKV layout](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/qwen3_5.py#L1306-L1333)
and [shared-expert dispatch](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/qwen2_moe.py#L413-L454).

When comparing a trace to a hybrid decoder template, carry the reported
layer index into the JSON operator list and per-operator MFU table. For
example Qwen3.5-4B has a linear-attention first layer and full attention at
zero-based layer 3. [Qwen3.5-4B config](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json).

For Muse Spark Open, the external DFlash2 checkpoint can change independently
of the target. SGLang defaults an omitted external draft revision to `main`.
Record the target revision and draft revision separately in the release lock.
The draft config fixes the target layer indices used by the drafter. The
[Day-0 release contract](../skills/model-optimization/sglang-model-day0-support/references/day0-contract.md)
links the launch recipe, [revision default](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/arg_groups/speculative_hook.py#L131-L141)
and [pinned draft config](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2/blob/46c90f412549c472941a68382d91a99e5e6372a0/config.json#L8-L24).

Match Gemma 4 figures to checkpoint size. The 26B-A4B config routes eight
of 128 experts, while E2B and E4B use per-layer embeddings. Unified 12B
projects image and audio inputs through its own embedding paths. The
31B decoder's 60-layer configuration repeats five sliding layers followed
by one global layer. [26B-A4B config](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json)
· [31B layer sequence](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json)
· [Variant diagrams](../skills/model-architecture-diagram/references/source-notes.md#upstream-diagram-sources).

The architecture index selects each DeepSeek-OCR generation's own Figure 3.
GLM-OCR Figure 2 includes the document pipeline and key information
extraction. The Qwen3-Omni overview includes the Talker used by Instruct.
Resolve the requested variant before returning that figure.
[DeepSeek-OCR](https://arxiv.org/html/2510.18234v1#S2.F3),
[DeepSeek-OCR 2](https://arxiv.org/html/2601.20552v1#S2.F3),
[GLM-OCR](https://arxiv.org/html/2603.10910v1#S2.F2)
and [Qwen3-Omni variant table](https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/README.md#L208-L212).

The Qwen-Image base, Layered and 2.0 reports use different architecture
figures. In particular, Layered includes the RGBA VAE and layer
decomposition path. LFM3-Audio-2B and LFM3-Omni-2B also publish separate
diagrams for their input and output modalities.
[Qwen-Image Figure 6](https://arxiv.org/html/2508.02324v1#S2.F6)
· [Layered Figure 4](https://arxiv.org/html/2512.15603v1#S3.F4)
· [2.0 Figure 8](https://arxiv.org/html/2605.10730v1#S3.F8)
· [LFM3 Figures 13 and 14](https://arxiv.org/html/2612.00514v1#S9.F13).

Qwen3-ASR-0.6B, ASR-1.7B and ForcedAligner-0.6B all declare the same
generation class. Inside the thinker, the aligner uses a classifier over
timestamp bins where the recognizers project to the text vocabulary.
The requested checkpoint determines which author diagram to return.
[Head construction](https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/core/transformers_backend/modeling_qwen3_asr.py#L1084-L1089)
· [Qwen3-ASR architecture figures](../skills/model-architecture-diagram/references/source-notes.md#upstream-diagram-sources).

For Phi-4-Reasoning-Vision-15B, the original diagram follows SigLIP-2 visual
tokens through an MLP into Phi-4-Reasoning. Microsoft's separate multimodal
checkpoint adds an audio encoder, an audio projector and modality-specific
LoRAs around the Phi-4-Mini backbone.
[Reasoning-Vision Figure 3](https://arxiv.org/html/2603.03975v1#S2.F3)
· [Phi-4-Multimodal Figure 1](https://arxiv.org/html/2503.01743v1#S2.F1).

## Selecting a usable GPU trace

On the vLLM main head inspected on December 7, `create_frontend_profiler`
selects CPU activity. The GPU worker constructs a separate profiler with its own
worker name. Frontend export can therefore finish while the requested worker
file is still being written. In a shared output directory, require fresh file
content and a completed device kernel event. A host launch with a stream
argument, a memory transfer or a GPU user annotation alone cannot establish
model kernel execution. The analyzer keeps its rank preference within the capture
once it finds files with usable kernel data.
[vLLM frontend activities](https://github.com/vllm-project/vllm/blob/aa151b40925e42a20c79475660c3d84555687af9/vllm/profiler/wrapper.py#L785-L809) ·
[vLLM worker](https://github.com/vllm-project/vllm/blob/aa151b40925e42a20c79475660c3d84555687af9/vllm/v1/worker/gpu_worker.py#L1550-L1588) ·
[SGLang stage and rank export](https://github.com/sgl-project/sglang/blob/9c0721f5391b96f5ae4849c8d71902eeac58f257/python/sglang/srt/managers/scheduler_components/profiler_manager.py#L345-L372)

The [MiniCPM5-1B B300 run](../skills/llm-serving-auto-benchmark/references/paired-validation.md#minicpm5-1b-on-one-b300-december-7-2026)
exercised stage selection on native SGLang exports and records the corresponding
token comparison, request timings and task scores.

SGLang labels each CPU forward with a `step[...]` annotation. Use its
same-thread interval to label traced ATen operators, including DSpark/DFlash
draft forwards and target verification where those stages were recorded.
The GPU annotation can share the name on a different track.
[SGLang step names](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/observability/profile_utils.py#L474-L518).

When loading a capture directory, prefer the original worker exports containing
timed GPU kernels. If only CPU or incomplete originals remain beside a usable
SGLang merged export, analyze the merged file. Count each capture once.
[SGLang merge output](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/utils/profile_merger.py#L54-L79).

In an SGLang merged trace, each worker's GPU and host PIDs share a bracketed
rank prefix such as `[TP01-EP00]`. The merger preserves External IDs and CUDA
correlation IDs from the individual workers. Select the rank before joining
host launches, Python frames and stage annotations to its GPU kernels. The
same selection applies to the mapping and formal traces of a paired report.
[SGLang merger](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/utils/profile_merger.py#L115-L159)
· [Profiler CLI](../skills/llm-torch-profiler-analysis/SKILL.md).

### Layer boundaries and CUDA graph display lanes

The vLLM 0.34.0 native Qwen2 decoder opens its first layer with a plain
input norm, carries a residual into subsequent norms, and finishes with one
more fused norm after the decoder loop. On the Qwen2.5-0.5B-Instruct B300
eager trace, treating only fused norms as starts assigned the first
attention of each pass to the wrong half. All 72 corrected layer ranges
matched the device slices from Perfetto v59.1 within 0.5 microseconds when
printed. On the December 7 vLLM main head the registry selects the Transformers
backend for this checkpoint, so establish the norm sequence from the actual run.
[Qwen2 decoder](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2.py#L304-L324)
· [Final norm](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2.py#L428-L444)
· [Native CUDA symbols](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/layernorm_kernels.cu#L274-L306)
· [Inspected main registry](https://github.com/vllm-project/vllm/blob/46996afaef52b75cc74132d197b55ecf4899395b/vllm/model_executor/models/registry.py#L831-L832)
· [Perfetto JSON metadata handling](https://github.com/google/perfetto/blob/1e9c61e9844affd7dccd3d42d9ea9f3a3d10cf6d/src/trace_processor/importers/json/json_trace_parser.cc#L482-L489).

In the SGLang Llama path the first input norm starts the residual stream,
attention and FFN each have a norm boundary, and the model applies a final
norm after the decoder loop. In the captured unquantized MiniCPM5-1B path
this yields one plain norm followed by 48 fused add-norms per 24-layer pass.
Use the last fused norm as the end of the stack. In the B300 EXTEND and
DECODE files this separates 96 layer intervals across four passes from
sampling and other model-level work. Compiled or quantized variants need
their own verified anchor sequence.
[Decoder stages](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/srt/models/llama.py#L412-L426),
[decoder loop and final norm](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/srt/models/llama.py#L498-L513)
and [CUDA norm modes](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh#L20-L27).

PyTorch’s `graph_lanes="all"` can place kernels from different hardware
streams on the same display track. The exporter sets both `tid` and
`args.stream` to the display lane and records the hardware stream in
`args.original_stream`. Use that field for stream counts and overlap.
Kineto CUDA `ac2g` flow IDs are CUPTI correlation IDs. Check the ID on the
candidate device activity before moving a flow endpoint between tracks.
[PyTorch graph lane layout](https://github.com/pytorch/pytorch/blob/5956ee9f0ec33c6a7b63afe13d213437df0444c4/torch/profiler/_chrome_trace_export.py#L378-L403),
[Kineto CUDA activity IDs](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivity.h#L65-L70)
and [flow endpoint writer](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/output_json.cpp#L1025-L1046).

SGLang's FlashInfer multi-item scoring updates all three rotary axes for text
requests that consume MRoPE. Check the same item after different preceding
items, and verify that mixed-batch image coordinates stay intact. The Ascend
A3 entries in the same [Qwen3.5 history](../model-pr-optimization-history/sglang/qwen35/README.en.md)
trace deployment choices for three specific model sizes.

The compact trace's sidecar stores retired metadata and source event
positions. Keep it together with the derived trace to reconstruct the original
event order. Both compact and annotated exports finish their reports before
writing their output trace and clean up newly created files on write errors.
[Layer and compact trace outputs](../skills/torch-profiler-layer-track/SKILL.md).

## Profiler control and output

| Framework | Current contract | Capture consequence |
|---|---|---|
| SGLang | [SchedulerProfilerManager](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/managers/scheduler_components/profiler_manager.py) is v1/default. Opt-in v2 moved to [observability/profile_utils.py](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/observability/profile_utils.py); it remains stage-auto only, with `profile_by_stage=true`, no `start_step`, merge or manual stop. | The helper targets v1 on builds permitting its unauthenticated requests. For current builds use the authenticated capture in the profiler skill. `with_stack` defaults true; `record_shapes` defaults false in both v1 and v2. Set shapes explicitly for an attribution capture that needs them. Label `profile_id` for distributed merging. The staged helper returns a unique capture directory, excluding prior runs under the same root. `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS` can defer native stage capture until sufficient admission; check the actual batch. |
| vLLM | [StartProfileRequest](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/entrypoints/serve/profile/api_router.py) accepts optional `profile_prefix`, `delay_iterations`, `max_iterations`, `profiler_kwargs`. Routes still require a configured profiler. [ProfilerConfig](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/config/profiler.py) distinguishes iteration limits from warmup/wait/active schedules. | The helper negotiates prefix/limit fields through the running server's OpenAPI and sends only advertised overrides. Older or OpenAPI-disabled servers use bodyless launch-configured control. Output directory remains launch-configured. `capture_torch_profiler` is deprecated and has no effect; model runner V1 was removed. A single API process can record a CPU trace with the same prefix as the workers. Select worker files for GPU timing. Multiple API processes sharing one engine disable frontend profiling. |
| TensorRT-LLM | [StartProfileRequest](https://github.com/NVIDIA/TensorRT-LLM/blob/1bcac92769bc061558e00264fd40630c7e80e44e/tensorrt_llm/serve/openai_protocol.py) supports `output_dir`, `num_steps`, `start_step`, `activities`. [ProfileController](https://github.com/NVIDIA/TensorRT-LLM/blob/1bcac92769bc061558e00264fd40630c7e80e44e/tensorrt_llm/_torch/pyexecutor/profiling.py) claims a pending window atomically, rejects overlapping starts, and starts/stops Kineto on the executor thread. | The helper sends native directory and CPU/GPU activities. No rank0 patch is needed. Kineto records shapes and modules with Python stacks disabled. Do not use parallel capture clients on one engine. |
| TokenSpeed | [worker Profiler](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/python/tokenspeed/runtime/engine/profiler.py) is driven by the Rust host's forward thread; `note_forward` counts committed forwards. [Rust start_profile dispatcher](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/tokenspeed-engine/crates/ts-control/src/calls.rs) translates known options into [ProfileReq](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/tokenspeed-engine/crates/ts-wire/src/control.rs) and rejects unknown fields. | The old Python `request_handler`, `scheduler_control_client`, and `control_server` paths are gone. [serve orchestration](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/python/tokenspeed/cli/serve_smg.py) fronts the headless engine with external pinned SMG wheels. Verify HTTP forwarding on the installed gateway. Supported Rust hosts align scheduler spans to Kineto time using `baseTimeNanoseconds`. If the span merge fails, the worker exports the original torch trace. |

Both SGLang ingresses require a configured admin key for profiling. A missing
server admin key returns 403. Missing or incorrect bearer credentials on a
configured server return 401. Use the serving API key for inference and the
admin key for control. [Shared route levels](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/utils/auth_levels.json)
and [capture example](../skills/llm-torch-profiler-analysis/SKILL.md#capture-against-a-running-server).

TokenSpeed's current worker validates profiler prerequisites before changing
state: AMD GPU/Proton requires `HSA_TOOLS_DISABLE_REGISTER=0`; Proton cannot
combine with GPU/CUDA_PROFILER and AMD Proton uses `ROCR_VISIBLE_DEVICES`,
not `HIP_VISIBLE_DEVICES`. Torch CPU/GPU requires process-global
`profile_all_threads` support because inference runs on a Rust-owned thread.
`EXPERT_LOAD` requires counters/device and refuses online EPLB. Native Proton,
MEM and expert-load artifacts are not Chrome traces.

Trace names remain framework-specific:

- SGLang: `[prefix-]<profile_id>-TP-<t>[-DP-<d>][-PP-<p>][-EP-<e>][-EXTEND|-DECODE].trace.json.gz`.
- vLLM workers: `[prefix_]dp<d>_pp<p>_tp<t>_pcp<c>_dcp<c>_ep<e>[_rank<g>].<ts>.pt.trace.json.gz`;
  frontend: `[prefix_]<host>_<pid>.async_llm.<ts>.pt.trace.json[.gz]`.
- TensorRT-LLM: HTTP windows write `trtllm-trace-<id>-rank-<rank>.json`.
  Multiple environment-driven windows insert `-iterations-<start>-<stop>`
  before the final extension.
- TokenSpeed: `<profile_id>-[DP<d>-]TP<t>[-EXTEND|-DECODE].trace.json.gz`.

A successful response does not prove a fresh GPU trace exists. Verify nonzero
GPU events, actual phases, ranks and warmup. Read from a shared mount or copy
artifacts back explicitly; never substitute an older trace. Keep all ranks
for collective/skew diagnosis.

Mistral-7B v0.1 has a 4,096-token attention window on every decoder layer.
In v0.3 the window is null and the model uses a full causal mask. The
simulator applies that distinction when a decode context or chunked prefill
crosses the window.
[v0.1 config](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/config.json)
· [v0.3 config](https://huggingface.co/mistralai/Mistral-7B-v0.3/blob/caa1feb0e54d415e2df31207e5f4e273e33509b1/config.json)
· [Mistral mask selection](https://github.com/huggingface/transformers/blob/b11ef225d51d27a4638f58061ba2c5a26b0a43d2/src/transformers/models/mistral/modeling_mistral.py#L348-L364).

Shape-based FLOPs for ATen matmul use the broadcast output batch and promote
vector operands to one row or column. For addmm and baddbmm, use the two
matrix arguments following the bias. Linear stores its weight as output by
input features. These are arithmetic counts for each recorded operation.
A single logical linear can emit nested matmul and mm scopes in the same
CPU thread. Use the outer product once when aggregating arithmetic.
[ATen linear implementation](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/aten/src/ATen/native/Linear.cpp).
[ATen matmul dispatch](https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/aten/src/ATen/native/LinearAlgebra.cpp#L2022-L2192).

## DS V4.1 dispatch and numerical boundaries

[deepseek_v4_mhc.py](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4_mhc.py)
owns mHC dispatch, while
[deepseek_v4_boundary.py](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4_boundary.py)
connects it to layer boundaries. V4.1 carries the previous sublayer's pre
coefficients. Blackwell V4.1 decode/verify mHC post + combine + norm now admits 1–2048 rank-local rows when previous-pre, hidden width 5120, multiplicity 4 and a compatible next norm are present, with prefill CP and batch-invariant mode off. It can fill the next MegaMoE consumer's input views or emit FlashInfer-swizzled MXFP8 for a compatible consumer. Opt-in Mega mHC prefill uses DeepGEMM on SM100 and a BF16 aiter boundary on gfx950. [Dispatch](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4_mhc.py#L781-L941) and [row limits](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/kernels/ops/layernorm/mhc_post_combine_norm_decode.py#L16-L59).

The [mHC dispatch matrix](../skills/llm-torch-profiler-analysis/references/fuse-overlap-catalog.md#residual-mixing-and-collective-epilogues)
tracks collective ownership and output formats. The [V4.1 dossier](../model-pr-optimization-history/sglang/deepseek-v41/README.en.md)
records the independent 32–256-row gate for the BF16x3 coefficient projection.

Cached state is valid only for the residual and rows that produced it.
`HcState.with_residual` drops cached normalized/quantized input and statistics;
`take_rows` narrows ordinary per-row state but drops swizzled MXFP8 pairs.
Engram seams and missing next boundaries can terminate a fused handoff.
For overlap, `use_stats_stream` selects decode or nonempty target verify;
Hopper restricts this to M=1 or decode M=2–64. `_compute_triplet` joins before
post consumes coefficients. Mega mHC can supply cached next statistics, so
check for coefficients carried in state before looking for a side-stream producer.
On CUDA decode/verify with attention DP1 and no active prefill CP, multistream
Engram keeps embedding reductions in layer order, projects the hashed embeddings
on a side stream and joins each layer before gating the residual.
[Projection](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4.py#L4205-L4252)
and [consumer](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4.py#L4470-L4499).

[WO-A dispatch](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/models/deepseek_v4.py)
selects GEMV, small-batch GEMM or token-major BMM using phase, shape, strides,
platform and consumer format. Check target and DSpark draft separately;
request concurrency does not equal kernel M. Preserve intermediate BF16
rounding and the next consumer's MXFP8 scale layout when moving quantization.

[Main defaults](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/environ.py)
set `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=False`, `SGLANG_DSV4_KV_LAYOUT=v4`
and `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=False`. The V4.1
[backend resolver](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/arg_groups/deepseek_v4_hook.py#L54-L70)
can select `flashmla_mega` with an unset layout, SM100-family CUDA and E4M3
cache, subject to the attention topology. In that case the
[pool](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py#L222-L254)
resolves to `v41` unless `v41_new` was requested. The historical dsv4.1 branch
enabled fused finalize by default; its accuracy results retain that setting.
The [paged KV contract](../skills/llm-torch-profiler-analysis/references/fuse-overlap-catalog.md#paged-kv-storage-contract)
distinguishes split and interleaved payload/scale layouts, page padding and
reader compatibility. The 528 B/288 B figures are per stored token before
page padding, not whole-model KV capacity.

[Detailed step annotations](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/model_executor/step_span_utils.py)
carry context/generation sums of query lengths, KV lengths, squared query
lengths and query×KV lengths. Verify/Draft widths come from speculative shape,
not acceptance length. These aggregates help check an analytical template;
the bundled simulator does not automatically ingest them.

## Sparse indexing and cache writes

Use the concrete producer and selector when diagnosing DSA/V4.1 traces:

- In the V4.1 full indexer, `flashinfer` top-k keeps dense scoring. Opt-in
  FP4 prefill LiteTopK requires the sgl-kernel selector and matching hardware,
  head count, K and rank-local chunk size. [Full-indexer dispatch](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/layers/attention/dsv4/v41_indexer/__init__.py#L93-L120).
  DSA's DCP route also
  needs cross-rank selection/merge, local slots and local counts. A selector
  replacement must preserve those outputs and graph-owned storage.
- The [DSA top-k backend](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py)
  already passes row mappings on eligible packed-v2 and FlashInfer paths;
  the legacy AOT fallback still gathers the wide page table. Attribute a
  visible gather to its actual branch before proposing its removal.
  Packed-v2 can mask score prefixes in place, so overlapping rows or another
  consumer of that buffer need separate handling.
- Hopper's 1 GiB prefill score budget bounds an intermediate tensor, not
  total model memory. Compact physical columns and logical sequence lengths
  are different coordinate systems. Preserve scheduler geometry and live
  lengths when reusing sparse plans; unwritten score tails require bounded
  consumers. See the [indexer catalog](../skills/llm-torch-profiler-analysis/references/fuse-overlap-catalog.md).
- The current DeepGEMM pin has separate legacy and modern MQA callers.
  Schedule buffers, request indices and FP32/BF16 conversion ranges must
  match the selected API. Historical full-width FP32-copy baselines do not
  represent current prefix-only conversion or native BF16 selection.
- SGLang's fused FP8 prefix commit requires equal K/V row widths, E4M3
  storage and resolvable scales. Preserve tensor-versus-host division and
  source-dtype rounding before saturation. Prefix commit can write slot zero;
  an ordinary cache writer may reserve that slot for padding. The unified
  MHA view and legacy pool are separate dispatch paths.
- Qwen3 may produce Q with model-specific fused norm/rotary kernels, bypassing
  the generic rotary entry point. Follow the actual producer before attributing
  a remaining Q cast to a missing RoPE fusion. Removing a BF16/FP16 intermediate
  before FP8 conversion changes the numerical contract.

vLLM's DeepSeek V4.1 ROCm expert post-load hook can run on a draft with no
eligible expert layer while preserving the target's fused route. Interpret a
missing amd_kernels import in the context of the target or draft's selected
layers. [Expert loader history](../model-pr-optimization-history/vllm/deepseek-v41/README.en.md).

## Compiler and dependency dispatch

- SGLang's CUDA package requires `flashinfer_python[cu13]==0.7.5.post1`. Its Dockerfile uses the same default for the cubin package and adds a matching JIT cache only when `INSTALL_FLASHINFER_JIT_CACHE=1` (default 0). Record the installed distributions when interpreting kernel availability. [Package](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/pyproject.toml#L41) and [Docker build](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/docker/Dockerfile#L301-L324).
- vLLM defaults attention-output quant fusion off at O0–O3, including for quantized checkpoints. An explicit request still needs the attention and quant nodes in the same graph and layer support for the quant key. Base CUDA/ROCm RoPE ordinarily goes through vLLM IR. After IR lowering, optional alias-aware view cleanup can expose downstream fusion. Ordinary ROCm RoPE/cache matching requires full rotary and a power-of-two head size. [Level defaults](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/config/vllm.py#L199-L382) and [compile guide](../skills/llm-torch-profiler-analysis/references/vllm-torch-compile-fusions.md).
- vLLM MRV2 prepares attention metadata for both full and piecewise graph capture.
  Trace the persistent slot addresses and the cache-write owner. [Capture caller](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/v1/worker/gpu/cudagraph_utils.py#L982-L1009).
- FlashInfer's block-scaled cluster split-K tactic takes M≤32 and 2 or 4 K slices. K must be divisible by `128 × slices` for MXFP8 or `256 × slices` for NVFP4. With PDL, scalar alpha is read after the grid dependency wait. Each owner CTA acquires the cluster barrier before reading peer FP32 partials and applies per-token alpha to the reduced output. For eligible MXFP8 inputs the CuTe-DSL runner can instead select warp split-K. Record the resolved backend and tactic with the shape. [Kernel eligibility](https://github.com/flashinfer-ai/flashinfer/blob/2842ff6c3909f6f76a6f26d1cbf68635644744b8/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100_splitk.py#L187-L244), [cluster reduction](https://github.com/flashinfer-ai/flashinfer/blob/2842ff6c3909f6f76a6f26d1cbf68635644744b8/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100_splitk.py#L1586-L1643) and [runner selection](https://github.com/flashinfer-ai/flashinfer/blob/2842ff6c3909f6f76a6f26d1cbf68635644744b8/flashinfer/gemm/gemm_base.py#L8971-L9005).

- FlashInfer Cake collective/finalize selection depends on TP, token count,
  expert layout, output dtype and available workspace. Preserve routing-weight
  rounding and the location of shared-expert addition. PDL permits early
  residence but dependency waits can remain inside the kernel duration.
  Scratch whose addresses were captured by a graph must remain alive.
- On the ordinary TokenSpeed V4.1 layer path, pending reductions take the
  communication fusion first. Decode can use a packed boundary or overlap
  coefficient work with the next sublayer. Where those routes decline, the
  layer can try MegaMHC. Warm the capture stream before recording so DeepGEMM
  initializes the split barriers whose epoch advances on replay. The earlier
  breakable-capture exclusion applied to the November revision.
  [Layer dispatch](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/python/tokenspeed/runtime/models/deepseek_v41.py#L2554-L2618)
  and [barrier contract](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cuda/mega_mhc.py#L109-L130).
  DSpark cycle timing includes draft and verify work. Compute per-accepted-token
  latency from the actual accepted-token count.

TensorRT-LLM's Qwen4-Exp QSA budget includes local attention layers’ index keys,
shared position coordinates and block packing. Compare the target and a separately allocated
MTP draft using their respective local layer counts. [Estimator change and test geometry](../model-pr-optimization-history/tensorrt_llm/qwen4-exp/README.en.md).

## Memory sizing

vLLM decorates worker logs with their parallel coordinates. Weight loading
and device memory belong to that worker, while the engine reports the shared KV
token budget and scheduler limits. Keep the worker identity with the device
figures when multiple ranks write the same log. [Worker log prefixes](https://github.com/vllm-project/vllm/blob/ea1e6f65f2fec8acafa150f4bea697fbee75bb61/vllm/v1/executor/multiproc_executor.py#L1299-L1331).

For cold requests in an SGLang paged KV pool, use the page size resolved at
startup. A page tail belongs to the request that owns the page. Round each
independent sequence up before dividing the token capacity and applying the
scheduler cap. [Page allocation](https://github.com/sgl-project/sglang/blob/a4d93b2ee0dbb79705671c45e234af869832b46a/python/sglang/srt/mem_cache/allocator/paged.py#L219-L254) · [Page-count calculation](https://github.com/sgl-project/sglang/blob/a4d93b2ee0dbb79705671c45e234af869832b46a/python/sglang/srt/mem_cache/utils.py#L238-L263).

On SGLang Qwen3.5-122B-A10B-FP8, 12 of the 48 text layers allocate
full-attention KV per token. In the H200 TP2 log, BF16 KV consumes 30.00 GiB
per rank for 2,621,190 tokens, consistent with 12,288 bytes per token.
The 26.97 GiB recurrent allocation scales separately with slots and state
shape. Use the logged storage dtype and attention TP to cross-check the
payload, and the scheduler limits for concurrency.
[Checkpoint layer interval and KV geometry](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8/blob/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9/config.json)
· [SGLang pool layer selection](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/model_executor/pool_configurator.py#L328-L343)
· [Per-rank log patterns](../skills/llm-serving-capacity-planner/references/log-patterns.md).

SGLang logs the scheduler token pool, running-request limit and model context
length together. vLLM logs non-default CLI arguments as a dictionary that
can contain config objects. The scheduler sizes its runner with `max_num_seqs`
and uses that count for admission unless `max_num_active_seqs` lowers it. One full-length request consumes whole blocks
across device groups. When host groups apply, the smaller pool limit
determines the reported concurrency and equivalent tokens. Use the scheduler
limit for resident sequences and the context limit for each request. Retain
the logged KV ratio as evidence at the configured model length.
[SGLang scheduler limits](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/srt/managers/scheduler.py#L1439-L1445),
[vLLM startup arguments](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/entrypoints/common/startup.py#L67-L96),
[scheduler cap](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/sched/scheduler.py#L149-L157),
[KV group limits](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/kv_cache_utils.py#L1148-L1171)
and [pool labels](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/kv_cache_utils.py#L1191-L1225).

[KV sizing](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/mem_cache/kv_cache_configurator.py)
reserves `pre_model_load_memory * (1 - mem_fraction_static)`, subtracting it
and model-specific reservations from currently free memory. It does not
multiply post-weight free memory by the fraction.

For SGLang startup OOMs, the fraction hint now includes post-sizing multimodal allocations and any fixed DFlash draft KV ring. Mamba and activation reserves can also constrain the actual budget. DSV4's logged `available_bytes` is the input to the pool solver. It subtracts C128/C2/C4 and SWA fixed amounts, aligns to pages and checks low-ratio KV/indexer padding before logging `full_token`. The capacity analyzer reports those reservations by TP rank and uses the final scheduler token cap for request estimates. [Pool solver](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/model_executor/pool_configurator.py#L2032-L2098).

[Post-capture eligibility](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/arg_groups/overrides.py)
and [physical pool resizing](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/model_executor/model_runner_components/kv_pool_runtime.py)
now cover eligible DFlash-family draft pools with the target. Distinct backing
owners are deduplicated; the final budget includes their physical bytes and
reserves canary workspace. Target summary starts a resize round, followed by
one `Post-capture KV sizing: draft KV cache allocated.` line per draft owner.
Sum these per rank; never let the last draft overwrite the target. VA upper
bounds are not allocations; independent pools and Mamba state remain separate.

The feature remains opt-in and CUDA-only. Gates exclude logical-page KV
sharding, memory saver, incompatible Mooncake/EFA pools, unified disaggregated NIXL transfers,
MiniMax sparse attention, prefill-only cache
disable, insufficient role-specific graph coverage and compressed-KV models.
DCP/MLA need unified memory. There is no blanket exclusion of every speculative
or mamba-ish model; uncovered decode/mamba activation reserves still matter.
Use final logs rather than extrapolating ordinary dense-KV arithmetic to
compressed pools or speculative buffers.

## Scheduler load during incident triage

SGLang assigns `/generate` normal serving credentials. For a keyed trusted-dump
replay, pass the serving API bearer key to the helper. A proxy prefix belongs in
`--base-url`. [Route levels](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/utils/auth_levels.json#L24)
and [authentication middleware](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/utils/auth.py).

An exported Prometheus sample can include a millisecond timestamp after its value.
Keep the value and decode only the defined escapes in UTF-8 labels. An unavailable
counter component leaves its total unknown. [Prometheus sample grammar](https://prometheus.io/docs/instrumenting/exposition_formats/#line-format).

A partial transfer can truncate one saved endpoint while the other probes
remain readable. Keep the damaged filename and the source filename for the
usable load response in the summary. A corrupt health error sidecar leaves
the verdict unknown even if an earlier success file remains.

The SGLang native generation stream can carry an error after HTTP 200.
Read the SSE body through its completion marker, inspect each result's
finish reason and retain the batch index. A scheduler abort and a broken
transport need different diagnoses. Include response-body time when
reporting request latency.
[HTTP stream writer](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/entrypoints/http_server.py#L1001-L1046)
· [Abort propagation](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/managers/tokenizer_manager.py#L2925-L2948)
· [Batch indices](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/managers/tokenizer_manager.py#L3268-L3305).

A successful HTTP response can contain a scheduler slot initialized with
`timestamp=0`. The shared-memory writer creates that slot with zero-valued
occupancy before its first scheduler update. The Python frontend can already
attach pushed-but-unreceived counts. Read those independently and report
which DP ranks have published occupancy. The full and filtered load probes
are separate requests, so select one response at a time. In PD decode the
host staging pool may block new preallocation, or transferred KV may have
landed but still be waiting for device admission. Inspect the two fields on
the affected rank. [Initial snapshot](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/load_snapshot.py#L504-L512),
[frontend intake](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/tokenizer_control_mixin.py#L1073-L1085)
and [decode queue fields](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/load_snapshot.py#L177-L191).

## Verifying an explainer video

HyperFrames assembles available storyboard frames in document order. The
published index records their paths in `data-composition-src`; later caption
mounts use a different directory. Use those mounts to locate the closing
frame for link checks, including when an old cut remains on disk.
[Assembly loop](https://github.com/heygen-com/hyperframes/blob/d0b551d0330d4d2cd932348a911b5457ed1ed3c8/skills/pr-to-video/scripts/assemble-index.mjs#L250-L283).

An MP4 can report the expected duration and dimensions after losing its
narration or retaining only cover artwork. Read the streams from the file
selected for delivery. Check for an audio stream and a video stream without
the attached-picture disposition. Listening
to the narration and checking subtitle alignment remain part of the review.
[FFprobe stream dispositions](https://github.com/FFmpeg/FFmpeg/blob/946fcce07b6dcd0331c8cc609192aeff5e1924f8/fftools/ffprobe.c#L1929-L1931)
· [Format duration](https://github.com/FFmpeg/FFmpeg/blob/946fcce07b6dcd0331c8cc609192aeff5e1924f8/fftools/ffprobe.c#L2478)
· [Publication checks](../skills/sglang-explainer-video/references/publishing.md).

For re-voicing, the setup workspace owns the Python environment and
HyperFrames scripts. The invoked skill supplies the retimer, quality checks
and default narration engine. An older setup can still point to a previous
checkout after a skill update. [Setup and re-voice workflow](../skills/sglang-explainer-video/SKILL.md).

Frame compositions register a paused GSAP timeline on `window.__timelines`.
A registration may immediately follow the registry initializer on the same
line. When replacing it with a voice-time wrapper, keep the initializer and
all adjacent JavaScript intact. The SGLang #42565 video used both layouts
across 37 voiced frames. [Retiming workflow](../skills/sglang-explainer-video/SKILL.md).

## Maintaining this evidence

The model history generator resolves one commit per framework. Its model file
inventory, first-parent PR trace, dossier and framework index use that same
commit, including when the source checkout has staged edits.

A full upstream PR URL identifies the repository as well as the number. Pass it to the [history query](../model-pr-optimization-history/SKILL.md) when retrieving a reviewed change across frameworks.

Read caller and implementation at the same SHA. Keep numerical/performance
claims tied to their actual experiment and distinguish pending proposals from
code available in the deployed revision.
Use [dispatch principles](../skills/llm-torch-profiler-analysis/references/heuristics.md#establish-dispatch-and-numerical-contracts)
and [paired validation](../skills/llm-serving-auto-benchmark/references/paired-validation.md)
when testing a candidate.
