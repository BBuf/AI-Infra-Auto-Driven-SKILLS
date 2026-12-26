---
name: llm-torch-profiler-analysis
description: "Analyze existing Torch Profiler Chrome traces or capture from SGLang, vLLM, TensorRT-LLM and TokenSpeed servers. Return kernel attribution, overlap opportunities and fusion patterns; use for model dispatch, CUDA Graph gaps, stream contention or exposed kernel tails. Includes existing SGLang Omni traces."
---

# LLM Torch Profiler Analysis

Produce three tables: kernel/source attribution, overlap opportunities, and
fusion patterns. Start from the user's trace or running server. Inspect the
actual model, framework revision, phase, device/rank and parallelism before
choosing a fast path. Existing traces need no GPU or framework installation.
The Python analyzers use the standard library.

Read [source contracts](../../docs/upstream-source-contracts.md) for dated
source inspections and version-sensitive profiler APIs. Apply the general
[dispatch and numerical principles](references/heuristics.md#establish-dispatch-and-numerical-contracts)
to every model. The [fusion catalog](references/fuse-overlap-catalog.md)
contains concrete operator families, eligibility examples and storage contracts;
the [overlap catalog](references/overlap-catalog.md) covers scheduling.
Consult the model-history knowledge base when detailed PR evidence is needed.
Source checks and historical captures are not fresh GPU validation.

## Choose the evidence

| Mode | Evidence and limits |
|---|---|
| Existing trace | All four frameworks; SGLang Omni Python roots are also recognized. Use Chrome JSON or gzip with GPU events. A generic trace may need `--framework` explicitly. |
| Single live capture | Use a shared server/client output directory and a supported HTTP profiler. Save actual launch arguments and package revisions. |
| Mapping + formal | Eager/graph-off trace supplies call-site context; warmed graph trace supplies timing. Match signatures, shapes and stage before transferring attribution. Never transfer eager timing to the formal run. |

For a diffusion workload, record whether it uses the framework's native backend
or a Diffusers fallback. A fallback trace can be analyzed, but does not establish
native-kernel performance or dispatch.

## Read a trace

Commands below are relative to this skill directory.

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework sglang --input /path/to/TP-0-DECODE.trace.json.gz

python3 scripts/analyze_llm_torch_profile.py \
  --framework vllm \
  --mapping-input /path/to/eager-mapping \
  --formal-input /path/to/warmed-graph
```

For a capture directory the analyzer selects a file with timed GPU kernels per
stage, preferring TP0 and the zero replica. When several native timestamped
SGLang runs share a directory, it selects the latest run before comparing ranks.
Explicit offline files accept a Chrome event array or an object containing
`traceEvents`, in plain JSON or gzip. For a CPU-only file, including a mapping
input, the CLI reports that it found no timed GPU compute kernels and renders
the available tables. Live capture waits for GPU work because a CPU frontend
export can finish before the worker export.

Directory lookup honors `--pid-substring` while selecting the GPU trace for
each stage. For example, `--pid-substring "[TP01-EP00]"` selects an actual
matching GPU process in a merged capture even when the directory also holds
native worker files with numeric PIDs. Each stage prefers a usable original
worker and can fall back to its own merged export. Compare the same rank in
both mapping and formal traces. [SGLang ProfileMerger](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/utils/profile_merger.py).

Kineto traces containing SGLang's `sglang.vlm.*` user ranges can identify the
framework even without Python stacks or an accompanying server-args file.
On B300 Qwen4-35B-A3B-FP8 eager traces, distinguish HC combine, grouped Gemma
norm, MoE router, GDN and paged attention in the kernel table. The grouped
norm also occurs inside PLE. See the [Qwen4 layer boundaries](../llm-pipeline-analysis/SKILL.md#layer-type-classification).

To check whether a small fusion actually ran, pass `--min-fusion-share-pct 0`.
The default fusion table shows rows with at least 1% of stage kernel time.
The [Qwen4 packed PLE prefill example](examples/qwen4-ple/README.md) includes
replayable GPU excerpts from both H200 stages for each setting, and the exact
launch required for a match.

For rank skew or collective waits, analyze each worker file separately. For an
SGLang merged file, pass its path explicitly with e.g. `--pid-substring '[TP01-EP00]'`.
Use the full label visible on that worker's GPU PID. The filter applies to the
kernel, overlap and fusion tables, including both inputs of a mapping/formal pair.
On a merged trace the host frames, launch IDs and stage windows are scoped to
the selected worker. Keep the original capture; a GPU-only or compact export is
for sharing, not replacement evidence. Use
[torch-profiler-layer-track](../torch-profiler-layer-track/SKILL.md) for verified
L0/L1 guides and synthetic display lanes, or
[llm-pipeline-analysis](../llm-pipeline-analysis/SKILL.md) for layer intervals.

The vLLM Docker host runner writes logs, traces and the post-capture response
probe to `--run-dir` on the launching host. Each probe must return nonempty text
for the command to succeed. The saved JSON records request errors, sample text
and wall-clock latency. Verify output token IDs or task answers separately
before using a serving configuration in a correctness comparison.

## Capture against a running server

Current SGLang Python and Rust servers require an admin bearer for
`/start_profile` and `/stop_profile`. Configure the server with
`--admin-api-key`. A missing server admin key returns 403. A missing or
incorrect bearer on a configured server returns 401. On a warmed service, set
`SGLANG_ADMIN_API_KEY` in the client environment and start a bounded v1 window:

```bash
curl --fail-with-body -X POST http://127.0.0.1:30000/start_profile \
  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"output_dir":"/shared/profiles/run-001","profile_id":"run-001","activities":["CPU","GPU"],"num_steps":5}'
```

Use a fresh output directory. Drive the intended workload while the window is
armed, using the serving API key for inference when configured. For staged v1
capture set `profile_by_stage:true` and supply both phases. Inspect the emitted
rank traces with `--framework sglang --input /shared/profiles/run-001`.
If decode never starts under attention DP, check [per-rank readiness](../../docs/upstream-source-contracts.md#before-starting-a-profiler) and `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS` on the non-v2 path.
The native `python -m sglang.profiler` also reads `SGLANG_ADMIN_API_KEY` for
its start request; its separate `/server_info` request has no bearer.

The bundled live helper works with servers accepting unauthenticated control.
For `--profile-workload both` it drives separate prefill and decode rounds,
using nominal input/output lengths 4090/1 and 1/2048, 10 warmup steps and 5
requested capture steps. Use `prefill`, `decode` or `legacy` for a single
workload or explicit probe. Record actual token counts, batch size, graph
dimensions and KV length. Override the defaults to match the measured workload.

The helper targets SGLang profiler v1. Declare `--sglang-profile-v2` for a
remote v2 server, since `/server_info` omits the environment setting. Native
v2 needs `profile_by_stage:true` and `num_steps`; omit `start_step`,
`merge_profiles` and manual stop.
The helper puts its label in `profile_id`, so merging can discover rank files.
SGLang can emit stage-specific traces; its scheduler stop counter may require
a final forward to close the window. The helper's SGLang workload adds a guard
request/step. Check actual trace counts instead of assuming identical windows
across frameworks.

For other frameworks add `--no-profile-by-stage`. Their HTTP windows and
iteration controls differ:

- **vLLM:** launch with
  `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/shared/profiles/run-001","max_iterations":5,"ignore_frontend":true}'`.
  Current start accepts per-session `profile_prefix`, `max_iterations`,
  `delay_iterations` and `profiler_kwargs`. The helper checks `/openapi.json`
  and sends a stage-qualified prefix and `--num-steps` as `max_iterations`
  only when advertised. Older/OpenAPI-disabled servers retain bodyless control
  and launch-configured limits. Output directory and optional profiler warmup
  remain launch settings for this helper; probe steps do not override a
  warmup/wait/active schedule or guarantee a pure decode window.
  `torch_profiler_with_stack` defaults true in the inspected source. Frontend
  traces are CPU-only and can share the session prefix with workers. Multiple
  API processes sharing an engine disable native frontend profiling. Select
  worker files by rank for GPU analysis.
  `active_iterations` only takes effect with a warmup/wait schedule; use
  `max_iterations` to bound workers. The host option is `--profiler-max-iterations`
  (`--profiler-active-iterations` remains an alias). Two capture rounds require
  [vLLM #57460](https://github.com/vllm-project/vllm/pull/57460), merged
  2026-09-21; older images need separate launches for prefill and decode.
  Keep CPU in `torch_profiler_activities` for source attribution and step
  annotations; CUDA-only activities omit both Python stacks and annotations.
- **TensorRT-LLM:** check the [server's profiling controls](../../docs/upstream-source-contracts.md#before-starting-a-profiler).
  This helper posts unsigned requests with `output_dir` and CPU/GPU activities.
  On the December 26 server, choose a shared location under the server's
  `TLLM_TORCH_PROFILER_DIR`. If runtime control requires signing, capture with
  the server's supported client and pass the resulting file to `--input`.
  Runtime captures [accept stack, shape and memory options](https://github.com/NVIDIA/TensorRT-LLM/blob/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f/tensorrt_llm/serve/openai_server.py#L4380-L4393).
  The helper leaves these at server defaults. Look for the new profile ID
  and rank in each JSON filename and check that the trace contains GPU events.
- **TokenSpeed:** the helper sends `output_dir`, CPU/GPU activities,
  `with_stack=true`, `record_shapes=false`, and a stage-qualified `profile_id`.
  Current servers expose start/stop; verify the deployed image. Proton's
  native Hatchet artifacts are not Torch Chrome traces. Current `serve` uses
  SMG plus a headless Rust-hosted engine; the old Python control sidecar was
  removed. Resolve the actual gateway/control URL and validate forwarding on
  the installed pinned wheels. Do not assume serving port + 1.
  `EXPERT_LOAD` writes `.expert-load.pt`, not Chrome traces.
  `TOKENSPEED_CUPTI_GRAPH_WARMUP=1` can leave zero GPU events in later captures.
  Current Torch capture requires process-global `profile_all_threads` support
  for Rust-owned forward threads. On supported host builds, the torch trace
  includes `host` and `scheduler` spans aligned to Kineto time. Their duration
  measures host work. A failed span merge preserves the original torch trace.
  AMD capture needs
  `HSA_TOOLS_DISABLE_REGISTER=0`; Proton cannot combine with GPU/CUDA_PROFILER,
  and expert-load recording refuses online EPLB. See the source contracts.

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --framework trtllm --url http://127.0.0.1:8000 \
  --output-dir /shared/profiles/run-002 \
  --no-profile-by-stage --profile-workload both
```

A server-side directory must be mounted here or copied back for analysis.
The helper rejects a capture with no new artifact, recognizes overwritten
filenames, and copies fresh remote traces into a capture-specific subdirectory
without moving the server's originals. Preserve that returned directory rather
than analyzing every historical run under a shared root. Concurrent profiling
sessions still need separate output directories.

Native alternatives include SGLang graph-capture traces under
`graph_capture_profile/`, `MEM` snapshots, and `CUDA_PROFILER` with nsys;
vLLM CUDA/NVTX and Proton Chrome export (the old `capture_torch_profiler`
option is deprecated and has no effect);
TRT-LLM `TLLM_PROFILE_START_STOP`/`TLLM_TORCH_PROFILE_TRACE`; and TokenSpeed
VizTracer/Proton plus `tokenspeed merge-traces`. Graph-capture and VizTracer
artifacts are excluded from default runtime-trace discovery. Pass a file
explicitly when intentionally studying one of these artifacts. Native Hatchet,
MEM and expert-load outputs require their own readers.

## Interpret before optimizing

1. Confirm nonzero GPU events, a complete warmed forward, actual dispatch and
   target/draft separation (`step[VERIFY ...]` versus `step[DRAFT ...]` in
   SGLang). vLLM annotations carry the counts of context and generation
   requests. A step with positive counts for both is mixed. The analyzer
   uses the annotation linked to a kernel or covering its timestamp, then the
   workload label when stage evidence is missing. Running a decode workload
   can include request prefill. BS=1 need not mean kernel M=1 during speculation.
2. Read all relevant GPU streams. A CPU `cudaGraphLaunch` span is host time;
   missing lanes or dropped CUPTI records can look like GPU idle time.
   With PyTorch `graph_lanes="all"`, `tid` and `args.stream` are display
   lanes. Use `args.original_stream` for cross-stream overlap, including
   hardware stream zero. [PyTorch graph trace export](https://github.com/pytorch/pytorch/blob/5956ee9f0ec33c6a7b63afe13d213437df0444c4/torch/profiler/_chrome_trace_export.py#L378-L403).
3. Separate sum of kernel durations, union of GPU busy intervals, and end-to-end
   wall time. Overlapping kernels can sum to more than wall time. A table's
   duration share is not removable latency or an additive speedup estimate.
4. Identify the producer/consumer join and exposed tail. PDL consumers may
   include dependency wait in kernel duration. Compare PDL on/off with the same
   warp configuration before attributing a bimodal duration to arithmetic.
5. Consult source dispatch before proposing fusion. Existing routed-expert
   activation/quant does not establish shared-expert coverage. Match rounding,
   clamp, scale/layout, padding and graph reuse contracts. Check a quantization
   oracle against an independent formula: a kernel and its reference can share
   the same scale-floor error.
6. Follow state ownership across fused boundaries: cached normalized rows,
   quantized values/scales and next coefficients can become invalid after a
   residual rewrite or row selection. V4.1 Engram/late-layer selection are
   concrete examples; fewer launches do not prove equivalent semantics.
7. Time changes without profiling; run kernel correctness and actual-model
   accuracy on the candidate path. NCU replay/resource metrics help explain a
   kernel but can perturb or serialize the multi-stream behavior being studied.

For source mapping, prefer model/layer frames over dispatch/runtime wrappers.
Retain unknown locations as unknown. Kernel names and eager similarities are
hints; inspect the concrete producer, consumer and backend. The script's three
tables are observations and candidates, not proof that an optimization is safe
or already active in a different framework.

Capture labels must be filename components: the helper rejects path separators
and NUL before contacting the server. Live capture requires positive `num_steps`.
SGLang v1/v2 default to stacks on and shapes off; request shapes explicitly when
needed. Verify emitted phases and filenames against the deployed server.

## References and output

Load only relevant references:

- [source-map.md](references/source-map.md): immutable profiler and worker paths.
- [heuristics.md](references/heuristics.md): attribution and overlap labels,
  dispatch, numerical contracts, validation and their limitations.
- [vllm-torch-compile-fusions.md](references/vllm-torch-compile-fusions.md):
  current pass registration, platform gates and source patterns.
- [fuse-overlap-catalog.md](references/fuse-overlap-catalog.md) and
  [overlap-catalog.md](references/overlap-catalog.md): historical precedents;
  recheck a PR's current state and target revision before borrowing code.
  The overlap catalog also covers GPU idle gaps, scheduler overlap, phase
  graphs, metadata glue graphs, replay streams, PDL and collective dispatch.

Return the trace/report path, framework and available model/server arguments;
the kernel, overlap-opportunity and fusion-pattern tables; the main exposed
bottleneck; attribution confidence and whether mapping/formal traces were used.
For a new capture also state which phases/ranks contain GPU events. Do not
claim a speedup or accuracy equivalence without the corresponding experiment.
