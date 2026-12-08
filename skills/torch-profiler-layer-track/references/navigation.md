# Layer navigation and evidence

## What to count

A model-specific anchor with verified per-layer cadence is necessary. Check the exact build's
call site; fused kernels may change names or remove earlier anchors. A kernel
can run once per attention/FFN half, once per request, or once per draft stage.
Those are not interchangeable with one occurrence per transformer layer.

The `_q_rope_store` symbol is from a private optimized build and is absent
from upstream SGLang `b1bbd74f` and vLLM `0c16eee3` at the 2026-10-05
audit. Upstream traces need an independently verified anchor. In that build
for DeepSeek-V4.1, `_q_rope_store` occurred
40 times per target verify and 800 times over 20 iterations. Draft used another
RoPE path. The main-model MoE finalize kernel with six routed experts gave a
second 800-event landmark; draft used three routed experts. These are evidence
from one build, not built-in detection rules. Ordinary-decode, older builds,
other tensor-parallel sizes, and fused successors must be rechecked.

Example after verifying those conditions in the supplied trace:

```bash
python3 scripts/add_layer_track.py \
  --trace /path/to/optimized.trace.json \
  --output /path/to/optimized.layers.trace.json \
  --anchor-regex '^_q_rope_store$' \
  --end-anchor-regex 'moe_finalize_all_reduce_kernel<4u, 5120u, 6u' \
  --num-layers 40 --anchor-offset 0 --passes 20 \
  --max-gpu-lanes 10 \
  --phase target-verify \
  --evidence 'Matching source confirms one Q-store per target layer; 800 Q stores and 800 main MoE finalizers; first anchor verified as L0; draft uses a distinct path.'
```

The finalizer regex is intentionally build-specific. Terminal validation
requires exactly one match between each pair of anchors. A mismatch must be
investigated, not bypassed by shortening the model layer count until it fits.
For a partial capture, locate the first complete pass and set the offset.
The report's `pass_index` is relative to the selected subset, not necessarily
an absolute scheduler iteration number.

## Interpreting the track

`L0` is the first transformer layer; `L20` is the twenty-first. A guide spans
`anchor(Li)` to `anchor(Li+1)`. It may contain later work from Li and work from
Li+1 that precedes its anchor. A single layer can submit to several streams;
an event geometrically underneath a label is not sufficient proof of ownership.
Use call sites and CPU/GPU correlation flows for exact attribution. CUDA Graph
replay can lack per-op CPU launches; a separately captured warmup trace may
help identify call sites, but its timings cannot replace steady-state timings.

Do not:

- Count every Top-K launch as a layer; one logical selection can launch several
  kernels, and some layers do no index selection at all.
- Count one entire repeated target/draft cluster as a layer.
- Interpret CPU `record_function` duration as GPU execution duration.
- Stretch the last layer to the next iteration's first anchor.
- Shift or crop original timestamps merely to make an image easier to label.

## Time units and import checks

Chrome JSON `ts` and `dur` are in **microseconds**, regardless of the optional
`displayTimeUnit` presentation setting. Perfetto SQL `ts` and `dur` are in
**nanoseconds**. The report's relative milliseconds subtract the minimum
finite original event timestamp. Compare this origin with `trace_bounds`
before assuming it is the exact UI zero.

Very large floating-point timestamps can introduce 1 ns overlaps when a guide
duration is subtracted in Python and converted to ns by Perfetto. The helper
rounds auxiliary endpoints to integer microseconds (at most 0.5 us adjustment),
keeping the guide on one flat track. Original events are untouched; the report
includes both anchor timestamps and the rounded guide endpoints.

Useful SQL after opening the annotated trace (also works with the official
Trace Processor Python API):

```sql
SELECT name, count(*) AS occurrences
FROM slice WHERE category = 'layer_guide'
GROUP BY name ORDER BY CAST(substr(name, 2) AS INT);

SELECT s.name, s.ts, s.dur, t.name AS track
FROM slice s JOIN track t ON t.id = s.track_id
WHERE s.category = 'layer_guide' ORDER BY s.ts;
```

Expect `num_layers * passes` slices; each layer appears `passes` times. Zero
last-layer duration is intentional without a terminal anchor. Without
compaction, compare the unchanged prefix and top-level metadata. With
compaction, reverse the recorded pid/tid changes and restore the report's
retired stream metadata to compare the original event array exactly.
For a CPU/GPU trace, check CPU event categories and flow events too. This helper
loads the JSON in memory; for multi-GB traces, use an existing Trace Processor
and a SQL debug track rather than exhausting local memory with a rewrite.

## Compact lanes and CUDA Graph streams

CUDA Graph replay can use many internal streams even when the model shares a
small stream pool. The compact helper partitions kernel/memcpy/memset intervals
into non-overlapping lanes, independently per GPU PID/device. The ten-lane
limit is a display constraint, not permission to serialize or hide activity.
If more than ten intervals overlap (including conservative ns import bounds),
the helper fails before writing output. It never changes `ts` or `dur` to fit.
Select a useful smaller time range or retain the original stream view in that
case; disclose any selection. Preserve concurrent work in the selected range.

One synthetic lane can contain work from several recorded streams, and one
recorded stream can span several synthetic lanes. Each activity group reports
`source_tracks` (distinct input TIDs), `original_streams` (including copies)
and `original_kernel_streams`. These counts refer to the selected PID/device.

`gpu_user_annotation` scopes retain their names/timing/provenance in a separate
auxiliary process. Expand `GPU scopes (original PID ...)` when needed; these
scope lanes do not represent additional kernel execution. CPU scopes are not
moved. Layer guides stay beside GPU activity and are not counted against the
ten activity lanes.

Check actual imported lanes, not just distinct JSON tids:

```sql
SELECT p.pid, th.tid, th.name, count(*) AS events,
       count(DISTINCT s.track_id) AS imported_tracks, max(s.depth) AS max_depth
FROM slice s
JOIN thread_track tt ON s.track_id = tt.id
JOIN thread th ON tt.utid = th.utid
JOIN process p ON th.upid = p.upid
WHERE s.category IN ('kernel', 'gpu_memcpy', 'gpu_memset')
GROUP BY p.pid, th.tid, th.name;
```

Every row should have one imported track and depth zero. For exact preservation,
remove the trailing `new_metadata_count` events, insert each
`retired_track_metadata` event at its `source_event_index` in ascending order,
then restore each relocated event's original pid/tid and remove its provenance.
Remove the `args` key too when `had_args` is false. The array must equal the
source array in order, and non-event top-level metadata must match. When using
the combined annotation command, first compare to the annotated intermediate;
its original-event prefix must equal the raw source. This checks preservation
without asserting that the generated lanes are real CUDA streams.

### PyTorch CUDA graph display lanes

PyTorch's Python exporter can place graphed work on named display lanes before
this tool reads it. With `graph_lanes="all"`, a moved kernel or copy carries its
display lane in both `tid` and `args.stream` and its recorded hardware stream in
`args.original_stream`. With `graph_lanes="none"`, `args.annotated_stream` can
name a requested lane while the recorded stream stays in `args.stream`. To
resolve stream identity, the report reads `original_stream`, then `stream`,
then the input TID for traces lacking stream metadata. The compaction
provenance records placement in the actual input file. [PyTorch exporter](https://github.com/pytorch/pytorch/blob/5956ee9f0ec33c6a7b63afe13d213437df0444c4/torch/profiler/_chrome_trace_export.py#L373-L404)

Kineto writes a CUDA `ac2g` endpoint at its activity's timestamp and uses the
CUPTI correlation ID as its flow ID. Compaction first tries to match that ID
at the endpoint timestamp, then inside an activity already running on the
same input track. Conflicting IDs and unresolved ties fail before writing a
trace. Older activities without correlation metadata can still match a unique
start or enclosing interval. Check imported arrows against
the recorded correlation on each end. Overlapping slices on a source display
track can cause Perfetto to attach a flow to another enclosing slice. [Kineto correlation ID](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/CuptiActivity.h#L65-L70) · [Kineto flow endpoint](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/output_json.cpp#L1025-L1046)

```sql
SELECT COUNT(*) AS checked, SUM(src.corr != dst.corr) AS mismatched
FROM flow
JOIN (SELECT id, EXTRACT_ARG(arg_set_id, 'args.correlation') AS corr
      FROM slice WHERE category IN ('cuda_runtime', 'cuda_driver')) src
  ON src.id = flow.slice_out
JOIN (SELECT id, EXTRACT_ARG(arg_set_id, 'args.correlation') AS corr
      FROM slice WHERE category IN ('kernel', 'gpu_memcpy', 'gpu_memset')) dst
  ON dst.id = flow.slice_in
WHERE src.corr IS NOT NULL AND dst.corr IS NOT NULL;
```

## Browser viewing and screenshots

The auxiliary track is stored in the trace itself. Manual **Open trace file**
is the simplest path. Pin the guide next to the selected GPU streams, then zoom
into one pass until labels are readable. Keep stream labels and the time axis
visible. Capture one overview and a tighter view when the requested layers
cannot fit legibly together. Capture the real viewer, not a recreated timeline.

If using `serve_local_trace.py`, open its loopback URL in the requested browser.
The page loads the public Perfetto UI and sends the bytes from its single local
`/trace` endpoint via `postMessage`. A PING/PONG handshake prevents lost messages
while the UI initializes. A “Local trace sent” status confirms transfer only;
verify the actual timeline has loaded. Keep the server running while viewing.
No OS accessibility permission changes or browser profile edits are needed.

For direct browser automation, use available authorized browser tools or an
isolated automation profile. Respect the user's choice of browser for the
final view. If the UI cannot be inspected, report that limitation instead of
claiming a screenshot was visually verified.

Official references:

- [Chrome JSON trace import](https://perfetto.dev/docs/getting-started/other-formats)
- [Embedding the Perfetto UI](https://perfetto.dev/docs/visualization/embedding-the-ui)
- [Embedding API reference](https://perfetto.dev/docs/visualization/embedding-api-reference)
- [Trace Processor Python API](https://perfetto.dev/docs/analysis/trace-processor-python)

## Source-verified anchor families (2026-10-05)

| Family | Candidate | Stride | Exceptions / evidence required |
|---|---|---|---|
| V4 | `mhc_pre_big_fuse` | 2 | L0 pre unfused, final post/head in epilogue; no extra pre anchor |
| V4.1 | explicit router or mHC boundary | 1 or 2 | target/draft separated; batch-range AR fusion changes symbols |
| K3 | `attn_res_fused` SGLang; `attn_res_fwd_online_v2_kernel` vLLM | 2 | one output aggregation/pass: extra=1; fallback has different symbols |
| GLM-5 Next | `mhc_pre_big_fuse` | 2 | KDA/DSA layers share mHC family |
| Hy4 | `_hy4_ihc_pre_stage2` / `_ihc_pre_stage2` | 2 | Triton fallback only; hpc wheel names need a trace |
| Qwen4-exp | verify HC read and layer start separately | verify per backend | A PLE layer adds its embedding before the attention read. Grouped norm can fuse with the preceding combine or occur inside PLE. The final mixer reads all streams once after the stack. [Model](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/qwen4_exp.py) |
| Add-norm / MLA-DSA | fused-add RMSNorm / AR fusion | 2 | first plain input norm and last fused norm shift phase; verify L0 |
| Nemotron-H | residual norm | 1 | one Mamba/MoE/attention block per layer |
| LongCat-Flash | residual boundary | 4 | two attentions, two dense MLPs, shortcut MoE branch |
| Gemma4 | `_gemma_qkv_rmsnorm_kernel` | 1 | SGLang CUDA dispatch only; vLLM may use unfused norms |

For the B300 SGLang Qwen4-35B-A3B-FP8 eager captures, one
`routingCustom::routingIndices(Block|Cluster)Kernel<` ran in every layer.
With stride one, its 40 occurrences per pass provide MoE navigation marks
inside the layers. The [pipeline tool](../../llm-pipeline-analysis/SKILL.md#layer-type-classification)
can derive attention/FFN boundaries from the same trace and checkpoint config.

Source call sites: [V4](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/models/deepseek_v4.py),
[K3](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/models/kimi_k3.py),
[stage boundaries](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/layers/layer_boundary/factories.py).
DSPARK/MTP have their own mHC/router kernels: extra-per-pass is not a
mechanism to discard an arbitrary interleaved draft pass. Select the phase
before counting. End-anchor validation spans the selected stride interval,
including skipped sublayer anchors.
