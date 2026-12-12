# SGLang Model Day-0 Contract

## Contents

- [Required Bundle](#required-bundle)
- [Capability Taxonomy](#capability-taxonomy)
- [Evidence Classes](#evidence-classes)
- [Seven Gates](#seven-gates)
- [Qwen4-35B-A3B release gates](#qwen4-35b-a3b-release-gates)
- [Container artifacts](#container-artifacts)
- [MiniCPM-V 4.5 release and repair](#minicpm-v-45-release-and-repair)
- [Qwen3-VL-Reranker-2B](#qwen3-vl-reranker-2b)
- [PR DAG Rules](#pr-dag-rules)
- [Risk-Pair Selection](#risk-pair-selection)
- [Completion Rules](#completion-rules)

## Required Bundle

A Day-0 program owns eight files:

| File | Purpose |
|---|---|
| `scope-contract.md` | Lock the release target, required lanes, exclusions, and definitions of success. |
| `architecture-gap-map.md` | Map model contracts to existing SGLang paths, missing work, fallbacks, and evidence classes. |
| `pr-dag.md` | Divide implementation into reviewable PRs with dependencies and merge gates. |
| `validation-matrix.md` | Define baseline lanes and selected high-risk feature intersections. |
| `release-lock.md` | Pin source, weights, processors, dependencies, images, and documentation revisions. |
| `pr-body.md` | Present public motivation, implementation, validation, limitations, and evidence. |
| `follow-up-ledger.md` | Separate later fixes, performance work, platform extensions, experiments, and reverts. |
| `sanitization-report.md` | Record public-evidence checks and an uncommitted denylist scan. |

Keep commands and results beside the active model-support work. Do not store
secrets or private artifact identifiers in the public bundle.

## Capability Taxonomy

### Source and configuration

Own a PR-DAG node for model override declarations in
`python/sglang/srt/arg_groups/model_overrides/<family>.py`; each field has one
family owner (#37087). Field declarations live in `arg_groups/fields/*.py`
(#38047), while resolved runtime configuration remains flat.

- architecture and `model_type` detection;
- configuration defaults, nested sub-configs, and remote-code requirements;
- model/tokenizer/processor revisions and generation configuration;
- base, instruct, multimodal, and draft checkpoint variants.

### Loading and quantization

- weight names, stacked projections, expert mapping, PP filtering, and tied
  weights;
- native checkpoint dtype and quantization metadata;
- post-load transforms, scale layouts, padding, and architecture-gated
  backends;
- local, Hugging Face, object-store, and streaming loaders;
- target and speculative-draft paths independently.

### Model execution

Decoder residual/boundary wiring uses `python/sglang/srt/layers/layer_boundary/`
(#41555), including residual `ihc.py`, fusion adapters and `ffn_exit`. Include
it in graph/overlap/kernel ownership as well as model execution.

- embeddings, normalization, dense MLP, MoE routing/activation/experts, and LM
  head;
- attention types: full, MLA, sliding window, linear/recurrent, sparse/indexed,
  compressed, and mixtures;
- position encoding, attention residuals, shared experts, and auxiliary heads;
- eager reference path before specialized kernels.

### State and memory

- KV, recurrent, convolution, compression, draft, and multimodal state;
- item size, dtype, stride, alignment, padding slots, and logical ownership;
- prefix cache snapshots, restore, eviction, locking, and session release;
- graph padding, accepted-token commit/rollback, and pool capacity solve;
- L1/L2/L3 or external-cache transfer semantics.

### Protocol

- chat encoding and roles;
- reasoning sections and effort controls;
- tool definitions, calls, arguments, and termination;
- structured output and grammar interaction;
- streaming marker fragmentation and end-of-stream holdback;
- invalid input and HTTP error mapping.

### Speculative decoding

- draft model detection/loading and attention backend;
- target hidden-state contract;
- proposal, verify, sampling, and accepted-length accounting;
- target and draft state commit/rollback;
- graph capture, padding, remote storage, PD, cache, and parallel composition.

### Multimodal

- media parsing and input validation;
- reference-equivalent resize, color, normalization, patchification, and token
  expansion;
- encoder and projector tensor contracts;
- processor-to-scheduler and encoder-to-language feature transport;
- encoder DP, EPD, PD-prefill, caching, shape bucketing, and graph fallback.

### Parallelism and serving topology

- TP, DP attention, EP, expert load balancing, CP/DCP, and PP;
- unified, PD, and EPD roles;
- heterogeneous prefill/decode layouts;
- collectives, symmetric-memory assumptions, rank-idle behavior, and topology
  defaults;
- per-rank logical-to-physical state mapping.

### Graphs, overlap, and kernels

- eager fallback and `covered()` envelope;
- capture/replay buffer refresh and stable stream/event topology;
- alternative-stream tensor lifetime and joins;
- PDL/barrier generation and producer visibility;
- shape, dtype, architecture, alignment, and numerical contracts;
- microbenchmark, dispatcher, model, and end-to-end evidence.

### Platform and release

- NVIDIA, AMD, NPU, XPU, CPU, and architecture-specific dependencies;
- source branch or release tag, Python wheels, compiled extensions, and images;
- cookbook commands and verified markers;
- unit, kernel, model, accuracy, performance, and nightly CI;
- public issue/PR ownership and post-release response.

## Evidence Classes

Assign exactly one class to each item:

| Class | Definition | Public treatment |
|---|---|---|
| `day0-required` | Needed for a claimed load, correctness, protocol, topology, hardware, or release lane. | Must pass or narrow the Day-0 claim. |
| `post-day0-fix` | Repairs a previously claimed behavior after the release cut. | Link the affected original claim and reopen its gate. |
| `performance-only` | Improves an already correct supported path. | Keep outside the correctness spine; preserve benchmark scope. |
| `experiment-or-revert` | Open experiment, closed-unmerged work, reverted code, or unreachable path. | Retain as a negative lesson; never present as shipped. |

## Seven Gates

### 1. Source gate

Pin immutable model, configuration, tokenizer/processor, SGLang, dependency,
and image revisions. Record missing public artifacts as blockers.

In the bundle's Source Revisions table, use full Git commit IDs for
GitHub and Hugging Face repositories. The offline validator checks that
column for repository URLs, GitHub raw file downloads and GitHub Contents API URLs.
For model, weight, checkpoint, target, draft, tokenizer and processor rows it
also accepts a Hub `owner/name` or `owner/name@commit`. Use a full URL for a
single-name repository or a dataset. An inline commit must agree with the
revision column, and revision links must identify the same repository. A file link with a pinned commit must agree with the revision column. Check that each commit
exists in its repository and that the running server consumed it. Narrative
locks and package versions need their own verification. For a verified image row, supply the named manifest digest and record the platform selected by your runtime. See [container evidence](#container-artifacts).

A separate draft checkpoint has its own release cut. For example, the Muse
Spark Open cookbook selects the external DFlash2 draft. With a remote draft
path, SGLang resolves an omitted `--speculative-draft-model-revision` to
`main`. Record both `--revision` and `--speculative-draft-model-revision` in
the launch command, or use independently pinned local snapshots. Identify the
snapshot holding the weights if the draft is bundled with the target.
[Cookbook draft selection](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/docs/src/snippets/configs/meta-models/muse-spark.jsx#L66-L72),
[DFLASH launch flags](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/docs/src/snippets/configs/meta-models/muse-spark.jsx#L332-L346),
[draft revision default](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/arg_groups/speculative_hook.py#L131-L141)
and [draft config resolution](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/arg_groups/speculative_hook.py#L1058-L1065).

The public target metadata at `a604fa753b67` declares
`MuseSparkForConditionalGeneration`. The draft at `46c90f412549` declares
`DFlash2DraftModel`, an eight-token block and target layer IDs 1, 16, 30, 44
and 59. Record these bindings with the paired snapshots. Use the target-only
lane and an actual draft/verify lane to check acceptance and token agreement
before making a quality claim.
[Target metadata](https://huggingface.co/api/models/meta-models/Muse-Spark-Open-816B-A42B/revision/a604fa753b672b5dca3304d8648cf756120e29db),
[draft configuration](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2/blob/46c90f412549c472941a68382d91a99e5e6372a0/config.json#L2-L25)
and [SGLang context feature selection](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/dflash.py#L1263-L1282).

#### Same shapes, different protocol

On 2026-12-12 the following public snapshots both specified 48 layers,
hidden size 2048, 128 experts and top-8 routing. Loading one release's
tokenizer with the other release's weights can still change the prompt.

| Checkpoint and source | max_position_embeddings | Template references `enable_thinking` | Temperature / top_p in generation_config.json |
| --- | ---: | --- | --- |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) | 40960 | yes | 0.6 / 0.95 |
| [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe) | 262144 | no | 0.7 / 0.8 |

Reproduce the metadata comparison without fetching weights. Hash the decoded
template's UTF-8 bytes, preserving whitespace. The SHA-256 prefixes are
`a55ee1b16601` and `64f85b198065`, respectively. Store the full digests in
the bundle. The values in the table are repository settings. Effective
request defaults and a supported context length need separate checks.

```python
import hashlib
import json
from urllib.request import urlopen

for name, sha in [
    ("Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"),
    ("Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"),
]:
    files = {}
    for key in ("config", "tokenizer_config", "generation_config"):
        url = f"https://huggingface.co/Qwen/{name}/resolve/{sha}/{key}.json"
        with urlopen(url, timeout=30) as response:
            files[key] = json.load(response)
    template = files["tokenizer_config"]["chat_template"]
    generation = files["generation_config"]
    print(name, files["config"]["max_position_embeddings"],
          "enable_thinking" in template, generation["temperature"], generation["top_p"],
          hashlib.sha256(template.encode("utf-8")).hexdigest())
```

In SGLang's [text tokenizer initialization](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/managers/tokenizer_manager.py#L882-L892)
and [processor wrapper](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/managers/tokenizer_manager.py#L5533-L5542),
the serving tokenizer path is passed with the model revision. If you need a
separate tokenizer snapshot, verify the resolved files at runtime. Record
any template override, render a fixed conversation through the chosen
template, and compare the resulting input IDs with the reference before
interpreting a generation mismatch. A passing lock check alone cannot
establish that the server used those files.

### 2. Load gate

Validate architecture detection, weight mapping, quantization post-processing,
memory allocation, and the advertised task on the eager fallback. Use short
generation for a generator or a scored query/document pair for a reranker.

#### Mistral Large 4 native checkpoint layout

Record the file inventory at the release revision before staging a partial download. SGLang chooses a configuration parser and a weight loader separately. On Large 4, a Transformers `config.json` can coexist with Mistral-native weights. The FP8 and NVFP4 releases both take the native path.

| Checkpoint | Released files that determine the loader | Quantization entry in `params.json` |
|---|---|---|
| [FP8](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/6c0166e17ab8a3d504ff1553804abec9fb0993dc) | 54 consolidated weight shards, `params.json` and a Transformers config | `quantization` records block FP8 weights |
| [NVFP4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/tree/b8897f6fc5e86fadd6ebd0bddf08fe99591790db) | 32 consolidated weight shards and `params.json`; the release omits `config.json` | `quantization_config` maps individual layers under ModelOpt mixed precision |

For conversion or mirroring, retain the original names and repeat the dispatch check on the directory the server opens. Adding an HF-named weight file beside consolidated shards can change the selected loader. To check the pinned Hub inventory without loading weights:

```python
from huggingface_hub import HfApi

repo = "mistralai/Mistral-Large-4-1T-A52B-NVFP4"
revision = "b8897f6fc5e86fadd6ebd0bddf08fe99591790db"
files = {item.rfilename for item in HfApi().model_info(repo, revision=revision).siblings}
print("params.json" in files, "config.json" in files)
for prefix in ("consolidated", "model"):
    print(prefix, sum("/" not in f and f.startswith(prefix) and f.endswith(".safetensors") for f in files))
```

For the state gate, both released `kv_sharing.source_layers_str` maps assign layers 39, 43, …, 71 to provider 35. Compare the provider rows and generated output across a cold prompt, a prefix hit and a subsequent decode. For the bundled DSpark gate, record the target revision and confirm that the draft reads the configured activation layers 1, 18, 36, 54 and 71. Use an actual speculative request for acceptance and compare target-only output separately. [Parser dispatch](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/hf_transformers/config.py#L405-L414) · [Native weight-layout check](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/hf_transformers/mistral_utils.py#L685-L742) · [Bundled draft revision](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/arg_groups/speculative_hook.py#L879-L907) · [Reviewed runtime and cookbook evidence](../../../../model-pr-optimization-history/sglang/mistral-large-4/README.en.md).

### 3. Protocol gate

Validate the public API fields, invalid inputs and task-specific behavior.
For chat models, cover encoding, reasoning, tools, structured output,
streaming splits and stop conditions within the claimed scope.

### 4. State gate

Validate state sizes/layouts/dtypes, cache snapshot/restore/eviction, graph
padding, accepted-state commit/rollback, session release, and fallback parity.

### 5. Topology gate

Validate every required role and selected risk pair. Check rank-idle paths,
logical state ownership, collective symmetry, and heterogeneous transfer
layouts.

### 6. Quality/performance gate

Validate accuracy in band, memory capacity, representative latency/throughput,
and evidence that intended fast paths engage. Keep quality and performance
results bound to their exact revision, hardware, and workload.

### 7. Release gate

Lock public source, images, dependencies, cookbook, CI, limitations, support
owners, and the post-Day-0 ledger. Re-run the public-evidence and sanitization
checks on the final diff.

## Qwen4-35B-A3B release gates

Use the checkpoint's native config, tokenizer and media processor for this lane. The 35B BF16 and FP8 releases have a vision encoder, 40 decoder layers, PLE on layer 2 and ten sparse-attention layers. SGLang normalizes `qwen4_moe` to `qwen4_exp` and preserves `source_model_type` in the text config. Check the routed expert count and per-token top-k (256 and 8), vision config, and attention schedule after normalization. A plain `qwen4` dense config takes the same runtime architecture name. [BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json) · [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c/config.json) · [SGLang config conversion](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/configs/qwen4_exp.py#L204-L230).

| Boundary | Release check |
| --- | --- |
| Prompt tokens | Replay the vendor's documented user prompt containing the literal text `<think>`. Its 36 prompt IDs at high reasoning effort end in one control ID 248068. The user-typed spelling is ordinary BPE text. With effort off the assistant prefix ends in 248068, 248069. Retain and compare token IDs across the actual client and server path. |
| Generated output | Submit a plain answer, a typed tool argument, and a response ending in a partial tool block. Compare reasoning, visible content and parsed arguments independently in streaming and buffered mode. Include tool-result ordering and image placeholders when using the compatibility Jinja route. |
| Speculation | Start with the published base decode recipe for the chosen GPU and precision. Record NEXTN and external DFlash2 as separate lanes. The cookbook documents a hidden-state capture requirement for DFlash2 and a BF16 target KV cache for that draft. |
| Multimodal | Keep the structured media items until the native processor creates placeholders. Compare an actual image/text request with the text-only lane and with the published processor's media-token positions. |

[Vendor token oracle, examples and compatibility limits](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/README-tokenizer.md) · [Reasoning parser](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/parser/reasoning_parser.py#L630-L660) · [Tool handling](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/function_call/qwen4_detector.py) · [Serving recipes](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/docs/src/snippets/configs/Qwen/qwen4.jsx).

## Container artifacts

Resolve the exact image tag at the time of validation. Record the registry digest of the returned manifest or multi-platform index; for an index, also identify the selected OS/architecture and its child manifest. For example, the public `lmsysorg/sglang:qwen4` index inspected on 2026-12-08 had digest `sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`; the Linux/amd64 child was `sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f`. Keep the image ID from the machine that actually ran the test as separate evidence. A later tag lookup cannot establish which image an older run used.

```bash
docker buildx imagetools inspect lmsysorg/sglang:qwen4
```

The offline bundle validator checks the digest format in verified image rows. A fresh registry lookup and a digest match on the running workload establish provenance. [OCI descriptors](https://github.com/opencontainers/image-spec/blob/4feed4a6674e59d301b9294f187ac46acb2de99f/descriptor.md) · [Distribution manifest API](https://github.com/opencontainers/distribution-spec/blob/97274622c11112caa21efb8c52acca3c6b8fa7f1/spec.md#pulling-manifests).

## MiniCPM-V 4.5 release and repair

A checkpoint can load and generate text while both the image features and the
rendered prompt are wrong. Track those boundaries independently in
`validation-matrix.md`. This example uses the February mainline merge as its
source cut. An image or checkpoint release date needs its own release lock.

| Cut | What the diff establishes | Evidence to record |
|---|---|---|
| Initial model implementation, merged 2026-02-01 | `_SUPPORT_VERSION` selects `MiniCPMV4_5` for `(4, 5)`. The wrapper connects Idefics2 vision features through `Resampler4_5` to Qwen3. The diff changes one model file and includes no test or benchmark artifact. | Mark the implementation present. Leave image-feature parity, protocol parity and task accuracy open until the pinned release has evidence. |
| Correctness repair, merged 2026-12-07 | The resampler applies 2D positions to attention keys and uses normalized image features for values. A version-specific conversation template and the OpenAI serving caller also implement the thinking suffix. | Record the repair under `post-day0-fix`, pin its merge revision, and reopen the corresponding quality and protocol gates. |

**Initial implementation.** [SGLang #9610](https://github.com/sgl-project/sglang/pull/9610)
was opened 2025-08-25. The complete 434-line diff (+389/−5) added the
version-specific vision-to-language path, including
`return self.resampler(vision_embedding, tgt_sizes)`. The PR body describes
the intent to support 4.5. Architecture registration alone supplies no
model-level accuracy measurement.

**Repair.** [SGLang #55849](https://github.com/sgl-project/sglang/pull/55849)
was opened and merged 2026-12-07. The complete 345-line diff (+218/−10, six
files) changes `Resampler4_5.forward`, `match_minicpm` and
`_apply_conversation_template`, with separate model, parser and serving tests.
The same public request can traverse both corrected paths. Match them against
the checkpoint's [resampler](https://huggingface.co/openbmb/MiniCPM-V-4_5/blob/14a2004908140699317e2109e90573c1e6323c36/resampler.py)
and [tokenizer template](https://huggingface.co/openbmb/MiniCPM-V-4_5/blob/14a2004908140699317e2109e90573c1e6323c36/tokenizer_config.json).

- **Visual tokens.** Use differently sized patch grids in one batch and retain
  the mask, encoder features and resampler output. The upstream CPU test uses
  2×3 and 2×2 grids and checks attention operands against `k = x + pos_embed_2d`
  and `v = x`. Compare the resulting visual tokens with the pinned reference
  before attributing a task-level gap to the decoder. [Model test](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/unit/models/test_minicpmv_resampler.py)
- **Prompt IDs.** Exercise the Hub model ID and a renamed local checkpoint
  whose config says `model_type=minicpmv`, `version=4.5`. Check the rendered
  prefix and token IDs for explicit `enable_thinking=true`, `false` and omitted,
  with and without the Qwen3 reasoning parser. The omitted case follows the
  configured parser in SGLang. Save the exact prompt for a user-supplied
  system message and for no system message. [Template selection](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/python/sglang/srt/parser/conversation.py) · [Serving test](https://github.com/sgl-project/sglang/blob/ea9480eae519053b52b1182932544ef16e4d2a56/test/registered/unit/entrypoints/openai/test_serving_chat.py)

On a fresh release, run the same pinned multimodal task after both checks.
Record hardware, precision, prompts and model revision with its results.
The PRs and their unit-test definitions above are source evidence.

- Evidence: https://github.com/sgl-project/sglang/pull/9610 | state: merged | head: e88a1a4aaae7a6e74092c84fafd8b0cdb8266bd6 | limitation: model wiring at the February merge; no test artifact in its diff
- Evidence: https://github.com/sgl-project/sglang/pull/55849 | state: merged | head: 06e85dfb33aa12a453b4888ad39ff92808077bf8 | limitation: December repair and added unit coverage; no independent serving or benchmark rerun in this review

## Qwen3-VL-Reranker-2B

The checkpoint declares `Qwen3VLForConditionalGeneration`. Its public job
is to score query/document pairs through `/v1/rerank`. Pin the checkpoint,
tokenizer and the Jinja file passed to the SGLang generation server.
[Checkpoint config](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/4bd860ac4f15ad1897a214615cccc700f8f71818/config.json)
· [SGLang launch command](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/examples/runtime/qwen3_vl_reranker.py#L7-L16).

- **Prompt parity.** Render one pair with an explicit instruction in each
  claimed modality. The SGLang example template takes `query`, `document`
  and `instruct`. The checkpoint's named reranker template reads role-tagged
  `messages` and `add_generation_prompt`. Passing the latter directly to
  the former caller silently drops query and document content. Compare token
  IDs through the assistant prefix, including image/video placeholders.
  Inspect expanded media inputs separately. [Serving renderer](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/entrypoints/openai/serving_rerank.py#L232-L253)
  · [Checkpoint role template](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/4bd860ac4f15ad1897a214615cccc700f8f71818/additional_chat_templates/reranker.jinja).
- **Score parity.** The checkpoint projects the last hidden state using the
  difference of the `yes` and `no` LM-head rows and applies a sigmoid.
  In this snapshot their token IDs are 9693 and 2152. SGLang requests the
  first generated token's top 50 logprobs and computes
  `p(yes) / (p(yes) + p(no))`. If either label is missing, this can give
  0 or 1 even when the reference score is strictly between them. Keep both
  label logprobs with the score comparison. Check original document indices
  after sorting and `top_n` truncation. [Reference projection](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/4bd860ac4f15ad1897a214615cccc700f8f71818/scripts/qwen3_vl_reranker.py#L85-L109)
  · [Label IDs](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/4bd860ac4f15ad1897a214615cccc700f8f71818/1_LogitScore/config.json)
  · [Generation request](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/entrypoints/openai/serving_rerank.py#L525-L552)
  · [Scoring and ordering](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/entrypoints/openai/serving_rerank.py#L634-L708).

## PR DAG Rules

- Put reusable infrastructure before model wiring.
- Land eager correctness before optional fast paths.
- Isolate platform-specific dependencies and kernels where review permits.
- Give every fast path a fallback, envelope, dispatcher test, and model-level
  test.
- Keep documentation commands tied to the exact public source they install.
- Use an umbrella PR for integration visibility, not as a substitute for
  reviewable component boundaries.
- For a development-branch rebase, record each non-mechanical conflict,
  resolution, owner, and validation.
- Backfill missing commits and tests explicitly after merge; do not silently
  amend the historical Day-0 claim.

## Risk-Pair Selection

Add a pair when both features change at least one of:

- token count or padding;
- state layout, dtype, ownership, or lifetime;
- graph buffers, streams, events, or capture control flow;
- collective membership or allocation order;
- prefill/decode or encoder/language transfer;
- parser markers, stop conditions, or output fields.

Cover every required feature once, then prioritize pairs with shared state.
Document unsupported pairs with a fail-fast check and public limitation.

## Completion Rules

- Startup is evidence only for the load gate.
- A kernel microbenchmark is not model correctness or end-to-end performance.
- Equal allocation sizes do not prove equal logical addresses across ranks.
- A public recipe is unverified until its exact command and artifacts pass.
- An open PR is candidate evidence, not shipped support.
- A reverted/default-disabled path remains an experiment unless a reachable
  public dispatcher proves otherwise.
- A release is complete only when all eight files pass validation and every
  claimed lane closes all seven gates.
