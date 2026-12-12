# Cookbook LLM Configs

These configs define a framework-neutral LLM serving cookbook model set and translate each model into a four-framework run plan for SGLang, vLLM, TensorRT-LLM, and TokenSpeed.

Scope:
- SGLang can preserve source-recipe `base_flags` and `search_space` where applicable; if a sequence limit is smaller than the default synthetic scenario, the config raises that limit so the shipped workload can run.
- vLLM uses framework-native `vllm serve` flags. The translation keeps the same model, tokenizer, dataset shape, GPU count, and high-impact batching/prefix-cache knobs; it does not copy SGLang-only parser or scheduler flags.
- TensorRT-LLM uses `trtllm-serve serve` with `backend: pytorch` fixed in `base_server_flags`. Backend choice is never searched.
- TokenSpeed uses `tokenspeed serve <model>` with framework-native TP, memory, max sequence, batching, chunked-prefill, and prefix-cache knobs. Treat these sections as first-pass candidates and validate them against the target `tokenspeed serve --help`.
- The two default random scenarios remain aligned pairs: `chat` uses `1000 -> 1000`, and `summarization` uses `8000 -> 1000`.
- A framework is enabled only when the recorded upstream head exposes the exact model/checkpoint and required launch flags. Otherwise its section is retained as `enabled: false` with `support_status: not_verified_at_recorded_head`; that status is not a claim that the framework can never support the model.

Historical recipe additions (original source and GPU evidence retained):

- `MiniMaxAI/MiniMax-M3-MXFP8`: the enabled SGLang recipe follows the verified single-node 8×B200 launch (`tp=8`, FA4 sparse attention, DeepGEMM MoE, 0.65 static-memory fraction). The 2026-08-23 source head is recorded below; the last GPU smoke for this recipe remains the earlier B200 run. vLLM lists the exact checkpoint, so its section is an enabled generic translation; TensorRT-LLM and TokenSpeed stay disabled because their recorded recipes use a different hardware or checkpoint contract.
- `Qwen/Qwen3.6-35B-A3B-FP8`: the enabled SGLang recipe follows its current B200 single-GPU cookbook entry at the same recorded head. The other recorded heads do not expose this exact FP8 checkpoint contract, so those sections stay disabled.
- `Qwen/Qwen3.8-27B-FP8`: the enabled SGLang section copies the public H200 single-GPU cookbook cell (`flashinfer`, FP8 KV, 0.85 static-memory fraction, 32768 prefill chunk). vLLM lists `Qwen/Qwen3.8-27B` through the existing `qwen3_5` loader, TensorRT-LLM has same-day Qwen3.8 wave-2 merges, and TokenSpeed now ships a trtllm-attention recipe, whose H200 dispatch was not verified; those sections stay disabled because this refresh did not GPU-verify a matching four-framework contract.

The original cross-framework survey excluded Inkling, Unlimited OCR, Kimi K3,
and DeepSeek V4 because their
endpoint, checkpoint, or four-framework comparison contracts are not uniform
enough for a defensible recipe. Kimi K3 is no longer an unmerged Day-0
branch: SGLang `v0.5.17` and vLLM `v0.27.0` both shipped it, but the 2.8T
hardware floor and TokenSpeed/TensorRT-LLM sidecar contracts still fail the
four-framework cookbook bar. Use `sglang-model-day0-support` and the official
SGLang/vLLM cookbooks instead of inventing a generic 8-GPU recipe.

Before a real run, capture the target framework `--help` output and validate the configs:

```bash
python skills/llm-serving-auto-benchmark/scripts/validate_cookbook_configs.py   skills/llm-serving-auto-benchmark/configs/cookbook-llm
```

With captured help files, add `--help-dir <artifact-help-dir>` to check the concrete flag names against that environment. This check only loads configs and renders candidate commands; it does not launch model servers.

## Native SGLang cookbook

Inspect the upstream command before allocating hardware. The reader resolves a Git
revision once and reads the committed native JSON files. The December 12 snapshot
has 155 checkpoint IDs and 961 deployment cells. SGLang marks 576 verified,
56 in progress and 329 unverified. This is six fewer cells than December 8
despite an unchanged checkpoint count. Count cells per hardware target with
`--summary` before comparing snapshots. A cell represents a deployment recipe.
Multiple cells can refer to the same model. These labels come from upstream
and provide no local accuracy or throughput measurements.
The JSON output retains the source model, device, GPU count, environment,
command, and exact cookbook link with its selectors.

```bash
REPO=/path/to/sglang
REV=c062b3f132ff57d21990a5b62f0f9f336ebe11a2
TOOLS=skills/llm-serving-auto-benchmark/scripts
python "$TOOLS/inspect_sglang_recipes.py" --sglang-repo "$REPO" --revision "$REV" --summary
python "$TOOLS/inspect_sglang_recipes.py" --sglang-repo "$REPO" --revision "$REV" --list-models
python "$TOOLS/inspect_sglang_recipes.py" --sglang-repo "$REPO" --revision "$REV" \
  --model Qwen/Qwen4-35B-A3B-FP8 --hw b300 --gpus 1 --selector strategy=mtp
```

Each result includes both `env` and `command`. A missing selection returns an
empty cell list. By default only upstream-verified cells appear. Use
`--status all` to inspect in-progress and unverified options such as Kimi K3.1
on B300. Some pages label a strategy in the URL and leave the native `mode`
field empty. Filter those with `--selector`. In the installed SGLang image,
`sglang serve OWNER/MODEL --dry-run` performs the corresponding selection for
the visible GPUs. Check the selected cell and environment again on that image.
[Native CLI selection](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/cli/interactive.py)

The following standalone YAML plans each select one published single-node cell.
Their input and output lengths, concurrency points and SLA targets belong to
this benchmark. The model's `source.cookbook_cell` records upstream verification.
For VLMs these plans exercise the text path. Match the hardware and image to
the cell and record the actual image digest before running.

| Checkpoint family | Shipped plans |
|---|---|
| Qwen4 | [Qwen4-35B-A3B](qwen4-35b-a3b-bf16.yaml) · [Qwen4-35B-A3B-FP8](qwen4-35b-a3b-fp8.yaml) · [Qwen4-35B-A3B-NVFP4](qwen4-35b-a3b-nvfp4.yaml) |
| Jais 3 | [Jais-3-7B](jais-3-7b.yaml) · [Jais-3-MoVA-36B-A4B](jais-3-mova-36b-a4b.yaml) |
| LFM3 | [LFM3-1.7B](lfm3-1.7b.yaml) · [LFM3-VL-2B](lfm3-vl-2b.yaml) |
| Ling 3.2 | [Ling-3.2-air](ling-3.2-air.yaml) · [Ling-3.2-flash](ling-3.2-flash.yaml) |
| Nemotron 3.5 | [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4](nvidia-nemotron-3.5-super-vl-120b-a12b-nvfp4.yaml) |
| MiniMax | [MiniMax-M3.1-Flash](minimax-m3.1-flash.yaml) |
| MiniCPM-V | [MiniCPM-V-4.7-1B](minicpm-v-4.7-1b.yaml) |
| DeepSeek | [DeepSeek-V4.1-Flash](deepseek-v4.1-flash.yaml) |
| Laguna | [Laguna-S-2.1](laguna-s-2.1.yaml) · [Laguna-XS-2.1](laguna-xs-2.1.yaml) |
| Beam | [Beam-1.0-501B-A23B-FP8](beam-1.0-501b-a23b-fp8.yaml) |
| Hy4 | [Hy4-flash-FP8](hy4-flash-fp8.yaml) · [Hy4-FP8](hy4-fp8.yaml) |
| GLM | [GLM-5.2-FP8](glm-5.2-fp8.yaml) |
| Step | [Step-5-Preview](step-5-preview.yaml) |
| Muse | [Muse-Glimmer-30B](muse-glimmer-30b.yaml) |
| Inkling | [Inkling-2-Mini](inkling-2-mini.yaml) · [Inkling-2-Small](inkling-2-small.yaml) |
| Granite | [granite-4.2-8b](granite-4.2-8b.yaml) |
| LongCat | [LongCat-2.0-FP8](longcat-2.0-fp8.yaml) |

Print the two commands separately. First run the tokenizer download from the
working directory used by the benchmark client. Then start the model server
with the printed launch command. Use `benchmark.tokenizer` as the client's
`--tokenizer` and, when present, `benchmark.served_model_name` as the request
model ID. For Qwen4, install `tiktoken`, `blobfile` and `xgrammar` in the
benchmark client's Python environment. Transformers loads the checkpoint's
Python tokenizer and chat encoding. All three Qwen4 plans use the root text
tokenizer. [Checkpoint tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c)

On one B300 the BF16 and FP8 plans also render TokenSpeed's published NVFP4
KV-cache/MTP commands. Stage the tokenizer directory on the server as well
as the client. TokenSpeed forwards the explicit engine tokenizer path to its
gateway. Its default port is 8000. SGLang uses port 30000 and leaves KV cache
dtype at the upstream default. Record the resolved KV formats alongside each
result. `source.required_image` identifies the SGLang setup. For TokenSpeed
use a build with Qwen4 and NVFP4 KV support.
[TokenSpeed recipe](https://github.com/lightseekorg/tokenspeed/blob/8573652c428e41d8c5c735fe502534092c20108c/docs/recipes/qwen4.md) · [Tokenizer forwarding](https://github.com/lightseekorg/tokenspeed/blob/8573652c428e41d8c5c735fe502534092c20108c/python/tokenspeed/cli/serve_smg.py#L424-L443)

Two plans also include a vLLM deployment on the same devices. Laguna-S-2.1
uses TP8 on eight H200s with the Poolside parsers. Step-5-Preview uses TP4 on
four B300s with three-token MTP and the dedicated vLLM Step-5 image. Both
plans pin the model and tokenizer revisions. The guide's explicit four-B300
TP layout is the basis for the Step-5 comparison.
[Laguna-S-2.1 recipe](https://github.com/vllm-project/recipes/blob/068d1ea14ddb63cd7ba1852702e1beef0ea74e13/models/poolside/Laguna-S-2.1.yaml) · [Step-5-Preview recipe](https://github.com/vllm-project/recipes/blob/068d1ea14ddb63cd7ba1852702e1beef0ea74e13/models/stepfun-ai/Step-5-Preview.yaml)

```bash
CFG=skills/llm-serving-auto-benchmark/configs/cookbook-llm/qwen4-35b-a3b-fp8.yaml
python "$TOOLS/validate_cookbook_configs.py" "$CFG" --print-tokenizer-commands
python "$TOOLS/validate_cookbook_configs.py" "$CFG" --print-commands
```

## Mistral Large 4

The [FP8 plan](mistral-large-4-fp8.yaml) uses eight B300 GPUs. Its baseline runs the target alone and its second candidate enables the bundled DSpark head. The [NVFP4 plan](mistral-large-4-nvfp4.yaml) uses four GB300 GPUs with DSpark enabled. The upstream low-latency command caps running requests at 64. The sweep also tries 32 as a local tuning candidate. Both plans use the shared chat and summarization scenarios. Interpret acceptance length alongside the workload, GPU count and checkpoint precision. The recorded SGLang release image and generated commands provide the baseline provenance. [FP8 commands](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json) · [NVFP4 commands](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json)

Run these commands in the benchmark client's working directory to populate the tokenizer paths in the two plans. When running one plan, download its tokenizer only. Set the client's `--tokenizer` to the directory in `benchmark.tokenizer`. The SGLang client loads its own tokenizer independently of the server's `--revision`. [Client tokenizer selection](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/benchmark/serving.py#L2178-L2195)

```bash
hf download mistralai/Mistral-Large-4-1T-A52B tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 6c0166e17ab8a3d504ff1553804abec9fb0993dc --local-dir ./tokenizers/mistral-large-4-fp8-6c0166e17ab8
hf download mistralai/Mistral-Large-4-1T-A52B-NVFP4 tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision b8897f6fc5e86fadd6ebd0bddf08fe99591790db --local-dir ./tokenizers/mistral-large-4-nvfp4-b8897f6fc5e8
```

## 2026-10-05 source refresh

The October inventory contained 51 configs. Nine added recipes copy frozen-head
SGLang cells: GLM-5.3-Flash (B200 FP8; source verification in progress), GLM-5.3 (B300 BF16,
non-speculative), Qwen3.8-Flash-Next (H200 FP8), Hy4-preview (B200 MXFP8),
Granite4.2 3B (H200), K2-Horizon 0.9B (H200, pinned model revision),
MiniCPM5 2B (H200), Ling3 Flash VL (H200 BF16; text-only workload), and
GigaChat3.5 (H100 FP8). Their other framework lanes remain explicitly
unverified until matching image/checkpoint/hardware contracts are checked.
GLM-5.3 FP8 recipes require speculation; the default addition uses the source's
non-speculative BF16 cell instead. New recipes pin all four source heads to
2026-10-05/04. Older files retain their original provenance.

vLLM block-size 16 is no longer forced: it precludes preferred MLA/DSA backends.
SGLang random-workload recipes no longer force LPM. The Qwen3.5 TP4 FP8 recipe
is explicitly B200 with current symmetric-memory, linear-attention and MoE
flags. FA3 is excluded from that Blackwell search. Ling3's context env is
rendered in its server command. Model-specific image requirements are recorded
in `source.required_image` for new recipes and in the runbook for older ones.
No GPU runs were performed for this refresh.

The GLM-5.3-Flash B200 template follows a published cell whose `verificationStatus` predicate overrides its `verified: true` boolean: the default selection is **in progress**, and other overlays can be unverified. Its enabled template exposes available source flags; it does not claim completed upstream or local GPU qualification.
