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

Inkling, Unlimited OCR, Kimi K3, and DeepSeek V4 are intentionally excluded
from the cross-framework cookbook in this refresh because their current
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
