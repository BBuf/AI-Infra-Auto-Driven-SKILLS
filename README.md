<div align="center">

# AI-Infra-Auto-Driven-SKILLS

Tools I use with coding agents to benchmark inference, read GPU traces and bring new models to SGLang.

[Replay a trace](#replay-a-trace) · [Install](#install) · [Explore the 14 skills](#skills) · [Search model PR history](#model-pr-history)

</div>

A model can get faster in a benchmark just by changing the measurement window.
In [this two-request example](docs/upstream-source-contracts.md#two-throughput-numbers-in-one-sglang-run),
the same six tokens give **1.5 tokens/s** over the full run and **2.5 tokens/s**
during the busiest two seconds. The [result importer](skills/llm-serving-auto-benchmark/references/result-schema.md#import-a-raw-serving-client-result)
keeps both numbers and ranks runs by their full duration.

## Replay a trace

Which Qwen4 step actually ran the packed convolution? The repository includes
[four H200 trace excerpts](skills/llm-torch-profiler-analysis/examples/qwen4-ple/).
Run this from the checkout on any machine with Python 3.

```bash
P=skills/llm-torch-profiler-analysis
python3 "$P/scripts/analyze_llm_torch_profile.py" --framework sglang \
  --min-fusion-share-pct 0 --input "$P/examples/qwen4-ple/h200/fusion-1-EXTEND.trace.json.gz"
```

Look for **Qwen4 packed PLE prefill convolution**. Replace `EXTEND` with
`DECODE` and repeat, then try `fusion-0` for both stages. The packed
convolution and its state writeback each appear once in the enabled prefill
and zero times in the other three excerpts. The [paired responses](skills/llm-torch-profiler-analysis/examples/qwen4-ple/h200/observations.json)
agree on the first token in 16 of 16 pairs and on all eight tokens in 11 of
16 pairs. The five mismatches all start at token six on the shorter prompt.
Repetitions with fusion off also disagree, so these traces alone cannot
tell us what caused the change.

<details>
<summary>Choose a starting point for a different investigation</summary>

| Question | Start here | Evidence to keep |
| --- | --- | --- |
| Can I run this model on the proposed GPU? | [Native deployment recipes](skills/llm-serving-auto-benchmark/configs/cookbook-llm/README.md#native-sglang-cookbook) and [capacity planner](skills/llm-serving-capacity-planner/) | Source revision, exact hardware selector, launch environment, per-rank startup log and request lengths. |
| Why does a dense model show MoE kernels? | [Qwen-Image trace investigation](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/pull/204) | Check which kernels matched and whether the model has experts. |
| How do I test draft rejection on a new model? | [Example support plan](docs/assets/sglang-model-day0-support-demo/scope-contract.md) | [State checks](docs/assets/sglang-model-day0-support-demo/validation-matrix.md) for a fictional vision-language model. |
| Which layer accounts for a long interval? | [Layer analysis](skills/llm-pipeline-analysis/) and [Perfetto guides](skills/torch-profiler-layer-track/) | Original capture, anchor names, pass index, device and stream IDs. Synthetic lanes are for navigation. |
| Is this a deployment regression? | [Incident triage](skills/sglang-prod-incident-triage/) and [benchmark schema](skills/llm-serving-auto-benchmark/references/result-schema.md) | Compare the same traffic mix and replica labels. Preserve request counts, error rates and the measured window. |
| Which discussion claims can I publish? | [Period selection](skills/wechat-scroll-ocr/references/period-reports.md) and [daily evidence](skills/discussion-daily-digest/references/input.md) | Keep source records and identifiers private. Verify dates, linked claims and redaction before sharing a report. |

</details>

## Install

In Claude Code, run both commands.

```text
/plugin marketplace add BBuf/AI-Infra-Auto-Driven-SKILLS
/plugin install ai-infra-auto-driven-skills@ai-infra-auto-driven-skills
```

For a local checkout, preview the links first. Set `SKILL_DIR` to the directory
your client reads. The example uses Codex. For a manual Claude Code installation,
use `$HOME/.claude/skills`.

```bash
git clone https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS.git
cd AI-Infra-Auto-Driven-SKILLS
SKILL_DIR="${CODEX_HOME:-$HOME/.codex}/skills"
python3 tools/link_skills.py --dest "$SKILL_DIR"
python3 tools/link_skills.py --dest "$SKILL_DIR" --apply
```

Keep the checkout in place. A fast-forward update changes existing linked
skills immediately. Run the helper again for new skills. It reads names from
`SKILL.md`, including the nested Day-0 skill and `model-pr-history-knowledge`.
It leaves matching links intact and lists conflicts before writing. If a real
directory, file or different link already owns a name, compare it with the
checkout and preserve local changes before resolving the conflict.

## Skills

The playbooks cover SGLang, vLLM, TensorRT-LLM, and TokenSpeed. Per-model diffusion runs live in [the optimization flows](sglang-diffusion-optimization-flows/).

| Skill | Use it when |
| --- | --- |
| [`llm-serving-auto-benchmark`](skills/llm-serving-auto-benchmark/) | Find the best deployment command for one model across SGLang, vLLM, TensorRT-LLM, TokenSpeed under the same workload, GPUs, and SLA. |
| [`llm-serving-capacity-planner`](skills/llm-serving-capacity-planner/) | Explain startup memory, KV cache budget, request capacity, or OOM pressure from SGLang/vLLM logs. |
| [`llm-torch-profiler-analysis`](skills/llm-torch-profiler-analysis/) | Find expensive kernels in a PyTorch trace and check which operations might overlap or fuse. |
| [`llm-pipeline-analysis`](skills/llm-pipeline-analysis/) | Break a trace into forward passes, layers, and kernels with anchor boundaries and Perfetto ranges. |
| [`torch-profiler-layer-track`](skills/torch-profiler-layer-track/) | Add verified layer-number guides and compact GPU lanes to a trace for Perfetto navigation. |
| [`model-compute-simulation`](skills/model-compute-simulation/) | Estimate operator shapes, FLOPs, and MFU for a serving shape, or map kernels back to operators. |
| [`sglang-model-day0-support`](skills/model-optimization/sglang-model-day0-support/) | Plan the SGLang patches for a new model, pin the release inputs and choose tests for each patch. |
| [`sglang-prod-incident-triage`](skills/sglang-prod-incident-triage/) | Turn queue growth, timeouts, wrong outputs, crashes, or stalls into a replay and the next debug step. |
| [`model-architecture-diagram`](skills/model-architecture-diagram/) | Return original public architecture diagrams for popular LLM, VLM, MoE, OCR, and diffusion families. |
| [`sglang-explainer-video`](skills/sglang-explainer-video/) | Explain an SGLang PR or technical article in a Chinese video with bilingual subtitles and links to the code. |
| [`wechat-scroll-ocr`](skills/wechat-scroll-ocr/) | Export a named macOS WeChat group or reuse its local archive to create a Chinese technical PDF, monthly report, or annual review with repository guides and resource links. |
| [`discussion-daily-digest`](skills/discussion-daily-digest/) | Turn one day of discussion into a searchable, anonymous Chinese PDF that explains the questions, findings, corrections, and open issues and links to the public resources shared that day. |
| [`model-pr-history-knowledge`](model-pr-optimization-history/) | Look up a checkpoint's implementation history and read the reviewed upstream changes before planning an optimization. |
| [`x-infra-digest`](skills/x-infra-digest/) | Sweep the X timeline every two days for infra, agent and LLM posts, and turn them into one high-resolution long image per language, pushed to two Lark groups from your own account. |

## Model PR History

Search [171 bilingual model histories](model-pr-optimization-history/) by checkpoint or PR URL.
The December 26, 2026 snapshot covers [SGLang](model-pr-optimization-history/sglang/) (63),
[vLLM](model-pr-optimization-history/vllm/) (64), [TensorRT-LLM](model-pr-optimization-history/tensorrt_llm/) (24)
and [TokenSpeed](model-pr-optimization-history/tokenspeed/) (20).

For example, [PaddleOCR-VL](model-pr-optimization-history/vllm/paddleocr-vl/README.en.md)
used to capture 168 output rows for a 160-token budget across 14 images.
The review shows how rounding each image's share added 32 input patches.
To find the same note from the PR number, run the second command below.

```bash
cd model-pr-optimization-history
python3 scripts/query.py --list
python3 scripts/query.py --limit 1 https://github.com/vllm-project/vllm/pull/77158
python3 scripts/query.py --framework vllm "qwen3 fused qk norm"
```

The [refresh script](tools/rebuild_model_pr_history_from_git.py) lists files and patch
excerpts. Dated reviews describe what someone checked against the implementation.
See the [refresh procedure](update_prompt.md) and [source revisions](docs/upstream-source-contracts.md).

## Releases

The plugin manifests on `main` declare 0.14.0. They include local archive
reports and discussion digests. Use the checkout when you need the full
catalog above. The latest tagged release has its own snapshot.

**[v0.12.1](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/releases/tag/v0.12.1)** · [Release notes](release-notes/v0.12.1.md) · [Plugin manifest](.claude-plugin/plugin.json)

Previous releases: [v0.1.6](release-notes/v0.1.6.md), [v0.1.5](release-notes/v0.1.5.md), [v0.1.0](release-notes/v0.1.0.md).

## Evidence Rules

- Benchmark rows record model, framework commit, GPUs, workload, rate or
  concurrency, SLA status, both commands, and raw artifacts.
- Profiler reports keep prefill and decode separate and never reuse an older
  trace for a new capture.
- Performance claims are scoped to the exact model, hardware, precision,
  workload, and framework revisions; accuracy is checked on the real path.
- Historical PR evidence keeps its audit date; a source refresh is not a GPU
  rerun.

## Related Projects

- **[KDA-Pilot](https://github.com/BBuf/KDA-Pilot)** hosts standalone kernel
  loops, kernel knowledge, and NCU workflows.

## Star History

<div align="center">

[![Star History Chart](https://star-history.dera.page/svg?repos=BBuf/AI-Infra-Auto-Driven-SKILLS&type=Date)](https://star-history.dera.page/#BBuf/AI-Infra-Auto-Driven-SKILLS&Date)

</div>
