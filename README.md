<div align="center">

# AI-Infra-Auto-Driven-SKILLS

**Benchmark LLM serving, read a GPU trace, or plan support for a new model with a coding agent.**

[Replay a trace](#replay-a-trace) · [Install](#install) · [Explore the 13 skills](#skills) · [Search model PR history](#model-pr-history)

</div>

**What does a skill produce?**

| Task | Input | What you can inspect |
| --- | --- | --- |
| Read a Torch Profiler trace | Eight single-GPU Qwen-Image-2.1-Turbo traces across BF16 and MXFP8 | A contributor found five false MoE matches on this dense model. Checking for MoE evidence removed all five while retaining the QK RMSNorm + RoPE match. [Trace findings and regression tests](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/pull/204) |
| Plan model support | A [worked example](docs/assets/sglang-model-day0-support-demo/scope-contract.md) for a fictional vision-language checkpoint with speculative decoding | The [validation matrix](docs/assets/sglang-model-day0-support-demo/validation-matrix.md) specifies what to check when draft tokens are rejected, how to test state transfer, and which results would pass. |

## Replay a trace

**Did Qwen4 execute the packed convolution during decode?** From the repository
root, inspect a [recorded H200 prefill](skills/llm-torch-profiler-analysis/examples/qwen4-ple/).
This reads a GPU-only excerpt locally. No model download or server is needed.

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
16 pairs. The trace establishes dispatch. Assess output differences and
unprofiled timing separately before recommending a rollout.

<details>
<summary>Choose a starting point for a different investigation</summary>

| Question | Start here | Evidence to keep |
| --- | --- | --- |
| Can I run this model on the proposed GPU? | [Native deployment recipes](skills/llm-serving-auto-benchmark/configs/cookbook-llm/README.md#native-sglang-cookbook) and [capacity planner](skills/llm-serving-capacity-planner/) | Source revision, exact hardware selector, launch environment, per-rank startup log and request lengths. |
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
| [`gpu-job-cost-estimate`](skills/gpu-job-cost-estimate/) | Estimate what a planned benchmark, profiling, or serving run would cost to rent on tracked cloud GPUs, once the GPU and run length are known. |
| [`llm-torch-profiler-analysis`](skills/llm-torch-profiler-analysis/) | Capture or read a torch profiler trace and get kernel, overlap-opportunity, and fusion-opportunity tables checked against a catalog of known SGLang/vLLM/TensorRT-LLM/TokenSpeed/FlashInfer optimizations. |
| [`llm-pipeline-analysis`](skills/llm-pipeline-analysis/) | Break a trace into forward passes, layers, and kernels with anchor boundaries and Perfetto ranges. |
| [`torch-profiler-layer-track`](skills/torch-profiler-layer-track/) | Add verified layer-number guides and compact GPU lanes to a trace for Perfetto navigation. |
| [`model-compute-simulation`](skills/model-compute-simulation/) | Estimate operator shapes, FLOPs, and MFU for a serving shape, or map kernels back to operators. |
| [`sglang-model-day0-support`](skills/model-optimization/sglang-model-day0-support/) | Turn a new model architecture into an SGLang Day-0 PR DAG, validation matrix, and release lock. |
| [`sglang-prod-incident-triage`](skills/sglang-prod-incident-triage/) | Turn queue growth, timeouts, wrong outputs, crashes, or stalls into a replay and the next debug step. |
| [`model-architecture-diagram`](skills/model-architecture-diagram/) | Return original public architecture diagrams for popular LLM, VLM, MoE, OCR, and diffusion families. |
| [`sglang-explainer-video`](skills/sglang-explainer-video/) | Turn an SGLang PR number or a technical article into a Chinese explainer video that fully explains its algorithms and code (length follows the material), with edge-tts narration, word-synced bilingual captions, a cover designed for each video, and ending links to the source and the cookbook, rendered with HyperFrames. |
| [`wechat-scroll-ocr`](skills/wechat-scroll-ocr/) | Export a named macOS WeChat group or reuse its local archive to create a Chinese technical PDF, monthly report, or annual review with repository guides and resource links. |
| [`discussion-daily-digest`](skills/discussion-daily-digest/) | Turn one day of discussion into a searchable, anonymous Chinese PDF that explains the questions, findings, corrections, and open issues and links to the public resources shared that day. |
| [`model-pr-history-knowledge`](model-pr-optimization-history/) | Look up a checkpoint's implementation history and read the reviewed upstream changes before planning an optimization. |
| [`x-infra-digest`](skills/x-infra-digest/) | Sweep the X timeline every two days for infra, agent and LLM posts, and turn them into one high-resolution long image per language, pushed to two Lark groups from your own account. |

## Model PR History

[`model-pr-optimization-history/`](model-pr-optimization-history/) is one
queryable knowledge base (installed as `model-pr-history-knowledge`) with
171 bilingual dossiers across [SGLang](model-pr-optimization-history/sglang/) (63),
[vLLM](model-pr-optimization-history/vllm/) (64), [TensorRT-LLM](model-pr-optimization-history/tensorrt_llm/) (24)
and [TokenSpeed](model-pr-optimization-history/tokenspeed/) (20). Each timeline names its checked commit,
matched implementation paths and PRs. New generated entries are explicitly marked as
source inventories pending manual diff review. Read it before
patching a model path or calling an optimization new.

```bash
cd model-pr-optimization-history
python3 scripts/query.py --list
python3 scripts/query.py --framework vllm "qwen3 fused qk norm"
```

Dossiers are regenerated from upstream git history with
`tools/rebuild_model_pr_history_from_git.py`; see
[`update_prompt.md`](update_prompt.md) for the full refresh procedure and
[`docs/upstream-source-contracts.md`](docs/upstream-source-contracts.md) for
the inspected source revisions.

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
