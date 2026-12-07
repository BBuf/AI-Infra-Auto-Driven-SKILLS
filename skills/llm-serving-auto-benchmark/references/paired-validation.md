# Performance and accuracy after a kernel change

Use when comparing an optimization branch, combining PRs, replacing a kernel,
or producing a Pareto curve. A deployment search and a code-only A/B answer
different questions; keep them separate. See the
[source contracts](../../../docs/upstream-source-contracts.md) for current
framework/branch differences and the
[general analysis principles](../../llm-torch-profiler-analysis/references/heuristics.md#establish-dispatch-and-numerical-contracts)
for dispatch and numerical pitfalls.

## Freeze what is being compared

Record base/head SHAs and a clean source diff, image/dependency versions,
checkpoint/tokenizer revisions, GPU model/count, TP/EP/DP, cache policy, graph
settings, quantization and effective environment variables. Combining PRs means
build a separate integration branch/worktree, resolve overlaps, and record its
SHA; individual gains do not add. Check open/merged/closed status again at use.

For a code-only comparison hold deployment parallelism fixed. If comparing each
engine's best configuration, disclose different configurations for every point.
A c=1 EP1 point and c=32/64 EP4 points can form a best-configuration frontier,
but are not one fixed deployment. Preserve the original data for historical
curves; if only a screenshot remains, mark digitized points as approximate.
A new run on a different machine/date is a new experiment, not recovered JSON.

Freeze the same client version, endpoint, prompt IDs/content, lengths, sampling,
seed, request count, concurrency/arrival process and warmup policy. Save
per-request records as well as summaries, failures and truncations. Alternate
base/candidate order or repeat fresh starts where practical; report repeated
medians and spread. Very short `5 * concurrency` sweeps are exploratory:
startup/drain effects can flatter median TPOT and change throughput rankings.

## Speculation and metric definitions

A fixed **simulated acceptance length** isolates compute/scheduling cost, but
it is not actual speculative correctness. Save the simulation variable names,
values and effective worker environment. For GSM8K/AIME or any accuracy check,
remove simulation overrides and use real draft/verify acceptance. Do not reuse
a simulated-throughput service for accuracy without restarting and auditing it.

Read the actual acceptance counters. Some implementations report accepted draft
tokens plus the target's guaranteed correction/bonus token (“golden token”);
others report draft-only acceptance. A length of 5.5 need not mean 5.5 accepted
draft tokens. Record this convention, DSPARK block size and graph-padded target
M separately from request concurrency.

| Metric | Definition / caveat |
|---|---|
| Output throughput | Total generated output tokens / measured elapsed seconds, with the exact interval and success policy stated. |
| Per-GPU throughput | Above total / participating physical GPUs; do not divide again by TP or EP. |
| Interactivity | `1000 / median TPOT_ms` when using that convention; not the reciprocal of mean TPOT and not automatically server log throughput. |
| Iteration latency | With the same accounting interval, approximately emitted tokens per iteration / decode token rate. This is not per-token latency. |
| Acceptance length | State draft-only versus total committed tokens, real versus simulated, and aggregation method. |

For example, 1200 tok/s and 5.5 total tokens/iteration imply about 4.58 ms per
iteration, not per token. Server log windows, streaming TPOT and whole-request
benchmark throughput can legitimately differ. Label chart axes and legends
with metric definitions, workload, exact source revision and added PRs.

## Validate the code that actually ran

After timing, take a short representative trace or dispatch count for every
intended phase/backend. Match shape/output format, including padding, packed
expert IDs, VL routing bias and epsilon. A faster C++ router can remain unused
by the real model because of a fallback. In that case similar serving speed
or task scores validate the fallback, not the replacement kernel.

At the operator level, compare IDs/indices and integer metadata exactly where
required. For top-k, compare selected expert sets and dense-by-expert weights;
slot permutation is different from a changed set under ties. Include zero
batch, BF16 rounding/cancellation, masked rows and graph buffer reuse when the
diff affects them. Preserve clamp, scale rounding/layout, reduction order and
intermediate rounding contracts. Set numeric tolerances from the intended
operator contract before inspecting the candidate's errors.

At the model level, freeze dataset version, split, few-shot policy, prompt/chat
template, parser, max output tokens, concurrency and seed. Record the actual
held-out denominator (some GSM8K five-shot harnesses remove prompt examples).
Do not drop truncated or failed cases to improve a score. Compare matched
question IDs and prompt hashes; report base→candidate correct/incorrect
transitions and truncations. AIME 2024/2025/2026 are different datasets.

Task-score similarity is a regression observation, not proof of bitwise equality
or statistical non-inferiority. A small, nonsignificant difference cannot
establish equivalence; use a predeclared margin and enough data if that claim
is needed. Conversely, do not blame an unexecuted kernel for score fluctuation.
Keep operator correctness, dispatch coverage, task accuracy and unprofiled
performance as separate evidence in a PR description.

## MiniCPM5-1B on one B300, December 7, 2026

This example ties one set of frozen weights to four measurements. SGLang ran
`LlamaForCausalLM` in BF16 at TP1 with `trtllm_mha` attention, the FlashInfer
sampler, a 2,048-token context, and prefix caching and both CUDA graph paths
disabled. The installed SGLang build was `11249fb587ad`, with PyTorch
`2.14.1+cu130`, Transformers `5.19.0` and driver `595.112.07`.
[Checkpoint and tokenizer revision](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af) ·
[SGLang runtime revision](https://github.com/sgl-project/sglang/tree/11249fb587ad0d909e34990020a59767751e98da)

| Check | Input and observed result |
|---|---|
| Token agreement | Render “Write the integers from 1 to 20 in ascending order, separated by commas.” with the checkpoint chat template and thinking disabled. Send the same 30 token IDs to SGLang and Transformers eager attention. With greedy decoding and 16 forced output positions, all 16 IDs matched. On these selected tokens, the maximum absolute difference from the teacher-forced reference log-probabilities was 0.01262 and the mean was 0.00161. |
| Unprofiled request timing | Send the same request sequentially to the non-streaming `/generate` route with log-probabilities enabled. After 3 warmups, the 15 client wall times had a median of 353.97 ms and a nearest-rank p95 of 355.46 ms. The normalized row uses `measurement_kind: "smoke"` because this fixed prompt checks reproducibility. |
| Dispatch | Take a separate native profile with CPU and GPU activities, stage splitting and `num_steps=3`. The analyzer read 296 timed kernel events from the EXTEND file and 730 from DECODE at TP0. The prefill table contained 24 launches of the SM103 BF16 paged attention kernel. |
| Task accuracy | Use zero-shot chat, thinking disabled, greedy decoding and up to 512 new tokens on GSM8K `main/test` rows 0–15. The prompt requested a final number after `####`. Two of 16 answers matched with that rule, 14 omitted a parseable marked answer and four reached the length limit. A separate offline pass using lm-eval’s flexible numeric extraction matched 9/16 on the same outputs, including a truncated response whose last number matched the gold answer. Both counts include all 16 rows. |

To replay the serving configuration, use the pinned checkpoint directory for
both model and tokenizer. The measured launch included these options.

```bash
python3 -m sglang.launch_server --model-path "$checkpoint" \
  --host 127.0.0.1 --port 30217 --dtype bfloat16 --tp-size 1 \
  --context-length 2048 --max-running-requests 4 --mem-fraction-static 0.45 \
  --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph
```

In the token comparison, render with `add_generation_prompt=True` and
`enable_thinking=False`, then encode with `add_special_tokens=False`. Send
`input_ids` with `temperature=0`, `max_new_tokens=16`, `ignore_eos=true`,
`return_logprob=true` and `logprob_start_len=-1`. The independent reference
runs greedy generation, then a full causal forward on the prompt and first 15
chosen tokens, applying FP32 `log_softmax` to the BF16 model's output logits.
On the same configuration the repository readiness probe received three
nonempty replies, including an off-topic reply to the arithmetic prompt. The
token and task-score checks above evaluate different properties.

Record the dataset revision and output parser alongside the score. These 16
consecutive examples describe this short zero-shot run. The full lm-eval task
also specifies a different prompt and five examples.
[Dataset revision](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) ·
[GSM8K task and answer filters](https://github.com/EleutherAI/lm-evaluation-harness/blob/6d2abda4fd171e68a8789330c4149e37c1ca0bda/lm_eval/tasks/gsm8k/gsm8k.yaml)
