# Following a Qwen4 prefill convolution from PR to GPU trace

On a single H200, the released Qwen4-35B-A3B-FP8 checkpoint ran the packed per-layer embedding (PLE) short convolution once during a two-request prefill. SGLang launched a separate state-writeback kernel. Both launches disappeared with `SGLANG_ENABLE_QWEN4_PLE_FUSION=0`. The decode trace had neither launch under either setting. [Reviewed SGLang PR](https://github.com/sgl-project/sglang/pull/43032/files) · [Recorded kernel counts, timings and token IDs](h200/observations.json)

| Fusion setting | Native rank-0 step | Timed GPU kernels | Packed convolution | Packed state writeback |
| --- | --- | ---: | ---: | ---: |
| On | EXTEND, 2 requests, 30 tokens | 2,337 | 1 (3.104 µs) | 1 (8.352 µs) |
| Off | EXTEND, 2 requests, 30 tokens | 2,345 | 0 | 0 |
| On | DECODE, 2 requests | 1,230 | 0 | 0 |
| Off | DECODE, 2 requests | 1,294 | 0 | 0 |

The PR introduced a path for unequal-length requests. SGLang passes the packed token offsets and per-request state slots to the convolution, then applies SiLU separately. The model checks the forward mode, fusion switch, device and tensor metadata. On this checkpoint the two prompts occupied 5 and 25 tokens. The native step annotation confirmed both reached the same prefill. The enabled decode used `_qwen4_short_conv_state_kernel`, which is a different kernel. [Model dispatch at the measured revision](https://github.com/sgl-project/sglang/blob/3079fec2148f0d1c867066f50ec2b6f61c894a6a/python/sglang/srt/models/qwen4_exp.py#L1294-L1324) · [Kernel code](https://github.com/sgl-project/sglang/blob/3079fec2148f0d1c867066f50ec2b6f61c894a6a/python/sglang/kernels/ops/mamba/qwen4_short_conv.py)

## Replaying the profiler

Run `python check.py --replay` here with Python 3.10+ to check all four excerpts
offline. Expect one confirmed row for fusion-on EXTEND, three negative controls,
16/16 matching first tokens and 11/16 identical eight-token outputs. The verifier
checks the two launch counts, duration sums and number of timed kernels against
each saved record, then computes agreement from the paired responses. It cannot
verify the raw capture hashes without the original files. The excerpts support
a dispatch observation. The output differences preclude claiming full token
equivalence, and these launch durations alone cannot establish a speedup.


From this directory, run the following command for each of the four files under `h200/`. The new table row requires the exact GPU kernel name `_qwen4_varlen_conv_kernel`. A host frame mentioning the kernel, state writeback alone, or a generic SiLU kernel cannot trigger it. The default table threshold is 1% of stage kernel time. Use zero to inspect this small launch.

```bash
python ../../scripts/analyze_llm_torch_profile.py --framework sglang \
  --min-fusion-share-pct 0 --input h200/fusion-1-EXTEND.trace.json.gz
```

Each shared excerpt retains every timed GPU kernel event, its duration, launch stream and relative timestamp. The original CPU events were used for step-label validation. The four original file hashes are in the JSON alongside those labels. `check.py` verifies the new table row on both the original and the excerpt. GPU-only excerpts are suitable for dispatch replay. Use native traces with CPU events for Python call-site attribution.

## Correctness and timing

At the measured SGLang revision, all eight upstream CUDA short-convolution tests passed on the H200. They cover outputs against a grouped convolution reference, mutable state, chunking, empty/dummy slots, radix snapshot boundaries, dtypes and dispatch. [Upstream tests](https://github.com/sgl-project/sglang/blob/3079fec2148f0d1c867066f50ec2b6f61c894a6a/test/registered/kernels/ops/mamba/test_qwen4_short_conv.py)

We sent the same two tokenized prompts with greedy sampling and eight forced output tokens. There were seven unprofiled batches and one measured profiler batch per setting, after warmup. Pairing the same prompt and repeat number across settings gave **16/16 matching first tokens and 11/16 identical eight-token outputs**. For the capital-of-France prompt the full sequence matched in 3/8 pairs. Each setting independently produced two continuations, first diverging at generated token six. The integer-sequence prompt matched in 8/8 pairs. This experiment establishes the kernel dispatch and the observed first-token agreement on these two prompts. The cause of the later token variation was not isolated.

Median localhost wall times over the seven unprofiled batches were **610.227 ms on** and **610.704 ms off**. Times include HTTP, log-probability collection and decode. The global PLE switch also changes decoding. These two sequential server launches do not isolate a latency gain from the prefill convolution.

## Reproducing the capture

Measured on 2026-12-10 with one NVIDIA H200 (143,771 MiB), driver 595.71.05, CUDA runtime 13.0, PyTorch 2.14.1+cu130, Triton 3.8.0 and Python 3.12.16. The rx image tag was `lmsysorg/sglang:dev-cu13`. Check that the SGLang checkout is at `3079fec2148f0d1c867066f50ec2b6f61c894a6a` before comparing results. The model and tokenizer used the same pinned [checkpoint revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c).

```bash
export HF_HOME=/scratch/qwen-hf HF_MODULES_CACHE=/scratch/qwen-hf/modules
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c --local-dir /scratch/qwen4-fp8
git -C /sgl-workspace/sglang rev-parse HEAD
python /sgl-workspace/sglang/test/registered/kernels/ops/mamba/test_qwen4_short_conv.py
```

Start the server with one flag value at a time. Set a private `SGLANG_ADMIN_API_KEY` for the server and the capture process. The image compiles kernels during startup and first requests. Wait for the server to finish warmup.

```bash
export SGLANG_ENABLE_QWEN4_PLE_FUSION=1 OMP_NUM_THREADS=8
sglang serve --model-path /scratch/qwen4-fp8 --trust-remote-code \
  --host 127.0.0.1 --port 31233 --tp 1 --context-length 4096 \
  --max-total-tokens 8192 --max-running-requests 8 --mem-fraction-static 0.8 \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
  --mamba-ssm-dtype bfloat16 --admin-api-key "${SGLANG_ADMIN_API_KEY}"
```

In a second shell on the same machine, run `capture.py` in a fresh output directory. Stop the first server, restart with the switch set to 0, and capture again. `check.py` takes the parent of both capture directories and writes the four reusable GPU excerpts plus the measurements.

```bash
python capture.py --directory /scratch/qwen4-capture/fusion-1
# After restarting SGLang with SGLANG_ENABLE_QWEN4_PLE_FUSION=0
python capture.py --directory /scratch/qwen4-capture/fusion-0
python check.py /scratch/qwen4-capture ./my-h200-results
```
