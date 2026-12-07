# Profiler source map

Use the immutable [source contracts](../../../docs/upstream-source-contracts.md)
for the inspected revisions, HTTP payloads, output naming and version limits.
Read the installed source before changing a deployment.

| Framework | Entry / worker / attribution source |
|---|---|
| SGLang | [profiler CLI](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/profiler.py); [benchmark client](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/benchmark/serving.py); [scheduler profiler](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/managers/scheduler_components/profiler_manager.py); [stage profiler](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/observability/profile_utils.py); [distributed merge](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/utils/profile_merger.py) |
| vLLM | [profiler config](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/config/profiler.py); [HTTP routes](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/entrypoints/serve/profile/api_router.py); [worker profiler](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/profiler/wrapper.py); [worker annotations](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/v1/worker/gpu_worker.py); [worker rank suffix](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/distributed/utils.py); [compile fusion registration](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/compilation/passes/pass_manager.py) |
| TensorRT-LLM | [request schema](https://github.com/NVIDIA/TensorRT-LLM/blob/1bcac92769bc061558e00264fd40630c7e80e44e/tensorrt_llm/serve/openai_protocol.py); [HTTP routes](https://github.com/NVIDIA/TensorRT-LLM/blob/1bcac92769bc061558e00264fd40630c7e80e44e/tensorrt_llm/serve/openai_server.py); [profile controller](https://github.com/NVIDIA/TensorRT-LLM/blob/1bcac92769bc061558e00264fd40630c7e80e44e/tensorrt_llm/_torch/pyexecutor/profiling.py) |
| TokenSpeed | [Rust control dispatch](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/tokenspeed-engine/crates/ts-control/src/calls.rs); [profile lifecycle](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/python/tokenspeed/runtime/engine/profiler.py) |

Read the [vLLM engine client](https://github.com/vllm-project/vllm/blob/8a2b2f0de14ca4c3f4c8d1ce71ef0493c8d4a3a1/vllm/v1/engine/async_llm.py) for frontend capture and session ownership, and the [TokenSpeed host span recorder](https://github.com/lightseekorg/tokenspeed/blob/7f1070fbed420011bb0acca656a5080ba7752cca/tokenspeed-engine/crates/ts-scheduler/src/profile.rs) for the host and scheduler categories in its Kineto export.

Kernel attribution follows the
[general dispatch principles](heuristics.md#establish-dispatch-and-numerical-contracts)
and source families in [the fusion catalog](fuse-overlap-catalog.md). Older `sgl_kernel`
Python frames remain useful evidence, but current bindings are under
`python/sglang/kernels/aot/python/sgl_kernel`; JIT and Triton implementations are
under `python/sglang/kernels/jit` and `python/sglang/kernels/ops` respectively.

SGLang stage capture uses profiler v1 by default; opt-in v2 is stage-auto only.
The [native merger](https://github.com/sgl-project/sglang/blob/1a4459760000d4858b097537cd64127289f4f25b/python/sglang/srt/utils/profile_merger.py#L115-L159)
prefixes every host and device PID with the rank label. External IDs and CUDA
correlations retain their worker-local values. Compare ranks using each worker's
own annotations and launch contexts.
Current [Rust ingress](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/rust/sglang-server/src/api_server/http/info.rs) supports
HTTP profile control. The [shared route table](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/utils/auth_levels.json) assigns both profiler routes to `admin_force`. Older builds differ. Canonical offline commands are
`sglang.benchmark.one_batch` and `sglang.benchmark.offline_throughput`; their
old aliases were removed. Cake and KDA kernels also live under
`python/sglang/kernels/{cake_kernels,kda_kernels}`.
