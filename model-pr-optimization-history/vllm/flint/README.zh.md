# vLLM Flint 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `recipes/models/RecursiveSI/flint.yaml` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#68110](https://github.com/vllm-project/vllm/pull/68110), [#73336](https://github.com/vllm-project/vllm/pull/73336) |
| `tests/models/flint/test_decode_attention.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `tests/models/flint/test_flint_moe.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938) |
| `tests/models/flint/test_flint_ops.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `tests/models/flint/test_gguf_nvfp4.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938) |
| `tests/models/flint/test_qk_norm_rope.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938) |
| `tests/models/flint/test_qkv_fused.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/__init__.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938) |
| `vllm/models/flint/configs.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/gguf_nvfp4.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/model.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/__init__.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938) |
| `vllm/models/flint/ops/cute_primitives.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/decode_attention.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/linear.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/moe.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67297](https://github.com/vllm-project/vllm/pull/67297) |
| `vllm/models/flint/ops/moe_cute.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/moe_gemv.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/norm.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/nvfp4_gemv.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158), [#67297](https://github.com/vllm-project/vllm/pull/67297) |
| `vllm/models/flint/ops/qk_norm_rope.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |
| `vllm/models/flint/ops/qkv_fused.py` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#65158](https://github.com/vllm-project/vllm/pull/65158) |

## PR 覆盖总览

- Git 时间线核对至 [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a)（2026-12-26）
- git 追溯 PR 数: 5
- 原文档显式引用补充 PR 数: 1
- 当前文档总 PR 数: 6
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-10-22 | [#62938](https://github.com/vllm-project/vllm/pull/62938) | merged | [Model] Add Flint (RecursiveSI/flint) | `vllm/models/flint/ops/decode_attention.py`, `vllm/models/flint/ops/moe.py`, `vllm/models/flint/model.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`, `vllm/models/flint/ops/moe.py`, `vllm/model_executor/models/cohere2_moe.py` |
| 2026-11-17 | [#68110](https://github.com/vllm-project/vllm/pull/68110) | merged | [Recipe] Refresh nightly requirements after v0.34.0 | `recipes/models/RecursiveSI/flint.yaml` |
| 2026-12-10 | [#73336](https://github.com/vllm-project/vllm/pull/73336) | merged | [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash | `recipes/models/RecursiveSI/flint.yaml` |

## 逐 PR diff 审计卡

### PR #62938 - [Model] Add Flint (RecursiveSI/flint)

- 链接: https://github.com/vllm-project/vllm/pull/62938
- 状态/时间: merged / 2026-10-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/RecursiveSI/flint.yaml`, `tests/models/flint/test_decode_attention.py`, `tests/models/flint/test_flint_moe.py`, `tests/models/flint/test_flint_ops.py`, `tests/models/flint/test_gguf_nvfp4.py` 等 22 个文件；关联提交 `899a1689e2a0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 31 个文件，+7559/-2，可读 patch 7661 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/flint/ops/decode_attention.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _bulk_copy, _lds128, _ldg128, _ldg_cg_f32x4，涉及 `_bulk_copy, _lds128, _ldg128`；`vllm/models/flint/ops/moe.py` added +1127/-0 (1127 lines); hunks: -0,0 +1,1127; symbols: _ptxas_has_bf16x2_e2m1, _silu, _dequant8, _dequant_rows，涉及 `_ptxas_has_bf16x2_e2m1, _silu, _dequant8`；`vllm/models/flint/model.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _flint_kernels, _nvfp4_gguf_quant_config, FlintMLP, __init__，涉及 `_flint_kernels, _nvfp4_gguf_quant_config, FlintMLP`；`vllm/models/flint/ops/qkv_fused.py` added +583/-0 (583 lines); hunks: -0,0 +1,583; symbols: _kernels, ldg128, ldg128_nc, unpack，涉及 `_kernels, ldg128, ldg128_nc`。
- 代码 diff 细节:
  - `vllm/models/flint/ops/decode_attention.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _bulk_copy, _lds128, _ldg128, _ldg_cg_f32x4
  - `vllm/models/flint/ops/moe.py` added +1127/-0 (1127 lines); hunks: -0,0 +1,1127; symbols: _ptxas_has_bf16x2_e2m1, _silu, _dequant8, _dequant_rows
  - `vllm/models/flint/model.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _flint_kernels, _nvfp4_gguf_quant_config, FlintMLP, __init__
  - `vllm/models/flint/ops/qkv_fused.py` added +583/-0 (583 lines); hunks: -0,0 +1,583; symbols: _kernels, ldg128, ldg128_nc, unpack
  - `vllm/models/flint/ops/moe_gemv.py` added +573/-0 (573 lines); hunks: -0,0 +1,573; symbols: _build, silu_mul_approx, gemv_pass, GateUp
- 关键代码摘录:

```diff
diff -- vllm/models/flint/ops/decode_attention.py
@@ -0,0 +1,1134 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Split-KV paged decode attention for Flint (GQA 8, head_dim 128, bf16 KV).
+Numerics mirror FlashInfer's trtllm-gen decode kernel: ``S = K q`` with bf16
+inputs and fp32 accumulation; softmax in fp32 as ``exp2(S * c - m * c)`` with
+``c = scale * log2(e)`` and the running max ``m`` in unscaled logits; the row
diff -- vllm/models/flint/ops/moe.py
@@ -0,0 +1,1127 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Fused NVFP4 W4A16 routed-expert MoE for Flint (plus decode kernels for the
+BF16 checkpoint's TRTLLM-layout experts).
+Numerics: activations stay BF16; weights are dequantized exactly (E2M1 * E4M3)
+and products are accumulated in fp32 with the per-expert fp32 global scale
diff -- vllm/models/flint/model.py
@@ -0,0 +1,693 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/flint/ops/decode_attention.py` added +1134/-0; `vllm/models/flint/ops/moe.py` added +1127/-0; `vllm/models/flint/model.py` added +693/-0; `vllm/models/flint/ops/qkv_fused.py` added +583/-0; `vllm/models/flint/ops/moe_gemv.py` added +573/-0; `vllm/models/flint/ops/nvfp4_gemv.py` added +492/-0
  - tests: `tests/models/flint/test_flint_moe.py` added +436/-0
- 验证与风险: 选中的变更文件包含测试 `tests/models/flint/test_flint_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- 链接: https://github.com/vllm-project/vllm/pull/65158
- 状态/时间: merged / 2026-11-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/models/flint/test_decode_attention.py`, `tests/models/flint/test_flint_ops.py`, `tests/models/flint/test_qkv_fused.py`, `vllm/models/flint/configs.py`, `vllm/models/flint/gguf_nvfp4.py` 等 16 个文件；关联提交 `9b9bd049a736`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1847 个文件，+15690/-15306，可读 patch 84674 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`；`vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group，涉及 `scratch_layout, peer_bytes, stage_xq`；`vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of，涉及 `max_tiles, inter_lds, few_rows`；`vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb，涉及 `_sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer`。
- 代码 diff 细节:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of
  - `vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/boundary/all_gather_dual_norm.py` modified +35/-35 (70 lines); hunks: -12,33 +12,33; -105,11 +105,11; symbols: MailboxSlot, BoundaryMailbox, __init__, tensor
- 关键代码摘录:

```diff
diff -- vllm/models/deepseek_v41/amd/mono/stages/moe.py
@@ -6,10 +6,10 @@
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
-E routed experts and top-k (``MoeBuild``: the target's 384 / 6, the DSpark
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
+E routed experts and top-k (`MoeBuild`: the target's 384 / 6, the DSpark
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/deepseek_v4/amd/mono/stages/moe.py
@@ -4,11 +4,11 @@
-to the reduced output (its TP all-reduce in-kernel, ``allreduce``).
+to the reduced output (its TP all-reduce in-kernel, `allreduce`).
-One launch a layer and rank, ``BLOCKS`` x ``THREADS``, S = ``tokens`` rows,
+One launch a layer and rank, `BLOCKS` x `THREADS`, S = `tokens` rows,
-intermediate width (TP-sharded MoE) and the shared expert's 1/TP (``Dims``).
+intermediate width (TP-sharded MoE) and the shared expert's 1/TP (`Dims`).
diff -- vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py
@@ -1,9 +1,9 @@
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84; `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44; `vllm/models/minimax_m3/amd/model.py` modified +41/-41; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/boundary/all_gather_dual_norm.py` modified +35/-35; `vllm/model_executor/layers/fusion/mm_input_norm.py` modified +33/-33
- 验证与风险: runtime 路径改动集中在 `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- 链接: https://github.com/vllm-project/vllm/pull/65576
- 状态/时间: merged / 2026-11-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/RecursiveSI/flint.yaml`, `tests/models/flint/test_decode_attention.py`, `tests/models/flint/test_flint_moe.py`, `tests/models/flint/test_flint_ops.py`, `tests/models/flint/test_gguf_nvfp4.py` 等 22 个文件；关联提交 `1bd28e713bb9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+78/-100，可读 patch 268 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \；`docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm；`docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:；`requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \。
- 代码 diff 细节:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- 关键代码摘录:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- 提取文件（未人工审阅）:
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- 链接: https://github.com/vllm-project/vllm/pull/67297
- 状态/时间: merged / 2026-11-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `vllm/models/flint/ops/moe.py`, `vllm/models/flint/ops/nvfp4_gemv.py`；关联提交 `ce72586f8ade`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 526 个文件，+995/-966，可读 patch 8539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3 (6 lines); hunks: -44,7 +44,7; -87,7 +87,7 @@ def kernel_kwargs(self) -> dict[str, Any]:; symbols: MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec, has_global_scale，涉及 `MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec`；`vllm/models/flint/ops/moe.py` modified +2/-2 (4 lines); hunks: -602,7 +602,7 @@ def flint_moe_bf16_decode(; -979,7 +979,7 @@ def forward(; symbols: flint_moe_bf16_decode, FlintMoEWeights, forward, LLMoEWeights，涉及 `flint_moe_bf16_decode, FlintMoEWeights, forward`；`vllm/model_executor/models/cohere2_moe.py` modified +1/-1 (2 lines); hunks: -407,7 +407,7 @@ def _make_dual_stream(vllm_config: VllmConfig) -> torch.cuda...; symbols: _make_dual_stream, _DualStreamState，涉及 `_make_dual_stream, _DualStreamState`；`vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def _moe_block_forward(self: nn.Module, hidden_states: torch...; symbols: _moe_block_forward, MoEBlockFuser，涉及 `_moe_block_forward, MoEBlockFuser`。
- 代码 diff 细节:
  - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3 (6 lines); hunks: -44,7 +44,7; -87,7 +87,7 @@ def kernel_kwargs(self) -> dict[str, Any]:; symbols: MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec, has_global_scale
  - `vllm/models/flint/ops/moe.py` modified +2/-2 (4 lines); hunks: -602,7 +602,7 @@ def flint_moe_bf16_decode(; -979,7 +979,7 @@ def forward(; symbols: flint_moe_bf16_decode, FlintMoEWeights, forward, LLMoEWeights
  - `vllm/model_executor/models/cohere2_moe.py` modified +1/-1 (2 lines); hunks: -407,7 +407,7 @@ def _make_dual_stream(vllm_config: VllmConfig) -> torch.cuda...; symbols: _make_dual_stream, _DualStreamState
  - `vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def _moe_block_forward(self: nn.Module, hidden_states: torch...; symbols: _moe_block_forward, MoEBlockFuser
  - `vllm/model_executor/models/transformers/moe.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7; symbols: TransformersMoEState
- 关键代码摘录:

```diff
diff -- vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py
@@ -44,7 +44,7 @@
-@dataclass(frozen=True)
+@dataclass(frozen=True, slots=True)
@@ -87,7 +87,7 @@ def kernel_kwargs(self) -> dict[str, Any]:
-@dataclass(frozen=True)
+@dataclass(frozen=True, slots=True)
@@ -123,7 +123,7 @@ def has_global_scale(self) -> bool:
diff -- vllm/models/flint/ops/moe.py
@@ -602,7 +602,7 @@ def flint_moe_bf16_decode(
-@dataclass
+@dataclass(slots=True)
@@ -979,7 +979,7 @@ def forward(
-@dataclass
+@dataclass(slots=True)
diff -- vllm/model_executor/models/cohere2_moe.py
@@ -407,7 +407,7 @@ def _make_dual_stream(vllm_config: VllmConfig) -> torch.cuda.Stream | None:
-@dataclasses.dataclass
```

- 提取文件（未人工审阅）:
  - runtime: `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3; `vllm/models/flint/ops/moe.py` modified +2/-2; `vllm/model_executor/models/cohere2_moe.py` modified +1/-1; `vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1; `vllm/model_executor/models/transformers/moe.py` modified +1/-1; `vllm/models/flint/ops/nvfp4_gemv.py` modified +1/-1
  - tests: `tests/kernels/moe/test_batched_moe.py` modified +2/-2; `tests/kernels/moe/test_cutlass_moe.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/kernels/moe/test_batched_moe.py`, `tests/kernels/moe/test_cutlass_moe.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #68110 - [Recipe] Refresh nightly requirements after v0.34.0

- 链接: https://github.com/vllm-project/vllm/pull/68110
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/RecursiveSI/flint.yaml`；关联提交 `96b0d1466d6b`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 22 个文件，+102/-168，可读 patch 851 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/RecursiveSI/flint.yaml` modified +3/-5 (8 lines); hunks: -6,7 +6,7 @@ meta:; -17,12 +17,10 @@ meta:。
- 代码 diff 细节:
  - `recipes/models/RecursiveSI/flint.yaml` modified +3/-5 (8 lines); hunks: -6,7 +6,7 @@ meta:; -17,12 +17,10 @@ meta:
- 关键代码摘录:

```diff
diff -- recipes/models/RecursiveSI/flint.yaml
@@ -6,7 +6,7 @@ meta:
-  date_updated: 2026-10-21
+  date_updated: 2026-11-17
@@ -17,12 +17,10 @@ meta:
-  min_vllm_version: "nightly"
+  min_vllm_version: "0.33.0"
-      note: "Use a nightly wheel. The NVFP4 GGUF checkpoint also needs `pip install 'gguf>=0.19.0'`."
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/RecursiveSI/flint.yaml` modified +3/-5
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/RecursiveSI/flint.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #73336 - [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash

- 链接: https://github.com/vllm-project/vllm/pull/73336
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `recipes/models/RecursiveSI/flint.yaml`；关联提交 `22e5fa613420`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+2/-10，可读 patch 54 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `recipes/models/RecursiveSI/flint.yaml` modified +0/-3 (3 lines); hunks: -27,7 +27,6 @@ model:; -135,8 +134,6 @@ guide: |。
- 代码 diff 细节:
  - `recipes/models/RecursiveSI/flint.yaml` modified +0/-3 (3 lines); hunks: -27,7 +27,6 @@ model:; -135,8 +134,6 @@ guide: |
- 关键代码摘录:

```diff
diff -- recipes/models/RecursiveSI/flint.yaml
@@ -27,7 +27,6 @@ model:
-  rust_frontend: unsupported
@@ -135,8 +134,6 @@ guide: |
-  - Rust frontend: not supported for this recipe. It rejects `--exclude-tools-when-tool-choice-none`,
-    and for NVFP4 also `--hf-config-path` / `--tokenizer`; keep the default Python frontend.
```

- 提取文件（未人工审阅）:
  - docs: `recipes/models/RecursiveSI/flint.yaml` modified +0/-3
- 验证与风险: 该 PR 主要落在文档/示例 `recipes/models/RecursiveSI/flint.yaml`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
