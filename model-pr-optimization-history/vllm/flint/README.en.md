# vLLM Flint Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/RecursiveSI/flint.yaml` | [#62938](https://github.com/vllm-project/vllm/pull/62938), [#68110](https://github.com/vllm-project/vllm/pull/68110) |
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

## PR Coverage Summary

- Git timeline checked through [486a9b171d0e](https://github.com/vllm-project/vllm/commit/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e) on 2026-12-07
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 4
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-22 | [#62938](https://github.com/vllm-project/vllm/pull/62938) | merged | [Model] Add Flint (RecursiveSI/flint) | `vllm/models/flint/ops/decode_attention.py`, `vllm/models/flint/ops/moe.py`, `vllm/models/flint/model.py` |
| 2026-11-08 | [#65158](https://github.com/vllm-project/vllm/pull/65158) | merged | [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings | `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py`, `vllm/models/flint/ops/moe.py`, `vllm/model_executor/models/cohere2_moe.py` |
| 2026-11-17 | [#68110](https://github.com/vllm-project/vllm/pull/68110) | merged | [Recipe] Refresh nightly requirements after v0.34.0 | `recipes/models/RecursiveSI/flint.yaml` |

## Per-PR Diff Audit Cards

### PR #62938 - [Model] Add Flint (RecursiveSI/flint)

- Link: https://github.com/vllm-project/vllm/pull/62938
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/RecursiveSI/flint.yaml`, `tests/models/flint/test_decode_attention.py`, `tests/models/flint/test_flint_moe.py`, `tests/models/flint/test_flint_ops.py`, `tests/models/flint/test_gguf_nvfp4.py` and 22 files; associated commits `899a1689e2a0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +7559/-2, 7661 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/flint/ops/decode_attention.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _bulk_copy, _lds128, _ldg128, _ldg_cg_f32x4, touching `_bulk_copy, _lds128, _ldg128`; `vllm/models/flint/ops/moe.py` added +1127/-0 (1127 lines); hunks: -0,0 +1,1127; symbols: _ptxas_has_bf16x2_e2m1, _silu, _dequant8, _dequant_rows, touching `_ptxas_has_bf16x2_e2m1, _silu, _dequant8`; `vllm/models/flint/model.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _flint_kernels, _nvfp4_gguf_quant_config, FlintMLP, __init__, touching `_flint_kernels, _nvfp4_gguf_quant_config, FlintMLP`; `vllm/models/flint/ops/qkv_fused.py` added +583/-0 (583 lines); hunks: -0,0 +1,583; symbols: _kernels, ldg128, ldg128_nc, unpack, touching `_kernels, ldg128, ldg128_nc`.
- Code diff details:
  - `vllm/models/flint/ops/decode_attention.py` added +1134/-0 (1134 lines); hunks: -0,0 +1,1134; symbols: _bulk_copy, _lds128, _ldg128, _ldg_cg_f32x4
  - `vllm/models/flint/ops/moe.py` added +1127/-0 (1127 lines); hunks: -0,0 +1,1127; symbols: _ptxas_has_bf16x2_e2m1, _silu, _dequant8, _dequant_rows
  - `vllm/models/flint/model.py` added +693/-0 (693 lines); hunks: -0,0 +1,693; symbols: _flint_kernels, _nvfp4_gguf_quant_config, FlintMLP, __init__
  - `vllm/models/flint/ops/qkv_fused.py` added +583/-0 (583 lines); hunks: -0,0 +1,583; symbols: _kernels, ldg128, ldg128_nc, unpack
  - `vllm/models/flint/ops/moe_gemv.py` added +573/-0 (573 lines); hunks: -0,0 +1,573; symbols: _build, silu_mul_approx, gemv_pass, GateUp
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/flint/ops/decode_attention.py` added +1134/-0; `vllm/models/flint/ops/moe.py` added +1127/-0; `vllm/models/flint/model.py` added +693/-0; `vllm/models/flint/ops/qkv_fused.py` added +583/-0; `vllm/models/flint/ops/moe_gemv.py` added +573/-0; `vllm/models/flint/ops/nvfp4_gemv.py` added +492/-0
  - tests: `tests/models/flint/test_flint_moe.py` added +436/-0
- Risk and verification: The selected diff files include tests in `tests/models/flint/test_flint_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65158 - [CI] Add check-docstring-style pre-commit hook and use single backticks in docstrings

- Link: https://github.com/vllm-project/vllm/pull/65158
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/flint/test_decode_attention.py`, `tests/models/flint/test_flint_ops.py`, `tests/models/flint/test_qkv_fused.py`, `vllm/models/flint/configs.py`, `vllm/models/flint/gguf_nvfp4.py` and 16 files; associated commits `9b9bd049a736`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1847 files, +15690/-15306, 84674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group, touching `scratch_layout, peer_bytes, stage_xq`; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group, touching `scratch_layout, peer_bytes, stage_xq`; `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of, touching `max_tiles, inter_lds, few_rows`; `vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb, touching `_sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer`.
- Code diff details:
  - `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142 (284 lines); hunks: -6,10 +6,10; -249,7 +249,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84 (168 lines); hunks: -4,11 +4,11; -209,7 +209,7 @@ def scratch_layout(key: MoeBuild) -> dict[str, tuple[int, in...; symbols: scratch_layout, peer_bytes, stage_xq, put_mxfp8_group
  - `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44 (88 lines); hunks: -1,9 +1,9; -172,15 +172,15 @@ def max_tiles(s):; symbols: max_tiles, inter_lds, few_rows, f32_of
  - `vllm/models/minimax_m3/amd/model.py` modified +41/-41 (82 lines); hunks: -2,9 +2,9; -194,16 +194,16 @@ def _sparse_attention_layer_ordinals(config: PreTrainedCon...; symbols: _sparse_attention_layer_ordinals, _should_skip_index_topk, _is_moe_layer, _build_rotary_emb
  - `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/boundary/all_gather_dual_norm.py` modified +35/-35 (70 lines); hunks: -12,33 +12,33; -105,11 +105,11; symbols: MailboxSlot, BoundaryMailbox, __init__, tensor
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/deepseek_v41/amd/mono/stages/moe.py` modified +142/-142; `vllm/models/deepseek_v4/amd/mono/stages/moe.py` modified +84/-84; `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py` modified +44/-44; `vllm/models/minimax_m3/amd/model.py` modified +41/-41; `vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/boundary/all_gather_dual_norm.py` modified +35/-35; `vllm/model_executor/layers/fusion/mm_input_norm.py` modified +33/-33
- Risk and verification: Runtime changes concentrate in `vllm/models/deepseek_v41/amd/mono/stages/moe.py`, `vllm/models/deepseek_v4/amd/mono/stages/moe.py`, `vllm/models/kimi_k3/amd/specialized_decode/mono/stages/moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- Link: https://github.com/vllm-project/vllm/pull/67297
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/models/flint/ops/moe.py`, `vllm/models/flint/ops/nvfp4_gemv.py`; associated commits `ce72586f8ade`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 526 files, +995/-966, 8539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3 (6 lines); hunks: -44,7 +44,7; -87,7 +87,7 @@ def kernel_kwargs(self) -> dict[str, Any]:; symbols: MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec, has_global_scale, touching `MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec`; `vllm/models/flint/ops/moe.py` modified +2/-2 (4 lines); hunks: -602,7 +602,7 @@ def flint_moe_bf16_decode(; -979,7 +979,7 @@ def forward(; symbols: flint_moe_bf16_decode, FlintMoEWeights, forward, LLMoEWeights, touching `flint_moe_bf16_decode, FlintMoEWeights, forward`; `vllm/model_executor/models/cohere2_moe.py` modified +1/-1 (2 lines); hunks: -407,7 +407,7 @@ def _make_dual_stream(vllm_config: VllmConfig) -> torch.cuda...; symbols: _make_dual_stream, _DualStreamState, touching `_make_dual_stream, _DualStreamState`; `vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def _moe_block_forward(self: nn.Module, hidden_states: torch...; symbols: _moe_block_forward, MoEBlockFuser, touching `_moe_block_forward, MoEBlockFuser`.
- Code diff details:
  - `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3 (6 lines); hunks: -44,7 +44,7; -87,7 +87,7 @@ def kernel_kwargs(self) -> dict[str, Any]:; symbols: MegaMoEActivation, kernel_kwargs, MegaMoEWeightSpec, has_global_scale
  - `vllm/models/flint/ops/moe.py` modified +2/-2 (4 lines); hunks: -602,7 +602,7 @@ def flint_moe_bf16_decode(; -979,7 +979,7 @@ def forward(; symbols: flint_moe_bf16_decode, FlintMoEWeights, forward, LLMoEWeights
  - `vllm/model_executor/models/cohere2_moe.py` modified +1/-1 (2 lines); hunks: -407,7 +407,7 @@ def _make_dual_stream(vllm_config: VllmConfig) -> torch.cuda...; symbols: _make_dual_stream, _DualStreamState
  - `vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1 (2 lines); hunks: -192,7 +192,7 @@ def _moe_block_forward(self: nn.Module, hidden_states: torch...; symbols: _moe_block_forward, MoEBlockFuser
  - `vllm/model_executor/models/transformers/moe.py` modified +1/-1 (2 lines); hunks: -53,7 +53,7; symbols: TransformersMoEState
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py` modified +3/-3; `vllm/models/flint/ops/moe.py` modified +2/-2; `vllm/model_executor/models/cohere2_moe.py` modified +1/-1; `vllm/model_executor/models/transformers/fusers/moe.py` modified +1/-1; `vllm/model_executor/models/transformers/moe.py` modified +1/-1; `vllm/models/flint/ops/nvfp4_gemv.py` modified +1/-1
  - tests: `tests/kernels/moe/test_batched_moe.py` modified +2/-2; `tests/kernels/moe/test_cutlass_moe.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/kernels/moe/test_batched_moe.py`, `tests/kernels/moe/test_cutlass_moe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68110 - [Recipe] Refresh nightly requirements after v0.34.0

- Link: https://github.com/vllm-project/vllm/pull/68110
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/RecursiveSI/flint.yaml`; associated commits `96b0d1466d6b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 22 files, +102/-168, 851 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/RecursiveSI/flint.yaml` modified +3/-5 (8 lines); hunks: -6,7 +6,7 @@ meta:; -17,12 +17,10 @@ meta:.
- Code diff details:
  - `recipes/models/RecursiveSI/flint.yaml` modified +3/-5 (8 lines); hunks: -6,7 +6,7 @@ meta:; -17,12 +17,10 @@ meta:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - docs: `recipes/models/RecursiveSI/flint.yaml` modified +3/-5
- Risk and verification: The matched documentation or recipe is in `recipes/models/RecursiveSI/flint.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
