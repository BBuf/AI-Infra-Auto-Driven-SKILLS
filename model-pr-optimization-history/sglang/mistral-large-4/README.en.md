# SGLang Mistral Large 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` | [#47212](https://github.com/sgl-project/sglang/pull/47212), [#58071](https://github.com/sgl-project/sglang/pull/58071) |
| `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `docs/src/snippets/configs/mistralai/mistral-large-4.jsx` | [#47212](https://github.com/sgl-project/sglang/pull/47212) |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B-NVFP4.json` | no retained PR matched this path |
| `python/sglang/cli/_commands/mistralai--Mistral-Large-4-1T-A52B.json` | no retained PR matched this path |
| `python/sglang/srt/models/mistral_large_4.py` | [#47271](https://github.com/sgl-project/sglang/pull/47271), [#56874](https://github.com/sgl-project/sglang/pull/56874), [#58069](https://github.com/sgl-project/sglang/pull/58069) |
| `test/registered/unit/models/test_mistral_large_4.py` | [#56874](https://github.com/sgl-project/sglang/pull/56874), [#58071](https://github.com/sgl-project/sglang/pull/58071) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 5
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 5
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-29 | [#47212](https://github.com/sgl-project/sglang/pull/47212) | merged | [Doc] cookbook: Add a new cookbook page (WIP) | `docs/src/snippets/configs/mistralai/mistral-large-4.jsx`, `docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` |
| 2026-12-07 | [#47271](https://github.com/sgl-project/sglang/pull/47271) | merged | [Feat] Mistral-Large-4: add model support | `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-13 | [#56874](https://github.com/sgl-project/sglang/pull/56874) | merged | [Feat] mistral-large-4: Model fast paths, tiled SSMax, KV-sharing PP stages and mixed NVFP4/FP8 experts | `test/registered/unit/models/test_mistral_large_4.py`, `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-19 | [#58069](https://github.com/sgl-project/sglang/pull/58069) | merged | [Feat] mistral-large-4: DSA indexer fusions, elided KV-sharing disagg transfer, unified pool host, and PCP NoPE fix | `python/sglang/srt/models/mistral_large_4.py` |
| 2026-12-21 | [#58071](https://github.com/sgl-project/sglang/pull/58071) | merged | [Perf] mistral-large-4: DSpark MLA draft optimizations, fused QKV/RoPE/pad, draft KV ring, and static verify epilogue | `test/registered/unit/models/test_mistral_large_4.py`, `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx`, `python/sglang/srt/models/dspark_mla.py` |

## Per-PR Diff Audit Cards

### PR #47212 - [Doc] cookbook: Add a new cookbook page (WIP)

- Status/date: merged / 2026-10-29T13:42:13Z

The October cookbook gave users a release image and selectable deployment commands while model support was being developed. Its two JavaScript tables use separate keys for hardware, checkpoint precision, throughput/latency strategy and node count. For example, the measured single-node GB300 low-latency lane uses the NVFP4 checkpoint at TP4, a 0.85 static-memory fraction and a 64-request cap. Its draft comes with the model.

```text
--speculative-algorithm DSPARK
```

Read the verification flag and the matching benchmark entry before quoting a result. The B300 FP8 and GB300 NVFP4 speed rows used 1,024 input and 512 output tokens. The H200 two-node command sets a 35/37 pipeline split to keep the shared KV owner with its consumers; its recipe was marked unverified. Reviewed the model page, launch and benchmark selectors, GitBook navigation and playground registration. [Full diff, 939 lines in six files, +887/−1](https://github.com/sgl-project/sglang/pull/47212/files) · [Published benchmark table](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/configs/mistralai/mistral-large-4-benchmarks.jsx).

### PR #47271 - [Feat] Mistral-Large-4: add model support

- Status/date: merged / 2026-12-07T14:36:49Z

The release has a Pixtral vision host, sparse MLA and a bundled DSpark head. SGLang must load Mistral-native consolidated shards and keep a single writer for each shared latent KV row. Layer 35 supplies nine later layers, 39 through 71 in steps of four. A consumer still computes its own query and attends to the provider's row. Its local latent placeholder must never overwrite that row. The allocator and the memory-size calculation use the same layer flags.

```python
if self.save_kv_cache:
    latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
```

Reviewed the native checkpoint/tokenizer selection, Pixtral processor, model and draft loaders, DSA attention, KV-pool sizing, backend checks and regression tests. Exercise cold prompts and cache hits with the same answers and keep providers with consumers when partitioning layers. The upstream NVFP4 TP4 run used BF16 KV and reported two full GSM8K seeds with 96.89% and 97.04% accuracy. The PR identifies AMD serving and FP8-KV Mistral shared-KV ragged prefill as separate validation work. [Full diff, 6,219 lines in 66 files, +3,867/−267](https://github.com/sgl-project/sglang/pull/47271/files) · [Attention and loader](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/models/mistral_large_4.py) · [Upstream test conditions](https://github.com/sgl-project/sglang/pull/47271).

### PR #56874 - [Feat] mistral-large-4: Model fast paths, tiled SSMax, KV-sharing PP stages and mixed NVFP4/FP8 experts

- Link: https://github.com/sgl-project/sglang/pull/56874
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_4.py`, `test/registered/unit/models/test_mistral_large_4.py`; associated commits `fd7ccc000596`
- Generated inventory (not a manual audit): GitHub files API, 26 files, +1941/-112, 2717 patch lines available.

- `test/registered/unit/models/test_mistral_large_4.py` added +703/-0 (703 lines); hunks: -0,0 +1,703; symbols: TestMistralLarge4DPAttention, test_sharded_head_param_uses_attn_tp_group, _FakeFp8Weight, __init__
- `python/sglang/srt/models/mistral_large_4.py` modified +253/-29 (282 lines); hunks: -7,9 +7,11; -20,16 +22,21; symbols: __init__, _sharded_head_param, _apply_ssmax, prepare_q_latent_without_q_lora

```diff
diff -- test/registered/unit/models/test_mistral_large_4.py
@@ -0,0 +1,703 @@
+"""CPU unit tests for Mistral Large 4: SSMax sharding, the scoping of ML4-only
+MoE/MLP paths, and KV-sharing-aware pipeline stages."""
+import contextlib
+import os
+import unittest
+from types import SimpleNamespace
diff -- python/sglang/srt/models/mistral_large_4.py
@@ -7,9 +7,11 @@
+from sglang.kernels.ops.attention.ssmax import ssmax_scale_q
+from sglang.srt.layers.moe import get_moe_runner_backend
@@ -20,16 +22,21 @@
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch
+from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
+from sglang.srt.model_executor.runner import get_is_capture_mode
```

### PR #58069 - [Feat] mistral-large-4: DSA indexer fusions, elided KV-sharing disagg transfer, unified pool host, and PCP NoPE fix

- Link: https://github.com/sgl-project/sglang/pull/58069
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mistral_large_4.py`; associated commits `b3f63304b396`
- Generated inventory (not a manual audit): GitHub files API, 44 files, +1580/-213, 3072 patch lines available.

- `python/sglang/srt/models/mistral_large_4.py` modified +14/-2 (16 lines); hunks: -74,6 +74,15 @@ def forward(self, positions, query, key, *args, **kwargs):; -100,6 +109,7 @@ def __init__(; symbols: forward, _kv_readers_are_nope, MistralLarge4AttentionMLA, __init__

```diff
diff -- python/sglang/srt/models/mistral_large_4.py
@@ -74,6 +74,15 @@ def forward(self, positions, query, key, *args, **kwargs):
+def _kv_readers_are_nope(config: PretrainedConfig, layer_id: int) -> bool:
+    # A provider's consumers attend through its attn_mqa, so all of them count.
+    return all(
+        layer_flag(config, "nope_layer_flags", reader)
+        for reader, source in enumerate(kv_source_layer_ids(config))
+        if source == layer_id
```

### PR #58071 - [Perf] mistral-large-4: DSpark MLA draft optimizations, fused QKV/RoPE/pad, draft KV ring, and static verify epilogue

- Link: https://github.com/sgl-project/sglang/pull/58071
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx`, `test/registered/unit/models/test_mistral_large_4.py`; associated commits `253cd723c95a`
- Generated inventory (not a manual audit): GitHub files API, 23 files, +1827/-126, 2652 patch lines available.

- `test/registered/unit/models/test_mistral_large_4.py` modified +207/-3 (210 lines); hunks: -1,5 +1,5; -9,12 +9,15; symbols: test_sharded_head_param_uses_attn_tp_group, TestMistralLarge4DSparkRNNHead, test_block_projected_steps_match_the_rnn_head, _ml4_dspark_draft
- `docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx` modified +1/-1 (2 lines); hunks: -123,7 +123,7 @@ Accuracy uses `sgl-eval` at temperature 1.0, top-p 0.95, at...
- `python/sglang/srt/models/dspark_mla.py` modified +677/-46 (723 lines); hunks: -4,14 +4,28; -20,8 +34,15; symbols: _attn_tp_allreduce_add_rmsnorm, _dspark_draft_fp8_available, _reuse_storage, _Fp8BlockDraftWeight
- `python/sglang/srt/models/dspark.py` modified +93/-24 (117 lines); hunks: -1,6 +1,7; -53,6 +54,16 @@ def _fp8_quant_per_row(x: torch.Tensor) -> Tuple[torch.Tensor...; symbols: _fp8_quant_per_row, _weight_cache_key, _fp8_lm_head_matmul, _mxfp8_lm_head_matmul
- `python/sglang/kernels/ops/speculative/dspark_mla_qkv_rope_pad.py` added +231/-0 (231 lines); hunks: -0,0 +1,231; symbols: _dspark_mla_qkv_rope_pad_kernel, _next_pow2, fused_dspark_mla_context_kv, fused_dspark_mla_qkv_rope_pad
- `python/sglang/srt/arg_groups/speculative_hook.py` modified +104/-18 (122 lines); hunks: -4,13 +4,14; -865,6 +866,23 @@ def _target_checkpoint_dspark_subfolder(; symbols: _target_checkpoint_dspark_subfolder, _resolve_dspark_lm_head_dtype, _handle_dspark, _load_draft_hf_config
- `python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py` modified +63/-3 (66 lines); hunks: -36,7 +36,11; -187,6 +191,18 @@ class DSparkWorkerV2(BaseSpecWorker):; symbols: DSparkWorkerV2, weight_update_runners, refresh_weight_copies, __init__
- `python/sglang/srt/speculative/dflash_draft_ring.py` modified +42/-1 (43 lines); hunks: -1,4 +1,4; -28,6 +28,7; symbols: floor_buf_infos, build_draft_kv_ring

```diff
diff -- test/registered/unit/models/test_mistral_large_4.py
@@ -1,5 +1,5 @@
-"""CPU unit tests for Mistral Large 4: SSMax sharding, the scoping of ML4-only
-MoE/MLP paths, and KV-sharing-aware pipeline stages."""
+"""CPU unit tests for Mistral Large 4: SSMax sharding, DSpark,
+the scoping of ML4-only MoE/MLP paths, and KV-sharing-aware pipeline stages."""
@@ -9,12 +9,15 @@
+from transformers import PretrainedConfig
diff -- docs/cookbook/autoregressive/Mistral/Mistral-Large-4.mdx
@@ -123,7 +123,7 @@ Accuracy uses `sgl-eval` at temperature 1.0, top-p 0.95, at most 8,192 output to
-- **DSpark.** The server loads the bundled draft from the checkpoint (3 drafted tokens, 4-token verify step); do not pass `--speculative-draft-model-path` or draft-length flags. W
+- **DSpark.** The server loads the bundled draft from the checkpoint (3 drafted tokens, 4-token verify step); do not pass `--speculative-draft-model-path` or draft-length flags. W
diff -- python/sglang/srt/models/dspark_mla.py
@@ -4,14 +4,28 @@
-from typing import Iterable, Optional, Tuple
+from typing import Callable, Iterable, NamedTuple, Optional, Tuple, Union
+from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
+from sglang.kernels.ops.speculative.inkling2_mtp import rnn_gates
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
