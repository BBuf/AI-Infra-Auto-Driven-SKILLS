# vLLM Qwen4-35B-A3B release and serving protocols Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | [#71737](https://github.com/vllm-project/vllm/pull/71737), [#71741](https://github.com/vllm-project/vllm/pull/71741), [#71760](https://github.com/vllm-project/vllm/pull/71760), [#72007](https://github.com/vllm-project/vllm/pull/72007), [#72211](https://github.com/vllm-project/vllm/pull/72211), [#72610](https://github.com/vllm-project/vllm/pull/72610), [#73077](https://github.com/vllm-project/vllm/pull/73077), [#73519](https://github.com/vllm-project/vllm/pull/73519), [#73784](https://github.com/vllm-project/vllm/pull/73784), [#74366](https://github.com/vllm-project/vllm/pull/74366), [#74463](https://github.com/vllm-project/vllm/pull/74463), [#74707](https://github.com/vllm-project/vllm/pull/74707), ... (13 total) |
| `tests/renderers/test_qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/parser/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/renderers/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 14
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 14
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#71737](https://github.com/vllm-project/vllm/pull/71737) | merged | [Recipe] Add Qwen4-35B-A3B | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71741](https://github.com/vllm-project/vllm/pull/71741) | merged | [Recipe] Enable Qwen4-35B-A3B FP8 on M890 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71760](https://github.com/vllm-project/vllm/pull/71760) | merged | [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10) | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-04 | [#71659](https://github.com/vllm-project/vllm/pull/71659) | merged | [Model] Add Qwen4 MoE | `tests/renderers/test_qwen4.py`, `vllm/renderers/qwen4.py`, `vllm/parser/qwen4.py` |
| 2026-12-05 | [#72007](https://github.com/vllm-project/vllm/pull/72007) | merged | [Recipe] Qwen4-35B-A3B: verify B200 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-06 | [#72211](https://github.com/vllm-project/vllm/pull/72211) | merged | [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-08 | [#72610](https://github.com/vllm-project/vllm/pull/72610) | merged | [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#73519](https://github.com/vllm-project/vllm/pull/73519) | merged | [Recipe] Add Qwen4 SlimQuant W8A8 support on Hygon BW1100 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#73784](https://github.com/vllm-project/vllm/pull/73784) | merged | [Recipe] Qwen4-35B-A3B: note the NVFP4 draft lm_head for RTX PRO 6000 | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-14 | [#74366](https://github.com/vllm-project/vllm/pull/74366) | merged | [Model] Add RedHat NVFP4 Qwen4 recipe | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-15 | [#74707](https://github.com/vllm-project/vllm/pull/74707) | merged | [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache | `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py`, `vllm/models/qwen4_exp/nvidia/qsa.py` |
| 2026-12-17 | [#74463](https://github.com/vllm-project/vllm/pull/74463) | merged | [Recipe][ROCm] Qwen4-35B-A3B: capture prefill CUDA graphs up to 8192 tokens on MI355X | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-17 | [#73077](https://github.com/vllm-project/vllm/pull/73077) | merged | [Recipe][ROCm] Qwen4-35B-A3B: prefill CUDA graphs and probabilistic MTP drafts for agentic traffic on MI355X | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| 2026-12-24 | [#77136](https://github.com/vllm-project/vllm/pull/77136) | merged | [Recipe] Qwen4-35B-A3B: add official FP8 on Hygon BW1100 144 GB | `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |

## Per-PR Diff Audit Cards

### PR #71737 - [Recipe] Add Qwen4-35B-A3B

- Status/date: merged / 2026-12-04T02:14:28Z

The first release recipe separates BF16, FP8, accelerator-specific images and serving strategies for the multimodal MoE. Use the recipe's checkpoint and generated launch command, and check the per-device status before treating prefix caching or speculative decoding as validated on that device.

`model_id: "Qwen/Qwen4-35B-A3B"` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/67664d0bfc43b25ecfbd446447b65b00a7998f42/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 258 lines, 1 files, +252/−0](https://github.com/vllm-project/vllm/pull/71737/files)

### PR #71741 - [Recipe] Enable Qwen4-35B-A3B FP8 on M890

- Status/date: merged / 2026-12-04T03:05:00Z

The FP8 recipe now admits M890 and supplies its SAIL Qwen4 container. The hardware-specific text documents TP1 on M890. Verify the image, precision and platform; this entry cannot be used to infer 810E FP8 coverage.

`supported_hardware: [h100, h200, b200, gb200, b300, gb300, rtx_pro_6000, mi350x, mi355x, m890]` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/4e6372f45e16c09a908ebdd089106597b6fa3b5b/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 40 lines, 1 files, +12/−3](https://github.com/vllm-project/vllm/pull/71741/files)

### PR #71760 - [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10)

- Status/date: merged / 2026-12-04T16:10:52Z

The new single-device GB10 recipe explicitly selects FP8 K/V with the original Qwen4 image and budgets the shared host/GPU memory. Check prompt length, memory allocation and the actual cache dtype on this build. The subsequent nightly recipe changes this cache choice.

`dgx_spark_gb10: verified` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/2d97547718d5fd98d2cde463ae3ae59f71824333/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 73 lines, 1 files, +25/−2](https://github.com/vllm-project/vllm/pull/71760/files)

### PR #71659 - [Model] Add Qwen4 MoE

- Status/date: merged / 2026-12-04T17:23:16Z

The public Qwen4 MoE integration spans configuration, hybrid GDN/QSA, MTP, rendering and parsing. In the Python parser, ordinary content that spells a function header must remain text until a tool-call control token opens a call. The renderer and parser tests exercise that boundary; validate configuration, reference attention and both frontend choices separately before transferring any launch result.

`del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]` · [Changed source: `vllm/parser/qwen4.py`](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/parser/qwen4.py) · [Full patch, 9,917 lines, 95 files, +5437/−836](https://github.com/vllm-project/vllm/pull/71659/files)

### PR #72007 - [Recipe] Qwen4-35B-A3B: verify B200

- Status/date: merged / 2026-12-05T11:01:21Z

The release recipe now lists B200 as verified. Its main change is a device-status record. Use the versioned recipe to build a B200 server and test model output separately when claiming a local run.

`b200: verified` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/68a112a427a1fce0dfd9448b6ace7e43ba76e5d2/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 12 lines, 1 files, +1/−0](https://github.com/vllm-project/vllm/pull/72007/files)

### PR #72211 - [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000

- Status/date: merged / 2026-12-06T13:16:57Z

The Qwen4 release recipe promotes RTX PRO 6000 from supported to upstream verified. Reproduce that device's recipe and reported checkpoint before transferring this status to another card or precision; the YAML change contains no kernel implementation.

`rtx_pro_6000: verified` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/0193fcf33869ab5d92455edf2eabe75e96cd6d77/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 13 lines, 1 files, +1/−1](https://github.com/vllm-project/vllm/pull/72211/files)

### PR #72610 - [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark

- Status/date: merged / 2026-12-08T02:30:58Z

The release precedes vLLM 0.36.0. The recipe accepts a nightly wheel and switches GB10's NVFP4 K/V instructions to the nightly container; the older tagged image still needs FP8 because it predates SM121 NVFP4 QSA support. Check the image, SM and runtime cache dtype together.

`nightly_required: true` · [Changed source: `recipes/models/Qwen/Qwen4-35B-A3B.yaml`](https://github.com/vllm-project/vllm/blob/c8fb7d12fc9b764cd1df72858e9a6063e9390bca/recipes/models/Qwen/Qwen4-35B-A3B.yaml) · [Full patch, 131 lines, 1 files, +48/−10](https://github.com/vllm-project/vllm/pull/72610/files)

### PR #73519 - [Recipe] Add Qwen4 SlimQuant W8A8 support on Hygon BW1100

- Link: https://github.com/vllm-project/vllm/pull/73519
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `562f87f1a516`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +76/-7, 155 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +76/-7 (83 lines); hunks: -5,7 +5,7 @@ meta:; -16,6 +16,7 @@ meta:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-08
+  date_updated: 2026-12-10
@@ -16,6 +16,7 @@ meta:
+    bw1100: w8a8
@@ -28,6 +29,7 @@ meta:
+    bw1100: verified
```

### PR #73784 - [Recipe] Qwen4-35B-A3B: note the NVFP4 draft lm_head for RTX PRO 6000

- Link: https://github.com/vllm-project/vllm/pull/73784
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `6a7917ef076c`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +5/-1, 20 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +5/-1 (6 lines); hunks: -5,7 +5,7 @@ meta:; -343,6 +343,10 @@ guide: |

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-10
+  date_updated: 2026-12-14
@@ -343,6 +343,10 @@ guide: |
+  - **RTX PRO 6000:** add `"draft_lm_head_quantization":"nvfp4"` to
+    `--speculative-config` to speed up decode: MTP drafts with an NVFP4
+    `lm_head` while the target still verifies with its BF16 head, so the
```

### PR #74366 - [Model] Add RedHat NVFP4 Qwen4 recipe

- Link: https://github.com/vllm-project/vllm/pull/74366
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `082951b78955`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +25/-0, 45 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +25/-0 (25 lines); hunks: -160,6 +160,27 @@ variants:; -343,6 +364,9 @@ guide: |

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -160,6 +160,27 @@ variants:
+  nvfp4:
+    model_id: "RedHatAI/Qwen4-35B-A3B-NVFP4"
+    precision: nvfp4
+    vram_minimum_gb: 30
+    supported_hardware: [b200, gb200, b300, gb300, rtx_pro_6000, dgx_spark_gb10]
+    description: >-
```

### PR #74707 - [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache

- Link: https://github.com/vllm-project/vllm/pull/74707
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `243ad344ad2d`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +281/-64, 610 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +13/-0 (13 lines); hunks: -97,8 +97,21 @@ features:
- `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py` modified +116/-53 (169 lines); hunks: -1,8 +1,8; -48,7 +48,19 @@ def _e2m1_to_fp16(packed):; symbols: _e2m1_to_fp16, _load_qat_rows, _e2m1_nibble_to_fp16
- `vllm/models/qwen4_exp/nvidia/qsa.py` modified +29/-7 (36 lines); hunks: -455,14 +455,12 @@ def __init__(; -518,7 +516,7 @@ def forward(; symbols: __init__, kv_view, do_kv_cache_update, forward
- `vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py` modified +17/-1 (18 lines); hunks: -92,7 +92,10 @@ def block_table_for(prefix: str) -> torch.Tensor:; -106,6 +109,19 @@ def block_table_for(prefix: str) -> torch.Tensor:; symbols: block_table_for

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -97,8 +97,21 @@ features:
+  hisparse:
+    label: "HiSparse"
+    description: "Keep the sparse-attention KV cache in host memory, with a host pool sized to serve the full 1,048,576-token context on each GPU."
+    args:
+      - "--max-model-len"
+      - "1048576"
diff -- vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4_triton.py
@@ -1,8 +1,8 @@
-"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x. The cache
-layout is from `qsa_nvfp4._store_qat_row`: packed E2M1, then one E4M3 scale
-per 16 values."""
+"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x and for
+HiSparse. The cache layout is from `qsa_nvfp4._store_qat_row`: packed E2M1,
+then one E4M3 scale per 16 values."""
diff -- vllm/models/qwen4_exp/nvidia/qsa.py
@@ -455,14 +455,12 @@ def __init__(
```

### PR #74463 - [Recipe][ROCm] Qwen4-35B-A3B: capture prefill CUDA graphs up to 8192 tokens on MI355X

- Link: https://github.com/vllm-project/vllm/pull/74463
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `905e7a6cbab0`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +9/-2, 32 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +9/-2 (11 lines); hunks: -5,7 +5,7 @@ meta:; -288,6 +288,10 @@ hardware_overrides:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-14
+  date_updated: 2026-12-15
@@ -288,6 +288,10 @@ hardware_overrides:
+  mi355x:
+    extra_args:
+      - "--compilation-config"
```

### PR #73077 - [Recipe][ROCm] Qwen4-35B-A3B: prefill CUDA graphs and probabilistic MTP drafts for agentic traffic on MI355X

- Link: https://github.com/vllm-project/vllm/pull/73077
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `0e10d76774d6`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +29/-1, 44 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +29/-1 (30 lines); hunks: -5,7 +5,7 @@ meta:; -262,6 +262,34 @@ strategy_overrides:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-14
+  date_updated: 2026-12-15
@@ -262,6 +262,34 @@ strategy_overrides:
+presets:
+  mi355x_agentic:
+    label: "Agentic: prefill graphs + probabilistic MTP drafts"
```

### PR #77136 - [Recipe] Qwen4-35B-A3B: add official FP8 on Hygon BW1100 144 GB

- Link: https://github.com/vllm-project/vllm/pull/77136
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/Qwen/Qwen4-35B-A3B.yaml`; associated commits `1264f0035539`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +58/-4, 118 patch lines available.

- `recipes/models/Qwen/Qwen4-35B-A3B.yaml` modified +58/-4 (62 lines); hunks: -5,7 +5,7 @@ meta:; -17,6 +17,9 @@ meta:

```diff
diff -- recipes/models/Qwen/Qwen4-35B-A3B.yaml
@@ -5,7 +5,7 @@ meta:
-  date_updated: 2026-12-15
+  date_updated: 2026-12-23
@@ -17,6 +17,9 @@ meta:
+    bw1100_144gb: fp8_hcu
+  supported_variants:
+    bw1100_144gb: [fp8_hcu]
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
