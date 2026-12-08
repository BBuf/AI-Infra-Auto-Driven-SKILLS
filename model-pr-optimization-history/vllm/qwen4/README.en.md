# vLLM Qwen4-35B-A3B release and serving protocols Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/Qwen/Qwen4-35B-A3B.yaml` | [#71737](https://github.com/vllm-project/vllm/pull/71737), [#71741](https://github.com/vllm-project/vllm/pull/71741), [#71760](https://github.com/vllm-project/vllm/pull/71760), [#72007](https://github.com/vllm-project/vllm/pull/72007), [#72211](https://github.com/vllm-project/vllm/pull/72211), [#72610](https://github.com/vllm-project/vllm/pull/72610) |
| `tests/renderers/test_qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/parser/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |
| `vllm/renderers/qwen4.py` | [#71659](https://github.com/vllm-project/vllm/pull/71659) |

## PR Coverage Summary

- Git timeline checked through [b57e6c4dfb6b](https://github.com/vllm-project/vllm/commit/b57e6c4dfb6b6ecdb7358efb406ebf55f64bd2e9) on 2026-12-08
- Git-traced PRs: 7
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 7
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

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
