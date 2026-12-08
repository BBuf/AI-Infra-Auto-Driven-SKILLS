# TokenSpeed Qwen4-35B-A3B release and serving protocols Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/recipes/qwen4.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) |
| `test/runtime/test_qwen4_moe.py` | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |

## PR Coverage Summary

- Git timeline checked through [8573652c428e](https://github.com/lightseekorg/tokenspeed/commit/8573652c428e41d8c5c735fe502534092c20108c) on 2026-12-08
- Git-traced PRs: 3
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 3
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) | merged | feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints | `test/runtime/test_qwen4_moe.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/mha.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/qwen4.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/qwen4.md` |

## Per-PR Diff Audit Cards

### PR #4147 - feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints

- Status/date: merged / 2026-12-04T01:29:39Z

The TokenSpeed registry accepts the released MoE text and multimodal architecture names and maps their weights onto the experimental implementation. QSA K/V can store packed E2M1 with one E4M3 scale per 16 head elements. Check text and multimodal config loading, PLE placement, and cache layout (FlatKV inline versus separate scale planes) independently.

`"Qwen4MoeForCausalLM": Qwen4MoeTextConfig,` · [Changed source: `python/tokenspeed/runtime/configs/qwen4_exp_config.py`](https://github.com/lightseekorg/tokenspeed/blob/c9730a2092ca1f995bb76ee9679d23984b02a7d3/python/tokenspeed/runtime/configs/qwen4_exp_config.py) · [Full patch, 8,007 lines, 56 files, +5688/−400](https://github.com/lightseekorg/tokenspeed/pull/4147/files)

### PR #4278 - docs: refactor user guides and navigation

- Status/date: merged / 2026-12-06T09:55:40Z

The guide refactor puts Qwen4's serving instructions at a dedicated model recipe. NVIDIA FP8 and BF16 commands choose different MoE backends, and the AMD path calls for Quark-packed experts while the rest of the checkpoint remains BF16. Inspect the selected recipe and issue its readiness request before using a launch example as deployment evidence.

`--model Qwen/Qwen4-35B-A3B-FP8` · [Changed source: `docs/recipes/qwen4.md`](https://github.com/lightseekorg/tokenspeed/blob/ceb785fa68af40c1a1b772a17ed2d881f3cbd17c/docs/recipes/qwen4.md) · [Full patch, 27,222 lines, 115 files, +14361/−8686](https://github.com/lightseekorg/tokenspeed/pull/4278/files)

### PR #4298 - docs: select hardware in each model recipe to generate its launch command

- Status/date: merged / 2026-12-07T02:16:59Z

The guide replaces static Qwen4 examples with a hardware-aware builder that emits the launch command and a verification request. A device without a recipe is unavailable in the selector. Reproduce the resolved hardware/precision combination and check gateway readiness rather than copying an older generic block.

`<RecipeBuilder :models="['qwen4']" />` · [Changed source: `docs/recipes/qwen4.md`](https://github.com/lightseekorg/tokenspeed/blob/82ee387c1597f51e2f23d9b72dc96501facb66aa/docs/recipes/qwen4.md) · [Full patch, 3,843 lines, 25 files, +810/−1708](https://github.com/lightseekorg/tokenspeed/pull/4298/files)

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
