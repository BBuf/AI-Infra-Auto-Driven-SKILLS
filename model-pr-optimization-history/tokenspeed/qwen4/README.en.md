# TokenSpeed Qwen4-35B-A3B release and serving protocols Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/recipes/qwen4.md` | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278), [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298), [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829), [#4834](https://github.com/lightseekorg/tokenspeed/pull/4834), [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846), [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847), [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) |
| `test/runtime/test_qwen4_moe.py` | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 8
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 8
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#4147](https://github.com/lightseekorg/tokenspeed/pull/4147) | merged | feat(qwen4): support NVFP4 QSA KV cache and MoE checkpoints | `test/runtime/test_qwen4_moe.py`, `python/tokenspeed/runtime/configs/qwen4_exp_config.py`, `python/tokenspeed/runtime/layers/attention/kv_cache/mha.py` |
| 2026-12-06 | [#4278](https://github.com/lightseekorg/tokenspeed/pull/4278) | merged | docs: refactor user guides and navigation | `docs/recipes/qwen4.md` |
| 2026-12-07 | [#4298](https://github.com/lightseekorg/tokenspeed/pull/4298) | merged | docs: select hardware in each model recipe to generate its launch command | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4829](https://github.com/lightseekorg/tokenspeed/pull/4829) | merged | docs(recipes): state shared builder and MI355X guidance once | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4834](https://github.com/lightseekorg/tokenspeed/pull/4834) | merged | docs(recipes): spell model names as their publishers do | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4846](https://github.com/lightseekorg/tokenspeed/pull/4846) | merged | docs(recipes): restructure the model recipes and state shared guidance once | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4847](https://github.com/lightseekorg/tokenspeed/pull/4847) | merged | docs(recipes): use Hub model IDs instead of placeholder paths | `docs/recipes/qwen4.md` |
| 2026-12-18 | [#4871](https://github.com/lightseekorg/tokenspeed/pull/4871) | merged | docs: align page titles and headings | `docs/recipes/qwen4.md` |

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

### PR #4829 - docs(recipes): state shared builder and MI355X guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4829
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/qwen4.md`; associated commits `f9ac72de89a3`
- Generated inventory (not a manual audit): GitHub files API, 20 files, +168/-444, 1022 patch lines available.

- `docs/recipes/qwen4.md` modified +1/-7 (8 lines); hunks: -8,7 +8,6 @@ on AMD.; -21,15 +20,10 @@ TokenSpeed enables Host KVStore by default.

```diff
diff -- docs/recipes/qwen4.md
@@ -8,7 +8,6 @@ on AMD.
-- Make the `curl` command available for the readiness checks.
@@ -21,15 +20,10 @@ TokenSpeed enables Host KVStore by default.
-Select your hardware and a configuration. The builder prints the launch
-command and the request that verifies the server. Hardware without a command
-for this model is unavailable.
+Select your hardware and a configuration.
```

### PR #4834 - docs(recipes): spell model names as their publishers do

- Link: https://github.com/lightseekorg/tokenspeed/pull/4834
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/qwen4.md`; associated commits `a790ae4308b3`
- Generated inventory (not a manual audit): GitHub files API, 18 files, +74/-74, 472 patch lines available.

- `docs/recipes/qwen4.md` modified +1/-1 (2 lines); hunks: -46,7 +46,7 @@ the checkpoint:

```diff
diff -- docs/recipes/qwen4.md
@@ -46,7 +46,7 @@ the checkpoint:
-   [Qwen3.8 Flash Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
+   [Qwen3.8-Flash-Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
```

### PR #4846 - docs(recipes): restructure the model recipes and state shared guidance once

- Link: https://github.com/lightseekorg/tokenspeed/pull/4846
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/qwen4.md`; associated commits `6960df73ab3f`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1340/-1829, 3770 patch lines available.

- `docs/recipes/qwen4.md` modified +22/-32 (54 lines); hunks: -1,56 +1,46

```diff
diff -- docs/recipes/qwen4.md
@@ -1,56 +1,46 @@
-<a id="qwen4"></a>
-Serve Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with MXFP4 weights
-on AMD.
+This recipe serves Qwen4-35B-A3B with FP8 or BF16 weights on NVIDIA, or with
+MXFP4 weights on AMD.
-## Prerequisites
```

### PR #4847 - docs(recipes): use Hub model IDs instead of placeholder paths

- Link: https://github.com/lightseekorg/tokenspeed/pull/4847
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/qwen4.md`; associated commits `af2b801c532d`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +41/-43, 168 patch lines available.

- `docs/recipes/qwen4.md` modified +4/-9 (13 lines); hunks: -31,15 +31,10 @@ The host KV cache is on by default.

```diff
diff -- docs/recipes/qwen4.md
@@ -31,15 +31,10 @@ The host KV cache is on by default.
-The command starts one replica with `--tensor-parallel-size 1`. Before you
-launch it, prepare the checkpoint:
-1. Quantize the routed and shared experts to MXFP4 with AMD Quark, using the
-   same quantization layout as the
-   [Qwen3.8-Flash-Next AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4).
-   Keep the rest of the checkpoint, including the MTP layer, in BF16.
```

### PR #4871 - docs: align page titles and headings

- Link: https://github.com/lightseekorg/tokenspeed/pull/4871
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/recipes/qwen4.md`; associated commits `982a635a2885`
- Generated inventory (not a manual audit): GitHub files API, 38 files, +68/-46, 460 patch lines available.

- `docs/recipes/qwen4.md` modified +1/-1 (2 lines); hunks: -7,7 +7,7 @@ MXFP4 weights on AMD.

```diff
diff -- docs/recipes/qwen4.md
@@ -7,7 +7,7 @@ MXFP4 weights on AMD.
-  instructions, see [Getting started](../guides/getting-started.md).
+  instructions, see [Get started with TokenSpeed](../guides/getting-started.md).
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
