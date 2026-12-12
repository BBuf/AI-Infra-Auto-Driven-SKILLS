# SGLang Qwen4-35B-A3B release and serving protocols Model PR Optimization History

A [worked H200 profiler example](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md) checks how the released FP8 checkpoint dispatches the packed per-layer embedding convolution in prefill and decode.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55206](https://github.com/sgl-project/sglang/pull/55206), [#55211](https://github.com/sgl-project/sglang/pull/55211), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497) |
| `docs/src/snippets/configs/Qwen/qwen4.jsx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55222](https://github.com/sgl-project/sglang/pull/55222), [#55243](https://github.com/sgl-project/sglang/pull/55243), [#56240](https://github.com/sgl-project/sglang/pull/56240), [#56497](https://github.com/sgl-project/sglang/pull/56497) |
| `python/sglang/srt/function_call/qwen4_detector.py` | [#55676](https://github.com/sgl-project/sglang/pull/55676) |
| `test/registered/unit/configs/test_qwen4_config.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `test/registered/unit/parser/test_qwen4_content_format.py` | [#55675](https://github.com/sgl-project/sglang/pull/55675) |

## PR Coverage Summary

- Git timeline checked through [c062b3f132ff](https://github.com/sgl-project/sglang/commit/c062b3f132ff57d21990a5b62f0f9f336ebe11a2) on 2026-12-12
- Git-traced PRs: 11
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 11
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#55185](https://github.com/sgl-project/sglang/pull/55185) | merged | [Doc] cookbook: Add Qwen4-35B-A3B cookbook | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json` |
| 2026-12-04 | [#55211](https://github.com/sgl-project/sglang/pull/55211) | merged | [Fix] cookbook: Fix the Qwen4-35B-A3B cookbook checks on main after #55185 | `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B.json` |
| 2026-12-04 | [#55188](https://github.com/sgl-project/sglang/pull/55188) | merged | [Doc] cookbook: Verify Qwen4 FP8 on M890 and disable it on 810E | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-04 | [#55206](https://github.com/sgl-project/sglang/pull/55206) | merged | [Doc] cookbook: Fix Qwen4 source installation | `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-05 | [#55222](https://github.com/sgl-project/sglang/pull/55222) | merged | [Doc] cookbook: Use --reasoning-parser auto and --tool-call-parser auto for Qwen4-35B-A3B | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `python/sglang/cli/_commands/Qwen--Qwen4-35B-A3B-FP8.json` |
| 2026-12-07 | [#55674](https://github.com/sgl-project/sglang/pull/55674) | merged | [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp | `test/registered/unit/configs/test_qwen4_config.py`, `python/sglang/srt/configs/qwen4_exp.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#55676](https://github.com/sgl-project/sglang/pull/55676) | merged | [Feat] function_call: Add the Qwen4 tool-call detector | `test/registered/unit/function_call/test_qwen4_detector.py`, `python/sglang/srt/function_call/qwen4_detector.py` |
| 2026-12-07 | [#55675](https://github.com/sgl-project/sglang/pull/55675) | merged | [Feat] parser: Add the Qwen4 reasoning parser and template detection | `test/registered/unit/parser/test_qwen4_content_format.py`, `python/sglang/srt/parser/reasoning_parser.py`, `python/sglang/srt/entrypoints/openai/protocol.py` |
| 2026-12-08 | [#55243](https://github.com/sgl-project/sglang/pull/55243) | merged | [Doc] [AMD] cookbook: Fix the Qwen4-35B-A3B AMD image tag and Docker launch notes | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-09 | [#56497](https://github.com/sgl-project/sglang/pull/56497) | merged | [Doc] [NPU] cookbook: add qwen4 cookbook for npu | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |
| 2026-12-09 | [#56240](https://github.com/sgl-project/sglang/pull/56240) | merged | [Doc] cookbook: Use 32 resident experts and the decode CUDA graph in the Qwen4-35B-A3B 16 GB recipe | `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` |

## Per-PR Diff Audit Cards

### PR #55185 - [Doc] cookbook: Add Qwen4-35B-A3B cookbook

- Status/date: merged / 2026-12-04T02:09:49Z

The first Qwen4-35B-A3B cookbook ties model precision, hardware and strategy to generated launch commands and dedicated images. It documents separate accelerator backends and an experimental paged-experts path for limited VRAM. Inspect the exact generated variant and GPU count before reusing a reported result.

`docker pull lmsysorg/sglang:qwen4` · [Changed source: `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`](https://github.com/sgl-project/sglang/blob/41b48d9d3fe649504e75db5e59033cb7cecb669b/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) · [Full patch, 2,456 lines, 12 files, +2307/−21](https://github.com/sgl-project/sglang/pull/55185/files)

### PR #55211 - [Fix] cookbook: Fix the Qwen4-35B-A3B cookbook checks on main after #55185

- Status/date: merged / 2026-12-04T03:42:43Z

The cookbook landed before the same parser names existed on main. Its admission tests identify the affected BF16, FP8 and NVFP4 recipe sets and the exporter refreshes CLI command snapshots, including MI350X entries. Check commands produced by the Guide against the parser set of the selected build.

`"Qwen/Qwen4-35B-A3B-FP8": None,  # every recipe` · [Changed source: `test/registered/unit/cli/test_serve_backends.py`](https://github.com/sgl-project/sglang/blob/874127ea149a007be8c6e391ee7b79937793964e/test/registered/unit/cli/test_serve_backends.py) · [Full patch, 73 lines, 5 files, +13/−9](https://github.com/sgl-project/sglang/pull/55211/files)

### PR #55188 - [Doc] cookbook: Verify Qwen4 FP8 on M890 and disable it on 810E

- Status/date: merged / 2026-12-04T06:15:34Z

The PPU selector previously implied equivalent FP8 support for M890 and 810E. The cookbook and command generator now expose verified M890 FP8 and disable 810E FP8; BF16 remains available on both. Exercise the precision selector per device and inspect the generated command.

`disableReason: "The 810E FP8 recipe is not offered until verified."` · [Changed source: `docs/src/snippets/configs/Qwen/qwen4.jsx`](https://github.com/sgl-project/sglang/blob/0f2576c7873a47e5e1d0dd510f67d1ffbee6ad26/docs/src/snippets/configs/Qwen/qwen4.jsx) · [Full patch, 94 lines, 2 files, +8/−28](https://github.com/sgl-project/sglang/pull/55188/files)

### PR #55206 - [Doc] cookbook: Fix Qwen4 source installation

- Status/date: merged / 2026-12-04T06:19:20Z

The initial cookbook contained an unresolved PR number. This revision pins its day-zero source instructions to the actual support proposal and checks out the fetched revision. Record the resulting SHA when recreating that historical build; later main contains separately merged configuration and parser changes.

`git fetch origin refs/pull/55182/head` · [Changed source: `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`](https://github.com/sgl-project/sglang/blob/0179a48e23e934b0d3f9cee39162f39e7a252dba/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) · [Full patch, 21 lines, 1 files, +3/−3](https://github.com/sgl-project/sglang/pull/55206/files)

### PR #55222 - [Doc] cookbook: Use --reasoning-parser auto and --tool-call-parser auto for Qwen4-35B-A3B

- Status/date: merged / 2026-12-05T07:41:41Z

Qwen4 recipes now ask the server to detect reasoning and tool parsers from its loaded template. The cookbook, command generator and serialized CLI commands use the same flags. Validate explicit off/normal thinking and a streaming tool response on a build with matching auto detection.

`{ id: "reasoning", label: "Reasoning Parser", flag: "--reasoning-parser auto" },` · [Changed source: `docs/src/snippets/configs/Qwen/qwen4.jsx`](https://github.com/sgl-project/sglang/blob/f05567e4cf5a655aa3b903432426b3534eadc524/docs/src/snippets/configs/Qwen/qwen4.jsx) · [Full patch, 747 lines, 6 files, +141/−146](https://github.com/sgl-project/sglang/pull/55222/files)

### PR #55674 - [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp

- Status/date: merged / 2026-12-07T22:34:16Z

Public dense and MoE checkpoint types use different architecture names from the experimental runtime. Normalize architecture and nested text/vision configuration on a copy, retain the source model type, and clear absent experts for dense checkpoints. The config regression checks both aliases; layernorm sequence parallelism is rejected for dense variants.

`normalized = copy.deepcopy(config_dict)` · [Changed source: `python/sglang/srt/configs/qwen4_exp.py`](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/python/sglang/srt/configs/qwen4_exp.py) · [Full patch, 383 lines, 6 files, +232/−10](https://github.com/sgl-project/sglang/pull/55674/files)

### PR #55676 - [Feat] function_call: Add the Qwen4 tool-call detector

- Status/date: merged / 2026-12-07T22:48:12Z

Qwen4 emits function headers and named parameter blocks inside the tool-call envelope. The detector reconstructs streaming boundaries, uses the declared parameter schema for scalar coercion, and distinguishes a truncated output from a malformed closed call. Test split headers, string values resembling numbers and mixed normal text.

`_PARAMETER_OPEN = "<parameter="` · [Changed source: `python/sglang/srt/function_call/qwen4_detector.py`](https://github.com/sgl-project/sglang/blob/234d7324dd2136e4ec061e98d3a912608063fcd6/python/sglang/srt/function_call/qwen4_detector.py) · [Full patch, 2,723 lines, 7 files, +2642/−0](https://github.com/sgl-project/sglang/pull/55676/files)

### PR #55675 - [Feat] parser: Add the Qwen4 reasoning parser and template detection

- Status/date: merged / 2026-12-07T22:49:02Z

The template can put the opening think tag in the prompt itself. The Qwen4 detector separates reasoning at the closing delimiter in incremental and complete output and handles the disabled-thinking template. The request protocol maps off to the none tier. Check a split delimiter plus tool markup appearing inside the thinking text.

`class Qwen4ReasoningDetector(BaseReasoningFormatDetector):` · [Changed source: `python/sglang/srt/parser/reasoning_parser.py`](https://github.com/sgl-project/sglang/blob/3529043266d40a137ab6b031a0f20283f031e430/python/sglang/srt/parser/reasoning_parser.py) · [Full patch, 621 lines, 9 files, +428/−7](https://github.com/sgl-project/sglang/pull/55675/files)

### PR #55243 - [Doc] [AMD] cookbook: Fix the Qwen4-35B-A3B AMD image tag and Docker launch notes

- Link: https://github.com/sgl-project/sglang/pull/55243
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`; associated commits `9dc135a26601`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +5/-4, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2 (4 lines); hunks: -87,8 +87,8 @@ export const config = {; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2 (5 lines); hunks: -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4; -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE....
- Code diff details:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2 (4 lines); hunks: -87,8 +87,8 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2 (5 lines); hunks: -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4; -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -87,8 +87,8 @@ export const config = {
-    mi350x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4",
-    mi355x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4",
+    mi350x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4",
+    mi355x:      "lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4",
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -39,7 +39,7 @@ docker pull lmsysorg/sglang:qwen4
-docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-qwen4
+docker pull lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4
@@ -141,11 +141,12 @@ The approximate checkpoint weight sizes, including the PLE embedding table, are
-- **AITER stack.** The recipe sets `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, and `AITER_ONLINE_TUNE=0`, plus `--attention-backend aiter` and
+- **AITER stack.** The recipe sets `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `AITER_FLYDSL_FORCE=1`, `AITER_ONLINE_TUNE=0`, and `HSA_COREDUMP_PATTERN=/dev/null`, pl
+- **Launching the image.** [Install → Method 3: Using Docker](../../../docs/get-started/install#method-3-using-docker) covers NVIDIA hosts (`--gpus all`). On AMD, copy the **Docke
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +2/-2; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +3/-2
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56497 - [Doc] [NPU] cookbook: add qwen4 cookbook for npu

- Link: https://github.com/sgl-project/sglang/pull/56497
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`; associated commits `9cf3bf5923c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +285/-4, 355 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1 (250 lines); hunks: -13,6 +13,7 @@ export const config = {; -30,14 +31,31 @@ export const config = {; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3 (39 lines); hunks: -11,7 +11,7 @@ tag: NEW; -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliy....
- Code diff details:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1 (250 lines); hunks: -13,6 +13,7 @@ export const config = {; -30,14 +31,31 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3 (39 lines); hunks: -11,7 +11,7 @@ tag: NEW; -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliy...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -13,6 +13,7 @@ export const config = {
+    "a5", "a3",
@@ -30,14 +31,31 @@ export const config = {
+    { label: "Ascend NPU",    items: ["a5", "a3"] },
-  runModes: (s) => s.quant === "nvfp4" || ["m890", "810e"].includes(s.hw)
+  // Ascend NPU is also Python-only and points at the PR checkouts below.
+  runModes: (s) => s.quant === "nvfp4" || ["m890", "810e", "a5", "a3"].includes(s.hw)
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -11,7 +11,7 @@ tag: NEW
-For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The **Python** and **Docker** tabs match the toggle in the
+For all methods and hardware platforms, see the [official SGLang installation guide](../../../docs/get-started/install). The **Python** and **Docker** tabs match the toggle in the
@@ -52,11 +52,44 @@ Use the PPU image `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-
+<Tab title="Ascend NPU (A5 / A3)">
+The steps below set up **A5**. The **A3** recipe is in progress and depends on changes that are not upstream yet; see the [tracking issue](https://github.com/sgl-project/sglang/is
+Apply [PR #55182](https://github.com/sgl-project/sglang/pull/55182) and [PR #54155](https://github.com/sgl-project/sglang/pull/54155) to one SGLang branch, and build [`sgl-kernel-
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +249/-1; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +36/-3
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56240 - [Doc] cookbook: Use 32 resident experts and the decode CUDA graph in the Qwen4-35B-A3B 16 GB recipe

- Link: https://github.com/sgl-project/sglang/pull/56240
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`, `docs/src/snippets/configs/Qwen/qwen4.jsx`; associated commits `adf6ab68c080`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +8/-4, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2 (3 lines); hunks: -1226,7 +1226,7 @@ export const config = {; -1243,7 +1243,6 @@ export const config = {; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2 (9 lines); hunks: -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated token....
- Code diff details:
  - `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2 (3 lines); hunks: -1226,7 +1226,7 @@ export const config = {; -1243,7 +1243,6 @@ export const config = {
  - `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2 (9 lines); hunks: -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated token...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/Qwen/qwen4.jsx
@@ -1226,7 +1226,7 @@ export const config = {
-        "--paged-experts-num-resident 30",
+        "--paged-experts-num-resident 32",
@@ -1243,7 +1243,6 @@ export const config = {
-        "--cuda-graph-backend-decode disabled",
diff -- docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx
@@ -236,9 +236,14 @@ End-to-end output throughput divides 10,240 generated tokens by total elapsed ti
-The command keeps 30 of 256 routed experts per layer on the GPU. The backing store for the experts has a 24 GiB host RAM budget. The PLE embedding, the rest of the server, and the
+The command keeps 32 of 256 routed experts per layer on the GPU. The backing store for the experts has a 24 GiB host RAM budget. The PLE embedding, the rest of the server, and the
-**Preliminary performance.** On one 96 GB RTX PRO 6000, an earlier NVFP4 checkpoint with the same 30 resident experts reached **101.62 tok/s median decode** after the first output
+**Measured on an RTX PRO 6000.** On December 8, 2026, this command ran on one 96 GB RTX PRO 6000 with `RadixArk/Qwen4-35B-A3B-NVFP4` and the `lmsysorg/sglang:qwen4` image. The run
+- **32 resident experts with the decode CUDA graph enabled** (this command): **98–99 tok/s median decode** (99.5 and 98.2 tok/s in the two passes). Of the 24 requests, 23 ran at 8
+- **30 resident experts with `--cuda-graph-backend-decode disabled`** (the earlier version of this command): 12.9–20.4 tok/s across 19 requests from the same prompts. GPU memory p
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/Qwen/qwen4.jsx` modified +1/-2; `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` modified +7/-2
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/Qwen/qwen4.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
