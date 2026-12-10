# SGLang Qwen4-35B-A3B release and serving protocols Model PR Optimization History

A [worked H200 profiler example](../../../skills/llm-torch-profiler-analysis/examples/qwen4-ple/README.md) checks how the released FP8 checkpoint dispatches the packed per-layer embedding convolution in prefill and decode.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55206](https://github.com/sgl-project/sglang/pull/55206), [#55211](https://github.com/sgl-project/sglang/pull/55211), [#55222](https://github.com/sgl-project/sglang/pull/55222) |
| `docs/src/snippets/configs/Qwen/qwen4.jsx` | [#55185](https://github.com/sgl-project/sglang/pull/55185), [#55188](https://github.com/sgl-project/sglang/pull/55188), [#55222](https://github.com/sgl-project/sglang/pull/55222) |
| `python/sglang/srt/function_call/qwen4_detector.py` | [#55676](https://github.com/sgl-project/sglang/pull/55676) |
| `test/registered/unit/configs/test_qwen4_config.py` | [#55674](https://github.com/sgl-project/sglang/pull/55674) |
| `test/registered/unit/parser/test_qwen4_content_format.py` | [#55675](https://github.com/sgl-project/sglang/pull/55675) |

## PR Coverage Summary

- Git timeline checked through [1e14b05c1741](https://github.com/sgl-project/sglang/commit/1e14b05c174142c087e2c88ffc2545c8e673112c) on 2026-12-08
- Git-traced PRs: 8
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 8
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

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
