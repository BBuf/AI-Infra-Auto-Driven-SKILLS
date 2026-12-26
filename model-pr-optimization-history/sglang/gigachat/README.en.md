# SGLang GigaChat 3.5/4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cards/providers/gigachat-dark.svg` | [#61350](https://github.com/sgl-project/sglang/pull/61350) |
| `docs/cards/providers/gigachat-light.svg` | [#61350](https://github.com/sgl-project/sglang/pull/61350) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` | [#50613](https://github.com/sgl-project/sglang/pull/50613), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` | [#41118](https://github.com/sgl-project/sglang/pull/41118), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `docs/src/snippets/configs/ai-sage/gigachat4.jsx` | [#50613](https://github.com/sgl-project/sglang/pull/50613), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/ai-sage--GigaChat4-708B-A41B.json` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40971](https://github.com/sgl-project/sglang/pull/40971) |
| `python/sglang/srt/arg_groups/model_overrides/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/configs/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/configs/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/function_call/gigachat35_detector.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189) |
| `python/sglang/srt/function_call/gigachat3_detector.py` | [#14765](https://github.com/sgl-project/sglang/pull/14765), [#19886](https://github.com/sgl-project/sglang/pull/19886) |
| `python/sglang/srt/function_call/gigachat4_detector.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat35.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40342](https://github.com/sgl-project/sglang/pull/40342), [#41252](https://github.com/sgl-project/sglang/pull/41252), [#41254](https://github.com/sgl-project/sglang/pull/41254), [#41438](https://github.com/sgl-project/sglang/pull/41438), [#41548](https://github.com/sgl-project/sglang/pull/41548), [#41549](https://github.com/sgl-project/sglang/pull/41549), [#41551](https://github.com/sgl-project/sglang/pull/41551), [#41553](https://github.com/sgl-project/sglang/pull/41553), [#41554](https://github.com/sgl-project/sglang/pull/41554), [#41555](https://github.com/sgl-project/sglang/pull/41555), [#41557](https://github.com/sgl-project/sglang/pull/41557), ... (24 total) |
| `python/sglang/srt/models/gigachat35_mtp.py` | [#29189](https://github.com/sgl-project/sglang/pull/29189), [#40342](https://github.com/sgl-project/sglang/pull/40342), [#41548](https://github.com/sgl-project/sglang/pull/41548), [#41549](https://github.com/sgl-project/sglang/pull/41549), [#41553](https://github.com/sgl-project/sglang/pull/41553), [#41554](https://github.com/sgl-project/sglang/pull/41554), [#41555](https://github.com/sgl-project/sglang/pull/41555), [#41750](https://github.com/sgl-project/sglang/pull/41750), [#41812](https://github.com/sgl-project/sglang/pull/41812), [#42481](https://github.com/sgl-project/sglang/pull/42481), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#48781](https://github.com/sgl-project/sglang/pull/48781), ... (13 total) |
| `python/sglang/srt/models/gigachat4.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat4_dflash2.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `python/sglang/srt/models/gigachat4_mtp.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |
| `test/registered/unit/function_call/test_gigachat4_detector.py` | [#50613](https://github.com/sgl-project/sglang/pull/50613) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 37
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 37
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-02-03 | [#14765](https://github.com/sgl-project/sglang/pull/14765) | merged | Gigachat 3 tool parser and tests | `python/sglang/srt/function_call/gigachat3_detector.py` |
| 2026-03-18 | [#19886](https://github.com/sgl-project/sglang/pull/19886) | merged | Add gigachat3.1 parser | `python/sglang/srt/function_call/gigachat3_detector.py` |
| 2026-09-21 | [#29189](https://github.com/sgl-project/sglang/pull/29189) | merged | [Feature] Gigachat 3.5 support | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-21 | [#40342](https://github.com/sgl-project/sglang/pull/40342) | merged | Deprecate the parallel getters the context answers, and ratchet them shut | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` |
| 2026-09-26 | [#41252](https://github.com/sgl-project/sglang/pull/41252) | merged | [Refactor] Choose prepare_attn / prepare_mlp steps and fused kernels at construction | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-26 | [#41254](https://github.com/sgl-project/sglang/pull/41254) | merged | [Refactor] Declare at construction the layers whose FFN completes its own reduction | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-27 | [#41438](https://github.com/sgl-project/sglang/pull/41438) | merged | [Refactor] Choose every layer's boundaries from declarations and remove the scatter-mode selection | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-29 | [#41118](https://github.com/sgl-project/sglang/pull/41118) | merged | [Docs] Add GigaChat 3.5 and GigaChat 3.5 Reasoning cookbook pages | `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` |
| 2026-09-29 | [#41548](https://github.com/sgl-project/sglang/pull/41548) | merged | [Refactor] Centralize decoder output access | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41549](https://github.com/sgl-project/sglang/pull/41549) | merged | [Refactor] Carry residual state across stage boundaries | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41551](https://github.com/sgl-project/sglang/pull/41551) | merged | [Refactor] Select reduction fusion at the consumer | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-29 | [#41553](https://github.com/sgl-project/sglang/pull/41553) | merged | [Refactor] Migrate specialized decoder and overlap boundaries | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41554](https://github.com/sgl-project/sglang/pull/41554) | merged | [Refactor] Retire the layer facade and simplify boundary internals | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41555](https://github.com/sgl-project/sglang/pull/41555) | merged | [Refactor] Rename the module to layer_boundary | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-29 | [#41557](https://github.com/sgl-project/sglang/pull/41557) | merged | [Refactor] Document layer boundary contracts and integration | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-30 | [#41750](https://github.com/sgl-project/sglang/pull/41750) | merged | [Refactor] Rename layer boundary protocols, contracts and helpers | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-30 | [#41751](https://github.com/sgl-project/sglang/pull/41751) | merged | [Refactor] Leave decoder stacks through final_norm(skip_empty=True) | `python/sglang/srt/models/gigachat35.py` |
| 2026-09-30 | [#41812](https://github.com/sgl-project/sglang/pull/41812) | merged | [Refactor] Drop model placement attributes and parameters nothing reads | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-09-30 | [#41816](https://github.com/sgl-project/sglang/pull/41816) | merged | [Refactor] Add make_pp_layers so models stop handing their PP position down | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-03 | [#42310](https://github.com/sgl-project/sglang/pull/42310) | merged | [Fix] GigaChat 3.5: apply the sandwich norms to the complete sums | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-04 | [#42480](https://github.com/sgl-project/sglang/pull/42480) | merged | [Fix] GigaChat 3.5: build the stage boundaries once | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-10-07 | [#42587](https://github.com/sgl-project/sglang/pull/42587) | merged | [Refactor] Select parallel groups for remaining model projections | `python/sglang/srt/models/gigachat35.py` |
| 2026-10-10 | [#43460](https://github.com/sgl-project/sglang/pull/43460) | merged | [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build | `python/sglang/srt/models/gigachat35.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/gigachat35.py` |
| 2026-11-26 | [#50613](https://github.com/sgl-project/sglang/pull/50613) | merged | [Feat] gigachat4: Add GigaChat 4 support | `docs/src/snippets/configs/ai-sage/gigachat4.jsx`, `python/sglang/srt/models/gigachat4.py`, `python/sglang/srt/models/gigachat4_dflash2.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/gigachat35.py` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` |
| 2026-12-25 | [#61350](https://github.com/sgl-project/sglang/pull/61350) | merged | [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG | `docs/cards/providers/gigachat-dark.svg`, `docs/cards/providers/gigachat-light.svg` |

## Per-PR Diff Audit Cards

### PR #14765 - Gigachat 3 tool parser and tests

- Link: https://github.com/sgl-project/sglang/pull/14765
- Status/date: merged / 2026-02-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gigachat3_detector.py`; associated commits `74f716dbd711`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +718/-1, 754 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: GigaChat3Detector, __init__, has_tool_call, detect_and_parse, touching `GigaChat3Detector, __init__, has_tool_call`.
- Code diff details:
  - `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: GigaChat3Detector, __init__, has_tool_call, detect_and_parse
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gigachat3_detector.py
@@ -0,0 +1,209 @@
+import json
+import logging
+import re
+from typing import List
+from sglang.srt.entrypoints.openai.protocol import Tool
+from sglang.srt.function_call.base_format_detector import BaseFormatDetector
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gigachat3_detector.py` added +209/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gigachat3_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19886 - Add gigachat3.1 parser

- Link: https://github.com/sgl-project/sglang/pull/19886
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gigachat3_detector.py`; associated commits `30a35ecd9022`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +135/-13, 194 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13 (19 lines); hunks: -14,12 +14,12; -45,7 +45,7 @@ def __init__(self) -> None:; symbols: __init__, has_tool_call, detect_and_parse, parse_streaming_increment, touching `__init__, has_tool_call, detect_and_parse`.
- Code diff details:
  - `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13 (19 lines); hunks: -14,12 +14,12; -45,7 +45,7 @@ def __init__(self) -> None:; symbols: __init__, has_tool_call, detect_and_parse, parse_streaming_increment
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gigachat3_detector.py
@@ -14,12 +14,12 @@
-    r"function call<\|role_sep\|>\n(.*)",
+    r"(?:function call<\|role_sep\|>\n|<\|function_call\|>)(.*)",
-    r"^(.*?)<\|message_sep\|>",
+    r"^(.*?)(?:<\|message_sep\|>|<\|function_call\|>)",
@@ -45,7 +45,7 @@ def __init__(self) -> None:
-        return "function call<|role_sep|>\n" in text
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gigachat3_detector.py` modified +6/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gigachat3_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29189 - [Feature] Gigachat 3.5 support

- Link: https://github.com/sgl-project/sglang/pull/29189
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/function_call/gigachat35_detector.py`, `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `b63f8416b3b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +1366/-7, 1529 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: GigaChat35GatedRMSNorm, __init__, _norm_gate, forward, touching `GigaChat35GatedRMSNorm, __init__, _norm_gate`; `python/sglang/srt/configs/gigachat35.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: GigaChat35Config, __init__, _resolve_layer_types, layers_block_type, touching `GigaChat35Config, __init__, _resolve_layer_types`; `python/sglang/srt/models/gigachat35_mtp.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: GigaChat35ModelNextN, __init__, forward, GigaChat35ForCausalLMNextN, touching `GigaChat35ModelNextN, __init__, forward`; `python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector, __init__, touching `_strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` added +668/-0 (668 lines); hunks: -0,0 +1,668; symbols: GigaChat35GatedRMSNorm, __init__, _norm_gate, forward
  - `python/sglang/srt/configs/gigachat35.py` added +252/-0 (252 lines); hunks: -0,0 +1,252; symbols: GigaChat35Config, __init__, _resolve_layer_types, layers_block_type
  - `python/sglang/srt/models/gigachat35_mtp.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: GigaChat35ModelNextN, __init__, forward, GigaChat35ForCausalLMNextN
  - `python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0 (151 lines); hunks: -0,0 +1,151; symbols: _strip_trailing_markers, _parse_gcml_invoke_body, GigaChat35Detector, __init__
  - `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` added +26/-0 (26 lines); hunks: -0,0 +1,26; symbols: _gigachat35_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -0,0 +1,668 @@
+"""GigaChat 3.5 model.
+GigaChat 3.5 is a DeepSeek-V3-style model (MLA attention + DeepSeek MoE) with a
+*hybrid* attention stack: most layers use a Qwen3-Next Gated-Delta-Net (GDN)
+linear-attention block, while a periodic subset use full MLA attention. On top of
+the DeepSeek base it adds:
+  * gated RMSNorm (optionally zero-centered) with a low-rank gating bottleneck,
diff -- python/sglang/srt/configs/gigachat35.py
@@ -0,0 +1,252 @@
+from __future__ import annotations
+from typing import Optional
+import torch
+from transformers.configuration_utils import PretrainedConfig
+from sglang.srt.configs.mamba_utils import (
+    Mamba2CacheParams,
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -0,0 +1,214 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` added +668/-0; `python/sglang/srt/configs/gigachat35.py` added +252/-0; `python/sglang/srt/models/gigachat35_mtp.py` added +214/-0; `python/sglang/srt/function_call/gigachat35_detector.py` added +151/-0; `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` added +26/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/configs/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40342 - Deprecate the parallel getters the context answers, and ratchet them shut

- Link: https://github.com/sgl-project/sglang/pull/40342
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `73f071db52e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +935/-503, 2464 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -515,7 +514,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -140,7 +139,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -515,7 +514,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2 (3 lines); hunks: -18,7 +18,6; -140,7 +139,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -23,7 +23,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -515,7 +514,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
@@ -605,7 +604,7 @@ def __init__(
-        self.pp_group = get_pp_group()
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,7 +18,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -140,7 +139,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +2/-3; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- Link: https://github.com/sgl-project/sglang/pull/40971
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`; associated commits `f766397f2eda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +256/-1199, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/gigachat35.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for gigachat35.
-Architectures: GigaChat35ForCausalLM, GigaChat35ForCausalLMNextN.
-"""
+"""Config-time override declarations for gigachat35."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/gigachat35.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41252 - [Refactor] Choose prepare_attn / prepare_mlp steps and fused kernels at construction

- Link: https://github.com/sgl-project/sglang/pull/41252
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `8fc3ce48da1c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +744/-560, 1640 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +6/-2 (8 lines); hunks: -438,8 +438,12 @@ def __init__(; symbols: __init__, _is_layer_sparse, touching `__init__, _is_layer_sparse`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +6/-2 (8 lines); hunks: -438,8 +438,12 @@ def __init__(; symbols: __init__, _is_layer_sparse
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -438,8 +438,12 @@ def __init__(
-        self.layer_communicator.input_layernorm = attn_prepare_layernorm
-        self.layer_communicator.post_attention_layernorm = mlp_prepare_layernorm
+        # The communicator chooses its fused steps from its norms when built.
+        self.layer_communicator = self._build_layer_communicator(
+            input_layernorm=attn_prepare_layernorm,
+            post_attention_layernorm=mlp_prepare_layernorm,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41254 - [Refactor] Declare at construction the layers whose FFN completes its own reduction

- Link: https://github.com/sgl-project/sglang/pull/41254
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `35b369ebba2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +108/-124, 573 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +4/-11 (15 lines); hunks: -37,7 +37,7; -443,6 +443,7 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward, touching `__init__, _is_layer_sparse, forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +4/-11 (15 lines); hunks: -37,7 +37,7; -443,6 +443,7 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -37,7 +37,7 @@
-from sglang.srt.runtime_context import get_forward, get_parallel
+from sglang.srt.runtime_context import get_parallel
@@ -443,6 +443,7 @@ def __init__(
+            allow_deferred_ffn_reduction=False,
@@ -486,24 +487,16 @@ def forward(
-        mlp_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +4/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41438 - [Refactor] Choose every layer's boundaries from declarations and remove the scatter-mode selection

- Link: https://github.com/sgl-project/sglang/pull/41438
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `427c9e05c165`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +345/-1143, 2075 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -479,7 +479,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -479,7 +479,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -479,7 +479,9 @@ def forward(
-                layer_scatter_modes=self.layer_scatter_modes,
+                input_on_attention_tp_slices=(
+                    self.layer_communicator.input_on_attention_tp_slices
+                ),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41118 - [Docs] Add GigaChat 3.5 and GigaChat 3.5 Reasoning cookbook pages

- Link: https://github.com/sgl-project/sglang/pull/41118
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` and 6 files; associated commits `b95329a74d26`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +967/-0, 987 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0 (241 lines); hunks: -0,0 +1,241; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0 (44 lines); hunks: -0,0 +1,44.
- Code diff details:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0 (241 lines); hunks: -0,0 +1,241
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0 (234 lines); hunks: -0,0 +1,234
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0 (232 lines); hunks: -0,0 +1,232
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0 (44 lines); hunks: -0,0 +1,44
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` added +41/-0 (41 lines); hunks: -0,0 +1,41
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -0,0 +1,241 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+//
+// `{{MODEL_NAME}}` resolves to `modelNames` below (HF repo under the ai-sage org).
+// Sibling page: gigachat3.5.jsx. Keep the shared recipe flags in sync between the two configs.
+export const config = {
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -0,0 +1,234 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr` literals — engine injects them.
+//
+// `{{MODEL_NAME}}` resolves to `modelNames` below (HF repo under the ai-sage org).
+// Sibling page: gigachat3.5-reasoning.jsx. Keep the shared recipe flags in sync between the two configs.
+export const config = {
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -0,0 +1,232 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` added +241/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` added +234/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` added +232/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` added +44/-0; `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` added +41/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` added +162/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #41548 - [Refactor] Centralize decoder output access

- Link: https://github.com/sgl-project/sglang/pull/41548
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `6f72cc3b642c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +750/-298, 2013 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +7/-2 (9 lines); hunks: -561,8 +561,9 @@ def forward(; -580,6 +581,10 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2 (8 lines); hunks: -115,10 +115,14 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +7/-2 (9 lines); hunks: -561,8 +561,9 @@ def forward(; -580,6 +581,10 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2 (8 lines); hunks: -115,10 +115,14 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -561,8 +561,9 @@ def forward(
-            hidden_states = pp_proxy_tensors["hidden_states"]
-            residual = pp_proxy_tensors["residual"]
+            hidden_states, residual = self.layers[
+                self.start_layer
+            ].layer_communicator.from_pp(pp_proxy_tensors)
@@ -580,6 +581,10 @@ def forward(
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -115,10 +115,14 @@ def forward(
+        hidden_states, residual = self.decoder.layer_communicator.finish_layer_stack(
+            hidden_states, residual, forward_batch
+        )
-            hidden_states_before_norm = (
-                hidden_states if residual is None else hidden_states + residual
+            hidden_states_before_norm = self.decoder.layer_communicator.snapshot(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +7/-2; `python/sglang/srt/models/gigachat35_mtp.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41549 - [Refactor] Carry residual state across stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/41549
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `42f58b4da700`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +1599/-239, 3840 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -558,12 +559,12 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -106,7 +107,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-2 (5 lines); hunks: -24,6 +24,7; -558,12 +559,12 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -18,6 +18,7; -106,7 +107,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -24,6 +24,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -558,12 +559,12 @@ def forward(
-            residual = None
+            residual = residual_batch.start(forward_batch)
-            ].layer_communicator.from_pp(pp_proxy_tensors)
+            ].layer_communicator.from_pp(pp_proxy_tensors, forward_batch)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -106,7 +107,7 @@ def forward(
-        residual = None
+        residual = residual_batch.start(forward_batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-2; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41551 - [Refactor] Select reduction fusion at the consumer

- Link: https://github.com/sgl-project/sglang/pull/41551
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `acffb0d20d4e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +639/-396, 2029 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +6/-1 (7 lines); hunks: -584,7 +584,12 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +6/-1 (7 lines); hunks: -584,7 +584,12 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -584,7 +584,12 @@ def forward(
-        ].layer_communicator.finish_layer_stack(hidden_states, residual, forward_batch)
+        ].layer_communicator.finish_layer_stack(
+            hidden_states,
+            residual,
+            forward_batch,
+            preserve_declared=not self.pp_group.is_last_rank,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41553 - [Refactor] Migrate specialized decoder and overlap boundaries

- Link: https://github.com/sgl-project/sglang/pull/41553
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `9b89b9623025`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +1727/-2035, 6935 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +31/-45 (76 lines); hunks: -24,6 +24,7; -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):; symbols: GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm, __init__, touching `GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm`; `python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13 (22 lines); hunks: -82,7 +82,7 @@ def forward(; -107,28 +107,24 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +31/-45 (76 lines); hunks: -24,6 +24,7; -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):; symbols: GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm, __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13 (22 lines); hunks: -82,7 +82,7 @@ def forward(; -107,28 +107,24 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -24,6 +24,7 @@
+from sglang.srt.layers.communicator.output import OutputTransform
@@ -133,7 +134,7 @@ class GigaChat35PassthroughNorm(nn.Module):
-    LayerCommunicator's prepare-step bookkeeping still works.
+    attention boundary receives the folded residual.
@@ -153,10 +154,10 @@ def forward(
-    Replaces the LayerCommunicator's ``post_attention_layernorm`` slot so the
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -82,7 +82,7 @@ def forward(
-    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
+    ) -> torch.Tensor:
@@ -107,28 +107,24 @@ def forward(
-        residual = residual_batch.start(forward_batch)
-        hidden_states, residual = self.decoder(
+        residual_batch.start(forward_batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +31/-45; `python/sglang/srt/models/gigachat35_mtp.py` modified +9/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41554 - [Refactor] Retire the layer facade and simplify boundary internals

- Link: https://github.com/sgl-project/sglang/pull/41554
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `701213c867a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +3076/-6027, 13073 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -583,7 +583,7 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -115,7 +115,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -583,7 +583,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -115,7 +115,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -583,7 +583,7 @@ def forward(
-        hidden_states = residual_batch.finish(hidden_states, forward_batch)
+        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -115,7 +115,7 @@ def forward(
-        hidden_states = residual_batch.finish(hidden_states, forward_batch)
+        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41555 - [Refactor] Rename the module to layer_boundary

- Link: https://github.com/sgl-project/sglang/pull/41555
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `de9f850b36db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 124 files, +810/-803, 4630 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +10/-10 (20 lines); hunks: -23,9 +23,9; -441,7 +441,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +10/-10 (20 lines); hunks: -23,9 +23,9; -441,7 +441,7 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -23,9 +23,9 @@
-from sglang.srt.layers.communicator import get_attn_tp_context
-from sglang.srt.layers.communicator.output import OutputTransform
-from sglang.srt.layers.communicator.residual import batch as residual_batch
+from sglang.srt.layers.layer_boundary import get_attn_tp_context
+from sglang.srt.layers.layer_boundary.output import OutputTransform
+from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,7 +18,7 @@
-from sglang.srt.layers.communicator.residual import batch as residual_batch
+from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +10/-10; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41557 - [Refactor] Document layer boundary contracts and integration

- Link: https://github.com/sgl-project/sglang/pull/41557
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `6dad1524901d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +966/-137, 1652 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -440,7 +440,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-1 (2 lines); hunks: -440,7 +440,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -440,7 +440,7 @@ def __init__(
-        # The communicator chooses its fused steps from its norms when built.
+        # The stage boundaries choose their fused steps from their norms when built.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41750 - [Refactor] Rename layer boundary protocols, contracts and helpers

- Link: https://github.com/sgl-project/sglang/pull/41750
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `01b5f572b7b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 109 files, +2240/-2243, 11748 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +4/-4 (8 lines); hunks: -484,9 +484,7 @@ def forward(; -586,7 +584,9 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +4/-4 (8 lines); hunks: -484,9 +484,7 @@ def forward(; -586,7 +584,9 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -122,7 +122,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -484,9 +484,7 @@ def forward(
-                input_on_attention_tp_slices=(
-                    self.attn_boundary.input_on_attention_tp_slices
-                ),
+                input_on_attn_tp_slices=(self.attn_boundary.input_on_attn_tp_slices),
@@ -586,7 +584,9 @@ def forward(
-            hidden_states = residual_batch.norm(hidden_states, forward_batch, self.norm)
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -122,7 +122,7 @@ def forward(
-            hidden_states = residual_batch.norm(
+            hidden_states = residual_batch.final_norm(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +4/-4; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41751 - [Refactor] Leave decoder stacks through final_norm(skip_empty=True)

- Link: https://github.com/sgl-project/sglang/pull/41751
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `ea855f0daf9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +50/-89, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +3/-6 (9 lines); hunks: -581,12 +581,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-6 (9 lines); hunks: -581,12 +581,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -581,12 +581,9 @@ def forward(
-        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
-        if hidden_states.shape[0] != 0:
-            hidden_states = residual_batch.final_norm(
-                hidden_states, forward_batch, self.norm
-            )
+        hidden_states = residual_batch.final_norm(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41812 - [Refactor] Drop model placement attributes and parameters nothing reads

- Link: https://github.com/sgl-project/sglang/pull/41812
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `a09aedf1ca5e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +1/-124, 765 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +0/-1 (1 lines); hunks: -598,7 +598,6 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1 (1 lines); hunks: -141,7 +141,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +0/-1 (1 lines); hunks: -598,7 +598,6 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1 (1 lines); hunks: -141,7 +141,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -598,7 +598,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -141,7 +141,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +0/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- Link: https://github.com/sgl-project/sglang/pull/41816
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `e7f6a9931363`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 50 files, +183/-192, 1334 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +2/-4 (6 lines); hunks: -40,7 +40,7; -525,7 +525,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +2/-4 (6 lines); hunks: -40,7 +40,7; -525,7 +525,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -40,7 +40,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix, make_layers
+from sglang.srt.utils import BumpAllocator, add_prefix, make_pp_layers
@@ -525,7 +525,7 @@ def __init__(
-        self.layers, self.start_layer, self.end_layer = make_layers(
+        self.layers, self.start_layer, self.end_layer = make_pp_layers(
@@ -534,8 +534,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42310 - [Fix] GigaChat 3.5: apply the sandwich norms to the complete sums

- Link: https://github.com/sgl-project/sglang/pull/42310
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `f85c2c492307`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +20/-26, 109 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +16/-24 (40 lines); hunks: -130,7 +130,8 @@ def build_norm(; -146,44 +147,33 @@ def forward(; symbols: build_norm, GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm, touching `build_norm, GigaChat35PassthroughNorm, forward`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +16/-24 (40 lines); hunks: -130,7 +130,8 @@ def build_norm(; -146,44 +147,33 @@ def forward(; symbols: build_norm, GigaChat35PassthroughNorm, forward, GigaChat35MlpPrepNorm
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -130,7 +130,8 @@ def build_norm(
-    """Identity norm with the fused residual-add convention.
+    """Identity norm with the norm calling convention: ``forward(x)`` returns
+    ``x``, ``forward(x, residual)`` returns ``(residual + x, residual + x)``.
@@ -146,44 +147,33 @@ def forward(
-            return x, x
+            return x
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +16/-24
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42480 - [Fix] GigaChat 3.5: build the stage boundaries once

- Link: https://github.com/sgl-project/sglang/pull/42480
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `a99567ab7404`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +176/-5, 203 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +1/-0 (1 lines); hunks: -365,6 +365,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-0 (1 lines); hunks: -365,6 +365,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -365,6 +365,7 @@ def __init__(
+            build_stages=False,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- Link: https://github.com/sgl-project/sglang/pull/42481
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `1f299e9f2f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1848/-1293, 5539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8 (18 lines); hunks: -18,6 +18,7; -64,14 +65,15 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8 (18 lines); hunks: -18,6 +18,7; -64,14 +65,15 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.layers.layer_boundary import layer_stack
@@ -64,14 +65,15 @@ def __init__(
-        self.decoder = GigaChat35DecoderLayer(
-            config=config,
-            layer_id=0,
-            quant_config=quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35_mtp.py` modified +10/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42587 - [Refactor] Select parallel groups for remaining model projections

- Link: https://github.com/sgl-project/sglang/pull/42587
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `267e34516cae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +2598/-275, 3931 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +1/-2 (3 lines); hunks: -296,8 +296,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-2 (3 lines); hunks: -296,8 +296,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -296,8 +296,7 @@ def __init__(
-                tp_rank=get_parallel().attn_tp_rank,
-                tp_size=get_parallel().attn_tp_size,
+                parallel_group="attn_tp",
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- Link: https://github.com/sgl-project/sglang/pull/43460
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `234ccba7f625`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +1404/-1072, 4300 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +45/-16 (61 lines); hunks: -410,9 +410,7 @@ def __init__(; -434,25 +432,55 @@ def __init__(; symbols: __init__, _norm_placement, stage_facts, _is_layer_sparse, touching `__init__, _norm_placement, stage_facts`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +45/-16 (61 lines); hunks: -410,9 +410,7 @@ def __init__(; -434,25 +432,55 @@ def __init__(; symbols: __init__, _norm_placement, stage_facts, _is_layer_sparse
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -410,9 +410,7 @@ def __init__(
-        layernorm_type = getattr(config, "layernorm_type", "pre")
-        self._use_pre = layernorm_type in ("pre", "pre_post")
-        self._use_post = layernorm_type in ("post", "pre_post")
+        self._use_pre, self._use_post = self._norm_placement(config)
@@ -434,25 +432,55 @@ def __init__(
+            post_self_attn_layernorm=self.post_self_attn_layernorm,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +45/-16
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {; `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,6 +18,7; -33,7 +34,6.
- Code diff details:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1 (2 lines); hunks: -18,6 +18,7; -33,7 +34,6
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -18,6 +18,7 @@
+from sglang.srt.configs.gigachat35 import GigaChat35Config
@@ -33,7 +34,6 @@
-    GigaChat35Config,
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/gigachat35_mtp.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -30,6 +30,8; -40,7 +42,7; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -23,6 +23,7; -39,7 +40,7; symbols: GigaChat35ModelNextN, touching `GigaChat35ModelNextN`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +3/-1 (4 lines); hunks: -30,6 +30,8; -40,7 +42,7
  - `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1 (3 lines); hunks: -23,6 +23,7; -39,7 +40,7; symbols: GigaChat35ModelNextN
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -30,6 +30,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -40,7 +42,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix, make_pp_layers
+from sglang.srt.utils import BumpAllocator
diff -- python/sglang/srt/models/gigachat35_mtp.py
@@ -23,6 +23,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -39,7 +40,7 @@
-from sglang.srt.utils import BumpAllocator, add_prefix
+from sglang.srt.utils import BumpAllocator
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +3/-1; `python/sglang/srt/models/gigachat35_mtp.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`, `python/sglang/srt/models/gigachat35_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0 (6 lines); hunks: -0,0 +1,6; `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6.
- Code diff details:
  - `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h100","mode":"high-throughput","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h100&varian
+  {"hw":"h100","mode":"low-latency","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h100&variant=de
+  {"hw":"h200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h200&vari
+  {"hw":"h200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning#hw=h200&variant=
+]
diff -- python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h100","mode":"high-throughput","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h100&variant=default&
+  {"hw":"h100","mode":"low-latency","verified":"verified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h100&variant=default&quan
+  {"hw":"h200","mode":"high-throughput","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h200&variant=defaul
+  {"hw":"h200","mode":"low-latency","verified":"unverified","gpus":8,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/GigaChat/GigaChat3.5#hw=h200&variant=default&qu
+]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json` added +6/-0; `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json` added +6/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B-Reasoning.json`, `python/sglang/cli/_commands/ai-sage--GigaChat3.5-432B-A28B.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- Link: https://github.com/sgl-project/sglang/pull/50804
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gigachat35.py`; associated commits `b1ef3a60797a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 311 files, +3324/-5988, 15825 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gigachat35.py` modified +1/-7 (8 lines); hunks: -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):; -404,8 +400,6 @@ def __init__(; symbols: _o_proj_gate_hook, dispatch_attn_forward_method, __init__, touching `_o_proj_gate_hook, dispatch_attn_forward_method, __init__`.
- Code diff details:
  - `python/sglang/srt/models/gigachat35.py` modified +1/-7 (8 lines); hunks: -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):; -404,8 +400,6 @@ def __init__(; symbols: _o_proj_gate_hook, dispatch_attn_forward_method, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gigachat35.py
@@ -317,11 +317,7 @@ def _o_proj_gate_hook(self, module, args):
-        fused = [
-            getattr(AF, name, None)
-            for name in ("MLA_FUSED_ROPE", "MLA_FUSED_ROPE_ROCM", "MLA_FUSED_ROPE_CPU")
-        ]
-        if method in [m for m in fused if m is not None]:
+        if method in (AF.MLA_FUSED_ROPE_ROCM, AF.MLA_FUSED_ROPE_CPU):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gigachat35.py` modified +1/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gigachat35.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50613 - [Feat] gigachat4: Add GigaChat 4 support

- Link: https://github.com/sgl-project/sglang/pull/50613
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`, `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx` and 16 files; associated commits `7f00b8e55bac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +1958/-67, 2674 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0 (233 lines); hunks: -0,0 +1,233; `python/sglang/srt/models/gigachat4.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: GigaChat4DecoderLayer, __init__, forward, GigaChat4Model, touching `GigaChat4DecoderLayer, __init__, forward`; `python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: GigaChat4DFlash2SiluAndMul, __init__, forward, GigaChat4DFlash2Attention, touching `GigaChat4DFlash2SiluAndMul, __init__, forward`; `test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: invoke, TestGigaChat4Detector, setUp, _assert_parses, touching `invoke, TestGigaChat4Detector, setUp`.
- Code diff details:
  - `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0 (233 lines); hunks: -0,0 +1,233
  - `python/sglang/srt/models/gigachat4.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: GigaChat4DecoderLayer, __init__, forward, GigaChat4Model
  - `python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0 (111 lines); hunks: -0,0 +1,111; symbols: GigaChat4DFlash2SiluAndMul, __init__, forward, GigaChat4DFlash2Attention
  - `test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: invoke, TestGigaChat4Detector, setUp, _assert_parses
  - `python/sglang/srt/configs/gigachat4.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: GigaChat4Config, __init__
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat4.jsx
@@ -0,0 +1,233 @@
+// H100: two nodes, TP16. H200: one node, TP8; not yet validated.
+// FP8 target; DFlash2 uses a separate BF16 draft. Measurements: gigachat4-benchmarks.jsx.
+export const config = {
+  modelName: "GigaChat 4",
+  supportedHardware: ["h100", "h200"],
+  variants: [{ id: "default", label: "Default" }],
diff -- python/sglang/srt/models/gigachat4.py
@@ -0,0 +1,216 @@
+"""GigaChat 4 model.
+Built on GigaChat 3.5 layers, norms and attention gates. DSA is enabled by the
+model config and implemented by the inherited DeepSeek attention;
+LogitsProcessor applies the configured final-logit soft-capping.
+The decoder adapts DSA attention outputs and NextN flags for MTP. The model
+also supports auxiliary hidden-state capture for DFlash.
diff -- python/sglang/srt/models/gigachat4_dflash2.py
@@ -0,0 +1,111 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ai-sage/gigachat4.jsx` added +233/-0; `docs/src/snippets/configs/ai-sage/gigachat4-benchmarks.jsx` added +44/-0
  - runtime: `python/sglang/srt/models/gigachat4.py` added +216/-0; `python/sglang/srt/models/gigachat4_dflash2.py` added +111/-0; `python/sglang/srt/configs/gigachat4.py` added +89/-0; `python/sglang/srt/models/gigachat35.py` modified +34/-31; `python/sglang/srt/models/gigachat35_mtp.py` modified +62/-3
  - tests: `test/registered/unit/function_call/test_gigachat4_detector.py` added +107/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_gigachat4_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7; `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
  - `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +1/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +1/-0; `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- Link: https://github.com/sgl-project/sglang/pull/57391
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx`; associated commits `c1e8dcc57aa1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 352 files, +8440/-8966, 17764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -9,7 +9,7 @@ export const benchmarks = [; -24,7 +24,7 @@ export const benchmarks = [; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ export const benchmarks = [; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2 (4 lines); hunks: -9,7 +9,7 @@ export const benchmarks = [; -24,7 +24,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -11,7 +11,7 @@ export const benchmarks = [
  - `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1 (2 lines); hunks: -50,7 +50,7 @@ export const config = {
  - `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1 (2 lines); hunks: -21,7 +21,7 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx
@@ -9,7 +9,7 @@ export const benchmarks = [
-    // different number until the cell is re-measured with it — 0.959. Speed: bench_serving random
+    // different number until the cell is re-measured with it — 0.959. Speed: server_traffic random
@@ -24,7 +24,7 @@ export const benchmarks = [
-    // identical to the non-speculative cell. Speed: bench_serving random ISL 8192 / OSL 1024,
+    // identical to the non-speculative cell. Speed: server_traffic random ISL 8192 / OSL 1024,
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx
@@ -11,7 +11,7 @@ export const benchmarks = [
-    // different number until the cell is re-measured with it — 0.963. Speed: bench_serving random
+    // different number until the cell is re-measured with it — 0.963. Speed: server_traffic random
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
+`python3 -m sglang.benchmark.server_traffic \\
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -50,7 +50,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/ai-sage/gigachat3.5-benchmarks.jsx` modified +2/-2; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning-benchmarks.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +1/-1; `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +3/-0 (3 lines); hunks: -2,8 +2,11
- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +3/-0 (3 lines); hunks: -2,8 +2,11
- `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: GigaChat 4

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -2,8 +2,11 @@
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx
@@ -2,8 +2,11 @@
+capabilities: [moe, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -3,8 +3,11 @@ title: GigaChat 4
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- Link: https://github.com/sgl-project/sglang/pull/58989
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx`; associated commits `6db9b2958649`
- Generated inventory (not a manual audit): GitHub files API, 268 files, +17824/-17086, 38126 patch lines available.

- `docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx` modified +2/-2 (4 lines); hunks: -1,6 +1,6; -18,7 +18,7 @@ For all installation methods and hardware platforms, see the [...

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat4.mdx
@@ -1,6 +1,6 @@
-description: "Deploy GigaChat 4 with SGLang — the 708B-A41B hybrid DeepSeek Sparse Attention (DSA) + Gated DeltaNet (GDN) Mixture-of-Experts model. Deployment recipes and OpenAI-c
+description: "Deploy GigaChat 4 with SGLang: the 708B-A41B hybrid DeepSeek Sparse Attention (DSA) + Gated DeltaNet (GDN) Mixture-of-Experts model. Deployment recipes and OpenAI-co
@@ -18,7 +18,7 @@ For all installation methods and hardware platforms, see the [SGLang installatio
-GigaChat 4 supports both **instant** and **reasoning** modes in the same checkpoint, selected per request. Pick your hardware and serving strategy to generate the launch command:
+GigaChat 4 supports both **instant** and **reasoning** modes in the same checkpoint, selected per request. The [GigaChat blog](https://giga.chat/blog/en) provides live updates on
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx`, `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx`, `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx`, `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx`, `docs/src/snippets/configs/ai-sage/gigachat4.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx` modified +2/-2 (4 lines); hunks: -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
- `docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx` modified +2/-2 (4 lines); hunks: -73,8 +73,8 @@ sgl-eval run gsm8k \\
- `docs/src/snippets/configs/ai-sage/gigachat3.5.jsx` modified +2/-2 (4 lines); hunks: -73,8 +73,8 @@ sgl-eval run gsm8k \\
- `docs/src/snippets/configs/ai-sage/gigachat4.jsx` modified +1/-1 (2 lines); hunks: -26,7 +26,7 @@ export const config = {
- `docs/cookbook/autoregressive/GigaChat/GigaChat3.5.mdx` modified +2/-2 (4 lines); hunks: -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/cookbook/autoregressive/GigaChat/GigaChat3.5-Reasoning.mdx
@@ -32,10 +32,10 @@ Then run the **Python** output of the command panel below.
-<Note>No released `lmsysorg/sglang` tag carries GigaChat 3.5 yet. The nightly `lmsysorg/sglang:dev` is rebuilt from `main` and carries the model in builds after 2026-09-21, but th
+<Note>No released `lmsysorg/sglang` tag carries GigaChat 3.5 yet. The nightly `lmsysorg/sglang-nightly:dev` is rebuilt from `main` and carries the model in builds after 2026-09-21
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5-reasoning.jsx
@@ -73,8 +73,8 @@ sgl-eval run gsm8k \\
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
diff -- docs/src/snippets/configs/ai-sage/gigachat3.5.jsx
@@ -73,8 +73,8 @@ sgl-eval run gsm8k \\
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
```

### PR #61350 - [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG

- Link: https://github.com/sgl-project/sglang/pull/61350
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cards/providers/gigachat-dark.svg`, `docs/cards/providers/gigachat-light.svg`; associated commits `d9a2c2366552`
- Generated inventory (not a manual audit): GitHub files API, 144 files, +4467/-1972, 3540 patch lines available.

- `docs/cards/providers/gigachat-dark.svg` added +1/-0 (1 lines); hunks: -0,0 +1
- `docs/cards/providers/gigachat-light.svg` added +1/-0 (1 lines); hunks: -0,0 +1

```diff
diff -- docs/cards/providers/gigachat-dark.svg
@@ -0,0 +1 @@
+<svg xmlns="http://www.w3.org/2000/svg" viewBox="44 44 424 424" width="512.00" height="512.00"><path fill="#F5F5F5" fill-opacity=".96" fill-rule="evenodd" clip-rule="evenodd" d="M
diff -- docs/cards/providers/gigachat-light.svg
@@ -0,0 +1 @@
+<svg xmlns="http://www.w3.org/2000/svg" viewBox="44 44 424 424" width="512.00" height="512.00"><path fill="#080808" fill-opacity=".96" fill-rule="evenodd" clip-rule="evenodd" d="M
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
