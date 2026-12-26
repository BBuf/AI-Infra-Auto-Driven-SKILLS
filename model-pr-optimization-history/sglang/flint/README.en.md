# SGLang Flint Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Recursive/Flint.mdx` | [#45625](https://github.com/sgl-project/sglang/pull/45625), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `docs/src/snippets/configs/RecursiveSI/flint.jsx` | [#45625](https://github.com/sgl-project/sglang/pull/45625) |
| `python/sglang/cli/_commands/RecursiveSI--flint.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/srt/arg_groups/model_overrides/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624) |
| `python/sglang/srt/configs/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624) |
| `python/sglang/srt/models/flint.py` | [#45624](https://github.com/sgl-project/sglang/pull/45624), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#55842](https://github.com/sgl-project/sglang/pull/55842), [#55863](https://github.com/sgl-project/sglang/pull/55863) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 8
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 8
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-10-21 | [#45625](https://github.com/sgl-project/sglang/pull/45625) | merged | [Doc] cookbook: Add Recursive Flint cookbook | `docs/src/snippets/configs/RecursiveSI/flint.jsx`, `docs/cookbook/autoregressive/Recursive/Flint.mdx` |
| 2026-10-27 | [#45624](https://github.com/sgl-project/sglang/pull/45624) | merged | [Feat] model: Add Flint (RecursiveSI/flint) support | `python/sglang/srt/models/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/arg_groups/model_overrides/flint.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/flint.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/RecursiveSI--flint.json` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Recursive/Flint.mdx` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/flint.py` |
| 2026-12-07 | [#55863](https://github.com/sgl-project/sglang/pull/55863) | merged | [Refactor] attention: Let RadixAttention apply RoPE and decide the fused KV store | `python/sglang/srt/models/flint.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Recursive/Flint.mdx` |

## Per-PR Diff Audit Cards

### PR #45625 - [Doc] cookbook: Add Recursive Flint cookbook

- Link: https://github.com/sgl-project/sglang/pull/45625
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Recursive/Flint.mdx`, `docs/src/snippets/configs/RecursiveSI/flint.jsx`; associated commits `75878f27c88c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +316/-0, 332 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0 (153 lines); hunks: -0,0 +1,153; `docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0 (151 lines); hunks: -0,0 +1,151.
- Code diff details:
  - `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0 (153 lines); hunks: -0,0 +1,153
  - `docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0 (151 lines); hunks: -0,0 +1,151
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/RecursiveSI/flint.jsx
@@ -0,0 +1,153 @@
+export const config = {
+  modelName: "Flint",
+  supportedHardware: ["h200", "b200", "b300", "gb300", "dgx-spark"],
+  // A single hidden dim: the engine renders nothing when matchDims is empty.
+  matchDims: [
+    { id: "variant", title: "Model Variant", showWhen: () => false, options: [{ id: "default", label: "Default" }] },
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -0,0 +1,151 @@
+---
+title: Flint
+description: "Deploy Recursive's Flint with SGLang — a 40B Mixture-of-Experts model for fast, local agentic coding with a 262K context window — on NVIDIA H200, B200, B300, GB300,
+tag: NEW
+---
+## Deployment
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/RecursiveSI/flint.jsx` added +153/-0; `docs/cookbook/autoregressive/Recursive/Flint.mdx` added +151/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/RecursiveSI/flint.jsx`, `docs/cookbook/autoregressive/Recursive/Flint.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #45624 - [Feat] model: Add Flint (RecursiveSI/flint) support

- Link: https://github.com/sgl-project/sglang/pull/45624
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/models/flint.py`; associated commits `41fb719cf259`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +547/-32, 760 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/flint.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: FlintMLP, forward, FlintAttention, __init__, touching `FlintMLP, forward, FlintAttention`; `python/sglang/srt/configs/flint.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: FlintConfig, __init__, touching `FlintConfig, __init__`; `python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: _flint_overrides, _default_attention_backend, touching `_flint_overrides, _default_attention_backend`.
- Code diff details:
  - `python/sglang/srt/models/flint.py` added +289/-0 (289 lines); hunks: -0,0 +1,289; symbols: FlintMLP, forward, FlintAttention, __init__
  - `python/sglang/srt/configs/flint.py` added +118/-0 (118 lines); hunks: -0,0 +1,118; symbols: FlintConfig, __init__
  - `python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0 (61 lines); hunks: -0,0 +1,61; symbols: _flint_overrides, _default_attention_backend
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -0,0 +1,289 @@
+import os
+import sys
+from typing import Iterable, Optional, Tuple
+import torch
+from torch import nn
+from sglang.srt.configs.flint import SLIDING_ATTENTION, FlintConfig
diff -- python/sglang/srt/configs/flint.py
@@ -0,0 +1,118 @@
+from typing import List, Optional, Union
+from transformers import PretrainedConfig
+SLIDING_ATTENTION = "sliding_attention"
+class FlintConfig(PretrainedConfig):
+    model_type = "flint"
+    keys_to_ignore_at_inference = ["past_key_values"]
diff -- python/sglang/srt/arg_groups/model_overrides/flint.py
@@ -0,0 +1,61 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/flint.py` added +289/-0; `python/sglang/srt/configs/flint.py` added +118/-0; `python/sglang/srt/arg_groups/model_overrides/flint.py` added +61/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/flint.py`, `python/sglang/srt/configs/flint.py`, `python/sglang/srt/arg_groups/model_overrides/flint.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/flint.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/flint.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: FlintMLP, touching `FlintMLP`.
- Code diff details:
  - `python/sglang/srt/models/flint.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -25,7 +26,6; symbols: FlintMLP
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -10,6 +10,7 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
@@ -25,7 +26,6 @@
-from sglang.srt.utils import add_prefix, set_weight_attrs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/flint.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/flint.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/RecursiveSI--flint.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0 (7 lines); hunks: -0,0 +1,7.
- Code diff details:
  - `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0 (7 lines); hunks: -0,0 +1,7
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/RecursiveSI--flint.json
@@ -0,0 +1,7 @@
+[
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=h200&variant=default","command":"sglang
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=b200&variant=default","command":"sglang
+  {"hw":"b300","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=b300&variant=default","command":"sglang
+  {"hw":"gb300","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=gb300&variant=default","command":"sgla
+  {"hw":"dgx-spark","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Recursive/Flint#hw=dgx-spark&variant=default","comman
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/RecursiveSI--flint.json` added +7/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/RecursiveSI--flint.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Recursive/Flint.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Recursive/Flint.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- Link: https://github.com/sgl-project/sglang/pull/55842
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/flint.py`; associated commits `a64280166190`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +854/-1102, 2985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/flint.py` modified +2/-1 (3 lines); hunks: -6,8 +6,10; -24,7 +26,6.
- Code diff details:
  - `python/sglang/srt/models/flint.py` modified +2/-1 (3 lines); hunks: -6,8 +6,10; -24,7 +26,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/flint.py
@@ -6,8 +6,10 @@
+from sglang.srt.layers.attention.fused_set_kv_buffer import enable_fused_set_kv_buffer
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -24,7 +26,6 @@
-from sglang.srt.models.utils import apply_qk_norm, enable_fused_set_kv_buffer
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/flint.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/flint.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55863 - [Refactor] attention: Let RadixAttention apply RoPE and decide the fused KV store

- Status/date: merged / 2026-12-07T07:39:41Z

Flint and other attention callers can delegate rotary embedding and the decision to write K/V during RoPE to RadixAttention. The layer keeps an explicit opt-out and output-dtype choice for callers whose cache layout does not allow the fused path. Compare cached K/V and subsequent decode results for fused and separate stores.

`allow_fused_kv_store: bool = True,` · [Changed source: `python/sglang/srt/layers/radix_attention.py`](https://github.com/sgl-project/sglang/blob/9c0721f5391b96f5ae4849c8d71902eeac58f257/python/sglang/srt/layers/radix_attention.py) · [Full patch, 794 lines, 15 files, +164/−222](https://github.com/sgl-project/sglang/pull/55863/files)

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Recursive/Flint.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/Recursive/Flint.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: Flint

```diff
diff -- docs/cookbook/autoregressive/Recursive/Flint.mdx
@@ -3,8 +3,11 @@ title: Flint
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
