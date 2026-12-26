# SGLang Intern-S2 Preview/Mobius Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` | [#33820](https://github.com/sgl-project/sglang/pull/33820), [#34908](https://github.com/sgl-project/sglang/pull/34908), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#33820](https://github.com/sgl-project/sglang/pull/33820), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx` | [#33820](https://github.com/sgl-project/sglang/pull/33820), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` | [#33820](https://github.com/sgl-project/sglang/pull/33820), [#34908](https://github.com/sgl-project/sglang/pull/34908), [#37504](https://github.com/sgl-project/sglang/pull/37504), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#56374](https://github.com/sgl-project/sglang/pull/56374), [#57391](https://github.com/sgl-project/sglang/pull/57391), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `docs/src/snippets/configs/internlm/intern-s2-preview.jsx` | [#58989](https://github.com/sgl-project/sglang/pull/58989), [#59057](https://github.com/sgl-project/sglang/pull/59057) |
| `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106) |
| `python/sglang/srt/configs/interns2_mobius.py` | [#33691](https://github.com/sgl-project/sglang/pull/33691) |
| `python/sglang/srt/configs/interns2preview.py` | [#24875](https://github.com/sgl-project/sglang/pull/24875) |
| `python/sglang/srt/models/interns2_mobius.py` | [#29753](https://github.com/sgl-project/sglang/pull/29753), [#33691](https://github.com/sgl-project/sglang/pull/33691), [#34908](https://github.com/sgl-project/sglang/pull/34908), [#40068](https://github.com/sgl-project/sglang/pull/40068), [#41097](https://github.com/sgl-project/sglang/pull/41097), [#41199](https://github.com/sgl-project/sglang/pull/41199), [#41254](https://github.com/sgl-project/sglang/pull/41254), [#41443](https://github.com/sgl-project/sglang/pull/41443), [#41548](https://github.com/sgl-project/sglang/pull/41548), [#41549](https://github.com/sgl-project/sglang/pull/41549), [#41550](https://github.com/sgl-project/sglang/pull/41550), [#41553](https://github.com/sgl-project/sglang/pull/41553), ... (26 total) |
| `python/sglang/srt/models/interns2preview.py` | [#24875](https://github.com/sgl-project/sglang/pull/24875) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 40
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 41
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-05-10 | [#24875](https://github.com/sgl-project/sglang/pull/24875) | merged | Support Intern-S2-Preview | `python/sglang/srt/configs/interns2preview.py`, `python/sglang/srt/models/interns2preview.py` |
| 2026-08-03 | [#32123](https://github.com/sgl-project/sglang/pull/32123) | merged | [Docs] Rename docs_new/ to docs/ | `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`, `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx`, `python/sglang/lang/api.py` |
| 2026-08-08 | [#33691](https://github.com/sgl-project/sglang/pull/33691) | merged | Support Intern-S2-Mobius | `python/sglang/srt/models/interns2_mobius.py`, `python/sglang/srt/configs/interns2_mobius.py` |
| 2026-08-10 | [#33820](https://github.com/sgl-project/sglang/pull/33820) | merged | Add Intern-S2-Mobius cookbook | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` |
| 2026-08-19 | [#34908](https://github.com/sgl-project/sglang/pull/34908) | merged | Support Intern-S2-Mobius FP8 | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/sglang/srt/models/interns2_mobius.py`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` |
| 2026-08-21 | [#35920](https://github.com/sgl-project/sglang/pull/35920) | merged | [Docs] Add --prerelease=allow to cookbook uv install commands | `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` |
| 2026-09-02 | [#37504](https://github.com/sgl-project/sglang/pull/37504) | merged | [CI] Install sgl-eval from PyPI through the test extra | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/pyproject.toml`, `python/pyproject_cpu.toml` |
| 2026-09-19 | [#40068](https://github.com/sgl-project/sglang/pull/40068) | merged | Read process groups through the runtime context | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-24 | [#41097](https://github.com/sgl-project/sglang/pull/41097) | merged | [Refactor] Share the MoE output all-reduce between models | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-25 | [#41199](https://github.com/sgl-project/sglang/pull/41199) | merged | [Refactor] Take a layer's last-layer fact from its scatter-mode plan | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-26 | [#41254](https://github.com/sgl-project/sglang/pull/41254) | merged | [Refactor] Declare at construction the layers whose FFN completes its own reduction | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-27 | [#41443](https://github.com/sgl-project/sglang/pull/41443) | merged | [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41548](https://github.com/sgl-project/sglang/pull/41548) | merged | [Refactor] Centralize decoder output access | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41549](https://github.com/sgl-project/sglang/pull/41549) | merged | [Refactor] Carry residual state across stage boundaries | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41550](https://github.com/sgl-project/sglang/pull/41550) | merged | [Refactor] Capture auxiliary states at residual reads | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41553](https://github.com/sgl-project/sglang/pull/41553) | merged | [Refactor] Migrate specialized decoder and overlap boundaries | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41554](https://github.com/sgl-project/sglang/pull/41554) | merged | [Refactor] Retire the layer facade and simplify boundary internals | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-29 | [#41555](https://github.com/sgl-project/sglang/pull/41555) | merged | [Refactor] Rename the module to layer_boundary | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-30 | [#41750](https://github.com/sgl-project/sglang/pull/41750) | merged | [Refactor] Rename layer boundary protocols, contracts and helpers | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-30 | [#41751](https://github.com/sgl-project/sglang/pull/41751) | merged | [Refactor] Leave decoder stacks through final_norm(skip_empty=True) | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-09-30 | [#41812](https://github.com/sgl-project/sglang/pull/41812) | merged | [Refactor] Drop model placement attributes and parameters nothing reads | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-03 | [#42301](https://github.com/sgl-project/sglang/pull/42301) | merged | [Refactor] Let stage boundaries complete every stage-output sum | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-03 | [#42312](https://github.com/sgl-project/sglang/pull/42312) | merged | [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-07 | [#42426](https://github.com/sgl-project/sglang/pull/42426) | merged | [Refactor] Let linear layers select their parallel group | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-15 | [#29753](https://github.com/sgl-project/sglang/pull/29753) | merged | [NPU] [Bugfix] Fix rope sin cos pre-calculation for Qwen3.5 during Pipeline Parallelism | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/sglang/srt/models/interns2_mobius.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json`, `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json` |
| 2026-11-30 | [#50798](https://github.com/sgl-project/sglang/pull/50798) | merged | [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models | `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` |
| 2026-12-10 | [#56374](https://github.com/sgl-project/sglang/pull/56374) | merged | [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3 | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/internlm/intern-s2-preview.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` |
| 2026-12-21 | [#59333](https://github.com/sgl-project/sglang/pull/59333) | merged | [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode | `python/sglang/srt/models/interns2_mobius.py` |
| 2026-12-24 | [#59057](https://github.com/sgl-project/sglang/pull/59057) | merged | [Doc] [Intel] cookbook: Add BMG configs for FLUX 3 Action and Pi0.5, and fix Intern-S2-Preview Xeon flag | `docs/src/snippets/configs/internlm/intern-s2-preview.jsx` |

## Per-PR Diff Audit Cards

### PR #24875 - Support Intern-S2-Preview

- Link: https://github.com/sgl-project/sglang/pull/24875
- Status/date: merged / 2026-05-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/interns2preview.py`, `python/sglang/srt/models/interns2preview.py`; associated commits `335dbd60b492`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +64/-2, 201 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/interns2preview.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: InternS2PreviewVisionConfig, __init__, InternS2PreviewConfig, touching `InternS2PreviewVisionConfig, __init__, InternS2PreviewConfig`; `python/sglang/srt/models/interns2preview.py` added +9/-0 (9 lines); hunks: -0,0 +1,9; symbols: InternS2PreviewForConditionalGeneration, touching `InternS2PreviewForConditionalGeneration`.
- Code diff details:
  - `python/sglang/srt/configs/interns2preview.py` added +23/-0 (23 lines); hunks: -0,0 +1,23; symbols: InternS2PreviewVisionConfig, __init__, InternS2PreviewConfig
  - `python/sglang/srt/models/interns2preview.py` added +9/-0 (9 lines); hunks: -0,0 +1,9; symbols: InternS2PreviewForConditionalGeneration
- Key code excerpts:

```diff
diff -- python/sglang/srt/configs/interns2preview.py
@@ -0,0 +1,23 @@
+from sglang.srt.configs.qwen3_5 import (
+    Qwen3_5MoeConfig,
+    Qwen3_5MoeTextConfig,
+    Qwen3_5MoeVisionConfig,
+)
+class InternS2PreviewVisionConfig(Qwen3_5MoeVisionConfig):
diff -- python/sglang/srt/models/interns2preview.py
@@ -0,0 +1,9 @@
+# Models
+from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
+class InternS2PreviewForConditionalGeneration(Qwen3_5MoeForConditionalGeneration):
+    """InternS2Preview Vision-Language Model."""
+EntryClass = [InternS2PreviewForConditionalGeneration]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/interns2preview.py` added +23/-0; `python/sglang/srt/models/interns2preview.py` added +9/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/interns2preview.py`, `python/sglang/srt/models/interns2preview.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32123 - [Docs] Rename docs_new/ to docs/

- Link: https://github.com/sgl-project/sglang/pull/32123
- Status/date: merged / 2026-08-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`, `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx`; associated commits `b819d2fb5bbd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 491 files, +122/-102, 741 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` renamed +0/-0 (0 lines); `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` renamed +0/-0 (0 lines); `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen, touching `gen`; `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` renamed +0/-0 (0 lines)
  - `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` renamed +0/-0 (0 lines)
  - `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen
  - `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/lang/api.py
@@ -97,7 +97,7 @@ def gen(
-    """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+    """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/lang/ir.py
@@ -473,7 +473,7 @@ def __init__(
-        """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+        """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/srt/disaggregation/ascend/transfer_engine.py
@@ -31,7 +31,7 @@ def __init__(
-                "Please install memfabric_hybrid, for details, see docs_new/docs/advanced_features/pd_disaggregation.mdx"
+                "Please install memfabric_hybrid, for details, see docs/docs/advanced_features/pd_disaggregation.mdx"
diff -- python/sglang/srt/sampling/sampling_params.py
@@ -46,7 +46,7 @@ class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
-    See docs_new/docs/basic_usage/sampling_params.mdx
+    See docs/docs/basic_usage/sampling_params.mdx
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` renamed +0/-0; `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33691 - Support Intern-S2-Mobius

- Link: https://github.com/sgl-project/sglang/pull/33691
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/interns2_mobius.py`, `python/sglang/srt/models/interns2_mobius.py`; associated commits `55f02e68875a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +938/-1, 1077 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` added +819/-0 (819 lines); hunks: -0,0 +1,819; symbols: _is_intentional_mobius_skip, _normalize_mobius_weight_name, _load_fused_mobius_expert_weight, _expected_mobius_load_slots, touching `_is_intentional_mobius_skip, _normalize_mobius_weight_name, _load_fused_mobius_expert_weight`; `python/sglang/srt/configs/interns2_mobius.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: InternS2MobiusVisionConfig, __init__, InternS2MobiusTextConfig, InternS2MobiusConfig, touching `InternS2MobiusVisionConfig, __init__, InternS2MobiusTextConfig`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` added +819/-0 (819 lines); hunks: -0,0 +1,819; symbols: _is_intentional_mobius_skip, _normalize_mobius_weight_name, _load_fused_mobius_expert_weight, _expected_mobius_load_slots
  - `python/sglang/srt/configs/interns2_mobius.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: InternS2MobiusVisionConfig, __init__, InternS2MobiusTextConfig, InternS2MobiusConfig
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -0,0 +1,819 @@
+"""Inference-only Intern-S2-Mobius model."""
+import logging
+from collections.abc import Iterable
+import torch
+from torch import nn
+from sglang.srt.configs.interns2_mobius import (
diff -- python/sglang/srt/configs/interns2_mobius.py
@@ -0,0 +1,54 @@
+from typing import ClassVar
+from sglang.srt.configs.qwen3_5 import (
+    Qwen3_5MoeConfig,
+    Qwen3_5MoeTextConfig,
+    Qwen3_5MoeVisionConfig,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` added +819/-0; `python/sglang/srt/configs/interns2_mobius.py` added +54/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`, `python/sglang/srt/configs/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33820 - Add Intern-S2-Mobius cookbook

- Link: https://github.com/sgl-project/sglang/pull/33820
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`, `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; associated commits `e54c153ba637`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +541/-2, 567 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` added +215/-0 (215 lines); hunks: -0,0 +1,215; `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx` added +50/-0 (50 lines); hunks: -0,0 +1,50; `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` added +274/-0 (274 lines); hunks: -0,0 +1,274; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6.
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` added +215/-0 (215 lines); hunks: -0,0 +1,215
  - `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx` added +50/-0 (50 lines); hunks: -0,0 +1,50
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` added +274/-0 (274 lines); hunks: -0,0 +1,274
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -0,0 +1,215 @@
+// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
+// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
+export const config = {
+  modelName: "Intern-S2-Mobius",
+  supportedHardware: ["h200", "b200"],
+  // Single released checkpoint — no variant axis.
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx
@@ -0,0 +1,50 @@
+// Intern-S2-Mobius per-cell benchmark numbers, keyed by the same `match` tuple as
+// intern-s2-mobius.jsx cells. All H200 numbers measured in this work on 2xH200
+// (TP=2, sglang main @ e0828ee3 + PR #33691 head — model landed in main 2026-08-08, so lmsysorg/sglang:dev is equivalent now). Speed workload = random 8K-in /
+// 1K-out, --random-range-ratio 1.0, --flush-cache, warmup 8-16 prompts, varied seed.
+// ttft_ms / tpot_ms are P50. tokens_per_sec_per_gpu = total (in+out)/GPU.
+export const benchmarks = [
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -0,0 +1,274 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` added +215/-0; `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx` added +50/-0; `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` added +274/-0; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34908 - Support Intern-S2-Mobius FP8

- Link: https://github.com/sgl-project/sglang/pull/34908
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/sglang/srt/models/interns2_mobius.py`; associated commits `157d8ad27acc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +146/-17, 291 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +84/-5 (89 lines); hunks: -6,12 +6,12 @@ export const config = {; -23,6 +23,7 @@ export const config = {; `python/sglang/srt/models/interns2_mobius.py` modified +50/-7 (57 lines); hunks: -91,6 +91,10 @@ def _normalize_mobius_weight_name(name: str) -> str:; -99,8 +103,17 @@ def _load_fused_mobius_expert_weight(; symbols: _normalize_mobius_weight_name, _is_optional_mobius_parameter, _load_fused_mobius_expert_weight, touching `_normalize_mobius_weight_name, _is_optional_mobius_parameter, _load_fused_mobius_expert_weight`; `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +12/-5 (17 lines); hunks: -1,6 +1,6; -52,7 +52,7 @@ import { benchmarks } from "/src/snippets/configs/internlm/int....
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +84/-5 (89 lines); hunks: -6,12 +6,12 @@ export const config = {; -23,6 +23,7 @@ export const config = {
  - `python/sglang/srt/models/interns2_mobius.py` modified +50/-7 (57 lines); hunks: -91,6 +91,10 @@ def _normalize_mobius_weight_name(name: str) -> str:; -99,8 +103,17 @@ def _load_fused_mobius_expert_weight(; symbols: _normalize_mobius_weight_name, _is_optional_mobius_parameter, _load_fused_mobius_expert_weight
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +12/-5 (17 lines); hunks: -1,6 +1,6; -52,7 +52,7 @@ import { benchmarks } from "/src/snippets/configs/internlm/int...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -6,12 +6,12 @@ export const config = {
-  // Single released checkpoint — no variant axis.
-    { id: "default", label: "Intern-S2-Mobius", subtitle: "Mobius-v0 · BF16" },
+    { id: "default", label: "Intern-S2-Mobius", subtitle: "Mobius-v0" },
+    { id: "fp8", label: "FP8" },
@@ -23,6 +23,7 @@ export const config = {
+    "default|fp8": "internlm/Intern-S2-Mobius-FP8",
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -91,6 +91,10 @@ def _normalize_mobius_weight_name(name: str) -> str:
+def _is_optional_mobius_parameter(name: str) -> bool:
+    return name.endswith((".attn.k_scale", ".attn.v_scale"))
@@ -99,8 +103,17 @@ def _load_fused_mobius_expert_weight(
-    if name.endswith("experts.gate_up_proj"):
-        parameter_name = name.replace("experts.gate_up_proj", "experts.w13_weight")
+    gate_up_suffixes = {
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -1,6 +1,6 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +84/-5; `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +12/-5
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +50/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- Link: https://github.com/sgl-project/sglang/pull/35920
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; associated commits `fe8f9d7457c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +36/-32, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-1 (2 lines); hunks: -20,7 +20,7 @@ Install SGLang from source or use an NVIDIA Docker image:.
- Code diff details:
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-1 (2 lines); hunks: -20,7 +20,7 @@ Install SGLang from source or use an NVIDIA Docker image:
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-uv pip install sglang
+uv pip install --prerelease=allow sglang
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx
@@ -20,7 +20,7 @@ Install SGLang from source or use an NVIDIA Docker image:
-uv pip install 'git+https://github.com/sgl-project/sglang.git#subdirectory=python'
+uv pip install --prerelease=allow 'git+https://github.com/sgl-project/sglang.git#subdirectory=python'
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-1; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #37504 - [CI] Install sgl-eval from PyPI through the test extra

- Link: https://github.com/sgl-project/sglang/pull/37504
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; associated commits `ebfd8c60e53e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 32 files, +52/-80, 480 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +2/-2 (4 lines); hunks: -51,12 +51,12 @@ export const config = {; `python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [; `python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [; `python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [.
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +2/-2 (4 lines); hunks: -51,12 +51,12 @@ export const config = {
  - `python/pyproject.toml` modified +6/-5 (11 lines); hunks: -172,11 +172,8 @@ test = [; -185,6 +182,10 @@ test = [
  - `python/pyproject_cpu.toml` modified +1/-0 (1 lines); hunks: -109,6 +109,7 @@ test = [
  - `python/pyproject_npu.toml` modified +1/-0 (1 lines); hunks: -106,6 +106,7 @@ test = [
  - `python/pyproject_other.toml` modified +1/-0 (1 lines); hunks: -197,6 +197,7 @@ test = [
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -51,12 +51,12 @@ export const config = {
-`# To install sgl-eval: pip install git+https://github.com/sgl-project/sgl-eval
+`# To install sgl-eval: pip install sgl-eval
-`# To install sgl-eval: pip install git+https://github.com/sgl-project/sgl-eval
+`# To install sgl-eval: pip install sgl-eval
diff -- python/pyproject.toml
@@ -172,11 +172,8 @@ test = [
-  # raises ImportError on 4.7.x), so a `sglang[test]` environment is already
-  # compatible when sgl-eval is installed on top of it.
-  # Do NOT declare sgl-eval itself here: it is git-only, and PyPI rejects any
-  # uploaded distribution whose metadata carries a direct URL requirement.
-  # CUDA CI installs it in scripts/ci/cuda/ci_install_dependency.sh.
+  # raises ImportError on 4.7.x); pinned here so other test deps cannot pull
diff -- python/pyproject_cpu.toml
@@ -109,6 +109,7 @@ test = [
+  "sgl-eval==0.1.0",
diff -- python/pyproject_npu.toml
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +2/-2
  - runtime: `python/pyproject.toml` modified +6/-5; `python/pyproject_cpu.toml` modified +1/-0; `python/pyproject_npu.toml` modified +1/-0; `python/pyproject_other.toml` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/pyproject.toml`, `python/pyproject_cpu.toml`, `python/pyproject_npu.toml`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40068 - Read process groups through the runtime context

- Link: https://github.com/sgl-project/sglang/pull/40068
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `afe71f4b9e9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 165 files, +569/-608, 4904 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -10,7 +10,7; -695,7 +695,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +2/-2 (4 lines); hunks: -10,7 +10,7; -695,7 +695,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -10,7 +10,7 @@
-from sglang.srt.distributed import get_pp_group, tensor_model_parallel_all_reduce
+from sglang.srt.distributed import tensor_model_parallel_all_reduce
@@ -695,7 +695,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41097 - [Refactor] Share the MoE output all-reduce between models

- Link: https://github.com/sgl-project/sglang/pull/41097
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `62ae032c4601`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +226/-171, 810 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +2/-12 (14 lines); hunks: -10,7 +10,6; -20,7 +19,7; symbols: forward_routed, _mobius_reduce_combined_output, _get_mobius_routed_bank, _forward_mobius_mlp, touching `forward_routed, _mobius_reduce_combined_output, _get_mobius_routed_bank`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +2/-12 (14 lines); hunks: -10,7 +10,6; -20,7 +19,7; symbols: forward_routed, _mobius_reduce_combined_output, _get_mobius_routed_bank, _forward_mobius_mlp
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -10,7 +10,6 @@
-from sglang.srt.distributed import tensor_model_parallel_all_reduce
@@ -20,7 +19,7 @@
-    should_skip_post_experts_all_reduce,
+    reduce_moe_output,
@@ -372,15 +371,6 @@ def forward_routed(
-def _mobius_reduce_combined_output(combined: torch.Tensor) -> torch.Tensor:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +2/-12
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41199 - [Refactor] Take a layer's last-layer fact from its scatter-mode plan

- Link: https://github.com/sgl-project/sglang/pull/41199
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `26a3214cdae3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +46/-57, 419 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +0/-2 (2 lines); hunks: -505,7 +505,6 @@ def __init__(; -639,7 +638,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +0/-2 (2 lines); hunks: -505,7 +505,6 @@ def __init__(; -639,7 +638,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -505,7 +505,6 @@ def __init__(
-            is_last_layer=(layer_id == config.num_hidden_layers - 1),
@@ -639,7 +638,6 @@ def __init__(
-            is_last_layer=(layer_id == config.num_hidden_layers - 1),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41254 - [Refactor] Declare at construction the layers whose FFN completes its own reduction

- Link: https://github.com/sgl-project/sglang/pull/41254
- Status/date: merged / 2026-09-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `35b369ebba2c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +108/-124, 573 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +5/-12 (17 lines); hunks: -43,7 +43,7; -423,20 +423,11 @@ def _forward_after_attention(; symbols: _forward_after_attention, __init__, forward, touching `_forward_after_attention, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +5/-12 (17 lines); hunks: -43,7 +43,7; -423,20 +423,11 @@ def _forward_after_attention(; symbols: _forward_after_attention, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -43,7 +43,7 @@
-from sglang.srt.runtime_context import get_forward, get_parallel, get_stream
+from sglang.srt.runtime_context import get_parallel, get_stream
@@ -423,20 +423,11 @@ def _forward_after_attention(
-        mlp_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
-            forward_batch
-        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +5/-12
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41443 - [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode

- Link: https://github.com/sgl-project/sglang/pull/41443
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `81f27fb3a71d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +294/-471, 2258 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +5/-5 (10 lines); hunks: -10,7 +10,7; -476,7 +476,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +5/-5 (10 lines); hunks: -10,7 +10,7; -476,7 +476,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -10,7 +10,7 @@
-from sglang.srt.layers.communicator import LayerCommunicator, LayerScatterModes
+from sglang.srt.layers.communicator import LayerCommunicator, LayerFacts
@@ -476,7 +476,7 @@ def __init__(
-        self.layer_scatter_modes = LayerScatterModes.init_new(
+        self.layer_facts = LayerFacts.init_new(
@@ -492,7 +492,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41548 - [Refactor] Centralize decoder output access

- Link: https://github.com/sgl-project/sglang/pull/41548
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `6f72cc3b642c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +750/-298, 2013 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +4/-0 (4 lines); hunks: -787,6 +787,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +4/-0 (4 lines); hunks: -787,6 +787,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -787,6 +787,10 @@ def forward(
+        hidden_states, residual = self.layers[-1].layer_communicator.finish_layer_stack(
+            hidden_states, residual, forward_batch
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41549 - [Refactor] Carry residual state across stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/41549
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `42f58b4da700`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +1599/-239, 3840 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +2/-1 (3 lines); hunks: -11,6 +11,7; -762,7 +763,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +2/-1 (3 lines); hunks: -11,6 +11,7; -762,7 +763,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -11,6 +11,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -762,7 +763,7 @@ def forward(
-        residual = None
+        residual = residual_batch.start(forward_batch)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41550 - [Refactor] Capture auxiliary states at residual reads

- Link: https://github.com/sgl-project/sglang/pull/41550
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `cb1fa3c3995a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +725/-216, 1686 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +6/-2 (8 lines); hunks: -10,6 +10,10; -644,7 +648,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +6/-2 (8 lines); hunks: -10,6 +10,10; -644,7 +648,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -10,6 +10,10 @@
+from sglang.srt.layers.aux_hidden_states import (
+    AuxHiddenStateAccumulator,
+    AuxHiddenStateList,
+)
@@ -644,7 +648,7 @@ def forward(
-        captured_last_layer_outputs: list[torch.Tensor] | None = None,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41553 - [Refactor] Migrate specialized decoder and overlap boundaries

- Link: https://github.com/sgl-project/sglang/pull/41553
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `9b89b9623025`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +1727/-2035, 6935 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +74/-78 (152 lines); hunks: -14,7 +14,11; -421,19 +425,17 @@ def _forward_mobius_mlp(; symbols: _forward_mobius_mlp, _forward_after_attention, InternS2MobiusLayerMlp, __init__, touching `_forward_mobius_mlp, _forward_after_attention, InternS2MobiusLayerMlp`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +74/-78 (152 lines); hunks: -14,7 +14,11; -421,19 +425,17 @@ def _forward_mobius_mlp(; symbols: _forward_mobius_mlp, _forward_after_attention, InternS2MobiusLayerMlp, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -14,7 +14,11 @@
-from sglang.srt.layers.communicator import LayerCommunicator, LayerFacts
+from sglang.srt.layers.communicator import (
+    declare_attn,
+    declare_ffn,
+    make_stages,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +74/-78
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41554 - [Refactor] Retire the layer facade and simplify boundary internals

- Link: https://github.com/sgl-project/sglang/pull/41554
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `701213c867a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +3076/-6027, 13073 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +14/-19 (33 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +14/-19 (33 lines); hunks: -20,6 +20,7; -49,7 +50,6; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -20,6 +20,7 @@
+from sglang.srt.layers.communicator.residual.add_norm import Fp8Input, NormQuantRead
@@ -49,7 +50,6 @@
-    _enable_qwen35_fused_ar_quant,
@@ -488,18 +488,15 @@ def __init__(
-        enable_fused_ar_quant = (
-            _enable_qwen35_fused_ar_quant()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +14/-19
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41555 - [Refactor] Rename the module to layer_boundary

- Link: https://github.com/sgl-project/sglang/pull/41555
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `de9f850b36db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 124 files, +810/-803, 4630 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +11/-11 (22 lines); hunks: -14,14 +14,14; -428,9 +428,9 @@ def _forward_after_attention(; symbols: _forward_after_attention, __init__, forward, touching `_forward_after_attention, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +11/-11 (22 lines); hunks: -14,14 +14,14; -428,9 +428,9 @@ def _forward_after_attention(; symbols: _forward_after_attention, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -14,14 +14,14 @@
-from sglang.srt.layers.communicator import (
+from sglang.srt.layers.dp_attention import is_dp_attention_enabled
+from sglang.srt.layers.layer_boundary import (
-from sglang.srt.layers.communicator.residual import batch as residual_batch
-from sglang.srt.layers.communicator.residual.add_norm import Fp8Input, NormQuantRead
-from sglang.srt.layers.dp_attention import is_dp_attention_enabled
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +11/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41750 - [Refactor] Rename layer boundary protocols, contracts and helpers

- Link: https://github.com/sgl-project/sglang/pull/41750
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `01b5f572b7b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 109 files, +2240/-2243, 11748 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +15/-10 (25 lines); hunks: -21,7 +21,10; -492,7 +495,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +15/-10 (25 lines); hunks: -21,7 +21,10; -492,7 +495,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -21,7 +21,10 @@
-from sglang.srt.layers.layer_boundary.residual.add_norm import Fp8Input, NormQuantRead
+from sglang.srt.layers.layer_boundary.residual.add_norm import (
+    Fp8Input,
+    NormQuantReadout,
+)
@@ -492,7 +495,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +15/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41751 - [Refactor] Leave decoder stacks through final_norm(skip_empty=True)

- Link: https://github.com/sgl-project/sglang/pull/41751
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `ea855f0daf9f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +50/-89, 251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +3/-6 (9 lines); hunks: -791,12 +791,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +3/-6 (9 lines); hunks: -791,12 +791,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -791,12 +791,9 @@ def forward(
-        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
-        if hidden_states.shape[0] != 0:
-            hidden_states = residual_batch.final_norm(
-                hidden_states, forward_batch, self.norm
-            )
+        hidden_states = residual_batch.final_norm(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +3/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41812 - [Refactor] Drop model placement attributes and parameters nothing reads

- Link: https://github.com/sgl-project/sglang/pull/41812
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `a09aedf1ca5e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +1/-124, 765 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +0/-1 (1 lines); hunks: -323,7 +323,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +0/-1 (1 lines); hunks: -323,7 +323,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -323,7 +323,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42301 - [Refactor] Let stage boundaries complete every stage-output sum

- Link: https://github.com/sgl-project/sglang/pull/42301
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `b157d548bb3a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +617/-524, 2868 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -31,9 +31,6; -422,7 +419,7 @@ def _forward_mobius_mlp(; symbols: _forward_mobius_mlp, _forward_after_attention, touching `_forward_mobius_mlp, _forward_after_attention`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +1/-4 (5 lines); hunks: -31,9 +31,6; -422,7 +419,7 @@ def _forward_mobius_mlp(; symbols: _forward_mobius_mlp, _forward_after_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -31,9 +31,6 @@
-from sglang.srt.layers.moe import (
-    reduce_moe_output,
-)
@@ -422,7 +419,7 @@ def _forward_mobius_mlp(
-        return reduce_moe_output(routed + shared)
+        return routed + shared
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- Link: https://github.com/sgl-project/sglang/pull/42312
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `7be5e3473cdb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +290/-429, 1678 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +2/-5 (7 lines); hunks: -429,11 +429,8 @@ def _forward_after_attention(; symbols: _forward_after_attention, touching `_forward_after_attention`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +2/-5 (7 lines); hunks: -429,11 +429,8 @@ def _forward_after_attention(; symbols: _forward_after_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -429,11 +429,8 @@ def _forward_after_attention(
-        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
-            hidden_states = self._forward_mobius_mlp(
-                hidden_states, forward_batch, meta_mlp
-            )
-        hidden_states = ffn_exit.finish(hidden_states)
+        hidden_states = self._forward_mobius_mlp(hidden_states, forward_batch, meta_mlp)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +2/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- Link: https://github.com/sgl-project/sglang/pull/42481
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `1f299e9f2f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1848/-1293, 5539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +3/-11 (14 lines); hunks: -16,9 +16,9; -485,7 +485,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +3/-11 (14 lines); hunks: -16,9 +16,9; -485,7 +485,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -16,9 +16,9 @@
+    append_stages,
-    make_stages,
@@ -485,7 +485,7 @@ def __init__(
-        self.attn_boundary, self.ffn_boundary = make_stages(
+        self.attn_boundary, self.ffn_boundary = append_stages(
@@ -501,10 +501,6 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +3/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42426 - [Refactor] Let linear layers select their parallel group

- Link: https://github.com/sgl-project/sglang/pull/42426
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `4c5130ac5ab9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +832/-177, 1816 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +2/-4 (6 lines); hunks: -579,8 +579,7 @@ def __init__(; -589,8 +588,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +2/-4 (6 lines); hunks: -579,8 +579,7 @@ def __init__(; -589,8 +588,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -579,8 +579,7 @@ def __init__(
-            tp_rank=self.attn_tp_rank,
-            tp_size=self.attn_tp_size,
+            parallel_group="attn_tp",
@@ -589,8 +588,7 @@ def __init__(
-            tp_rank=self.attn_tp_rank,
-            tp_size=self.attn_tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29753 - [NPU] [Bugfix] Fix rope sin cos pre-calculation for Qwen3.5 during Pipeline Parallelism

- Link: https://github.com/sgl-project/sglang/pull/29753
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `fa66e7d816d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +99/-3, 154 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +5/-0 (5 lines); hunks: -559,6 +559,11 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +5/-0 (5 lines); hunks: -559,6 +559,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -559,6 +559,11 @@ def __init__(
+        # Inherited forward_prepare_npu reads this. Mobius is never PP-split and its
+        # schedule is layer_types, not full_attention_interval.
+        self.refreshes_rope_cos_sin = layer_id == config.layer_types.index(
+            "full_attention"
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- Link: https://github.com/sgl-project/sglang/pull/44993
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `4f8f06faf3ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +2599/-372, 4583 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +4/-0 (4 lines); hunks: -339,6 +339,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +4/-0 (4 lines); hunks: -339,6 +339,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -339,6 +339,10 @@ def __init__(
+        self.topk.bind_runner_backend(
+            self.experts.runner_backend,
+            routing_method_type=self.experts.routing_method_type,
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `python/sglang/srt/models/interns2_mobius.py`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ export const config = {; `python/sglang/srt/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -54,7 +54,7.
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ export const config = {
  - `python/sglang/srt/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -54,7 +54,7
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -40,7 +40,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -54,7 +54,7 @@
-from sglang.srt.utils.hf_transformers_utils import get_rope_config
+from sglang.srt.utils.hf_transformers import get_rope_config
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- Link: https://github.com/sgl-project/sglang/pull/48758
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `93cfea6b12a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 185 files, +355/-380, 2976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -54,7 +55,6.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +1/-1 (2 lines); hunks: -10,6 +10,7; -54,7 +55,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -10,6 +10,7 @@
+from sglang.srt.hf_transformers import get_rope_config
@@ -54,7 +55,6 @@
-from sglang.srt.utils.hf_transformers import get_rope_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/interns2_mobius.py` modified +3/-1 (4 lines); hunks: -41,6 +41,8; -54,7 +56,7.
- Code diff details:
  - `python/sglang/srt/models/interns2_mobius.py` modified +3/-1 (4 lines); hunks: -41,6 +41,8; -54,7 +56,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -41,6 +41,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_layers
@@ -54,7 +56,7 @@
-from sglang.srt.utils import add_prefix, is_cuda, make_layers
+from sglang.srt.utils import is_cuda
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/interns2_mobius.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/interns2_mobius.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json`, `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json` added +6/-0 (6 lines); hunks: -0,0 +1,6; `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json` added +6/-0 (6 lines); hunks: -0,0 +1,6.
- Code diff details:
  - `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h200","mode":"low-latency","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=h200&variant=default
+  {"hw":"h200","mode":"high-throughput","verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=h200&variant=def
+  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=b200&variant=defau
+  {"hw":"b200","mode":"high-throughput","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=b200&variant=d
+]
diff -- python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"h200","mode":"low-latency","verified":"verified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=h200&variant=default
+  {"hw":"h200","mode":"high-throughput","verified":"verified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=h200&variant=def
+  {"hw":"b200","mode":"low-latency","verified":"unverified","gpus":2,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=b200&variant=defau
+  {"hw":"b200","mode":"high-throughput","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/InternLM/Intern-S2-Mobius#hw=b200&variant=d
+]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json` added +6/-0; `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json` added +6/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/internlm--Intern-S2-Mobius-FP8.json`, `python/sglang/cli/_commands/internlm--Intern-S2-Mobius.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50798 - [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models

- Link: https://github.com/sgl-project/sglang/pull/50798
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx`; associated commits `80dc25fdc0b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +375/-22, 777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` modified +23/-4 (27 lines); hunks: -5,6 +5,7 @@ export const InternS2PreviewDeployment = () => {; -64,25 +65,35 @@ export const InternS2PreviewDeployment = () => {.
- Code diff details:
  - `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` modified +23/-4 (27 lines); hunks: -5,6 +5,7 @@ export const InternS2PreviewDeployment = () => {; -64,25 +65,35 @@ export const InternS2PreviewDeployment = () => {
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx
@@ -5,6 +5,7 @@ export const InternS2PreviewDeployment = () => {
+        { id: 'xeon', label: 'XEON', default: false },
@@ -64,25 +65,35 @@ export const InternS2PreviewDeployment = () => {
-    setValues((prev) => ({ ...prev, [optionName]: value }));
+    setValues((prev) => {
+      const next = { ...prev, [optionName]: value };
+      if (optionName === 'hardware' && value === 'xeon') {
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx` modified +23/-4
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/intern-s2-preview-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7.
- Code diff details:
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
  - `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-0; `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56374 - [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for LLaDA-2.1, Intern-S2-Mobius, MiniCPM5-2B, and LFM3

- Link: https://github.com/sgl-project/sglang/pull/56374
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; associated commits `3cb2ac5a0e30`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +115/-10, 275 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +25/-1 (26 lines); hunks: -4,7 +4,11; -93,8 +97,11 @@ sgl-eval run gpqa \\.
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +25/-1 (26 lines); hunks: -4,7 +4,11; -93,8 +97,11 @@ sgl-eval run gpqa \\
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -4,7 +4,11 @@
-  supportedHardware: ["h200", "b200"],
+  supportedHardware: ["h200", "b200", "xeon"],
+  hardware: [
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
+  ],
+  runModes: (s) => s.hw === "xeon" ? ["python"] : ["python", "docker"],
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +25/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- Link: https://github.com/sgl-project/sglang/pull/57391
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; associated commits `c1e8dcc57aa1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 352 files, +8440/-8966, 17764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {; `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10; `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines).
- Code diff details:
  - `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1 (2 lines); hunks: -44,7 +44,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
  - `python/sglang/benchmark/server_traffic.py` added +2923/-0 (2923 lines)
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -44,7 +44,7 @@ export const config = {
-`python3 -m sglang.benchmark.serving \\
+`python3 -m sglang.benchmark.server_traffic \\
diff -- python/sglang/srt/models/torch_native_llama.py
@@ -30,10 +30,10 @@
-An end-to-end example can be found in `python/sglang/benchmark/one_batch.py`.
+An end-to-end example can be found in `python/sglang/benchmark/model_batch.py`.
-$ python3 -m sglang.benchmark.one_batch --correct \
+$ python3 -m sglang.benchmark.model_batch --correct \
diff -- python/sglang/srt/models/zaya.py
@@ -497,7 +497,7 @@ def __init__(
-        # (1.6-2.25x slower than ReplicatedLinear in bench_one_batch), so the
+        # (1.6-2.25x slower than ReplicatedLinear in model_batch), so the
diff -- python/sglang/benchmark/one_batch_server.py
@@ -1,1845 +1,21 @@
-"""
-Benchmark the latency of running a single batch with a server.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- Link: https://github.com/sgl-project/sglang/pull/54831
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; associated commits `4629df29925d`
- Generated inventory (not a manual audit): GitHub files API, 128 files, +1671/-381, 2898 patch lines available.

- `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: Intern-S2-Mobius
- `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +1/-0 (1 lines); hunks: -3,6 +3,7 @@ title: Intern-S2-Preview

```diff
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -3,6 +3,7 @@ title: Intern-S2-Mobius
+capabilities: [vlm, mllm, vqa]
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx
@@ -3,6 +3,7 @@ title: Intern-S2-Preview
+capabilities: [vlm, mllm, vqa]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: Intern-S2-Mobius
- `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +3/-1 (4 lines); hunks: -3,9 +3,11 @@ title: Intern-S2-Preview

```diff
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -3,9 +3,11 @@ title: Intern-S2-Mobius
-capabilities: [vlm, mllm, vqa]
+capabilities: [vlm, mllm, vqa, moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx
@@ -3,9 +3,11 @@ title: Intern-S2-Preview
-capabilities: [vlm, mllm, vqa]
+capabilities: [vlm, mllm, vqa, moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- Link: https://github.com/sgl-project/sglang/pull/58989
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx`, `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`, `docs/src/snippets/configs/internlm/intern-s2-preview.jsx`; associated commits `6db9b2958649`
- Generated inventory (not a manual audit): GitHub files API, 268 files, +17824/-17086, 38126 patch lines available.

- `docs/src/snippets/configs/internlm/intern-s2-preview.jsx` added +228/-0 (228 lines); hunks: -0,0 +1,228
- `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +1/-1 (2 lines); hunks: -41,7 +41,7 @@ export const config = {
- `docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx` modified +4/-3 (7 lines); hunks: -1,7 +1,7; -48,9 +48,10 @@ docker run --gpus all \

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-preview.jsx
@@ -0,0 +1,228 @@
+// Migrated from legacy intern-s2-preview-deployment.jsx to unified <Deployment /> config.
+export const config = (() => {
+  const options = {
+    hardware: {
+      name: 'hardware',
+      title: 'Hardware Platform',
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -41,7 +41,7 @@ export const config = {
-  // Reproduce commands for the Benchmark card's "⚡ Reproduce" modal.
+  // Reproduce commands for the Benchmark card's "Reproduce" modal.
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Preview.mdx
@@ -1,7 +1,7 @@
-    description: "Deploy Intern-S2-Preview with SGLang"
+    description: "Deploy Intern-S2-Preview with SGLang."
@@ -48,9 +48,10 @@ docker run --gpus all \
-import { InternS2PreviewDeployment } from "/src/snippets/autoregressive/intern-s2-preview-deployment.jsx";
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx`, `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx`, `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

- `docs/src/snippets/configs/internlm/intern-s2-mobius.jsx` modified +2/-2 (4 lines); hunks: -88,8 +88,8 @@ sgl-eval run gpqa \\
- `docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx` modified +1/-1 (2 lines); hunks: -1,6 +1,6
- `docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx` modified +3/-3 (6 lines); hunks: -33,10 +33,10 @@ Then run the **Python** output of the command panel below in...; -56,7 +56,7 @@ import { benchmarks } from "/src/snippets/configs/internlm/int...
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius.jsx
@@ -88,8 +88,8 @@ sgl-eval run gpqa \\
-    h200: "lmsysorg/sglang:dev",
-    b200: "lmsysorg/sglang:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
+    b200: "lmsysorg/sglang-nightly:dev",
diff -- docs/src/snippets/configs/internlm/intern-s2-mobius-benchmarks.jsx
@@ -1,6 +1,6 @@
-// (TP=2, sglang main @ e0828ee3 + PR #33691 head — model landed in main 2026-08-08, so lmsysorg/sglang:dev is equivalent now). Speed workload = random 8K-in /
+// (TP=2, sglang main @ e0828ee3 + PR #33691 head — model landed in main 2026-08-08, so lmsysorg/sglang-nightly:dev is equivalent now). Speed workload = random 8K-in /
diff -- docs/cookbook/autoregressive/InternLM/Intern-S2-Mobius.mdx
@@ -33,10 +33,10 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
-Intern-S2-Mobius was upstreamed in PR [#33691](https://github.com/sgl-project/sglang/pull/33691) (merged 2026-08-08) — it lives on `lmsysorg/sglang:dev` (nightly) until the next r
+Intern-S2-Mobius was upstreamed in PR [#33691](https://github.com/sgl-project/sglang/pull/33691) (merged 2026-08-08) — it lives on `lmsysorg/sglang-nightly:dev` (nightly) until th
@@ -56,7 +56,7 @@ import { benchmarks } from "/src/snippets/configs/internlm/intern-s2-mobius-benc
-  Speed and accuracy numbers apply to the BF16 checkpoint. They were measured with `--random-range-ratio 1.0`, `--flush-cache`, on 2×H200 TP=2 against `main @ e0828ee3` + PR [#336
```

### PR #59333 - [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode

- Link: https://github.com/sgl-project/sglang/pull/59333
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/interns2_mobius.py`; associated commits `21a0050bd822`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +508/-212, 2014 patch lines available.

- `python/sglang/srt/models/interns2_mobius.py` modified +3/-2 (5 lines); hunks: -245,11 +245,12 @@ def record_slot(name, shard_id=None, expert_id=None):; symbols: record_slot

```diff
diff -- python/sglang/srt/models/interns2_mobius.py
@@ -245,11 +245,12 @@ def record_slot(name, shard_id=None, expert_id=None):
+        name = _normalize_mobius_weight_name(source_name)
+        if owner.visual is None and name.startswith(owner.vision_weight_prefixes):
+            continue
-        name = _normalize_mobius_weight_name(source_name)
```

### PR #59057 - [Doc] [Intel] cookbook: Add BMG configs for FLUX 3 Action and Pi0.5, and fix Intern-S2-Preview Xeon flag

- Link: https://github.com/sgl-project/sglang/pull/59057
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/internlm/intern-s2-preview.jsx`; associated commits `03e998a31cfd`
- Generated inventory (not a manual audit): GitHub files API, 5 files, +40/-13, 137 patch lines available.

- `docs/src/snippets/configs/internlm/intern-s2-preview.jsx` modified +1/-0 (1 lines); hunks: -63,6 +63,7 @@ export const config = (() => {

```diff
diff -- docs/src/snippets/configs/internlm/intern-s2-preview.jsx
@@ -63,6 +63,7 @@ export const config = (() => {
+      flags.push('  --trust-remote-code');
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
