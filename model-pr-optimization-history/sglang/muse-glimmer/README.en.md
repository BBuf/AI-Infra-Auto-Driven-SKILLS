# SGLang Muse Glimmer Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` | [#34271](https://github.com/sgl-project/sglang/pull/34271), [#34278](https://github.com/sgl-project/sglang/pull/34278), [#34281](https://github.com/sgl-project/sglang/pull/34281), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#44527](https://github.com/sgl-project/sglang/pull/44527), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938) |
| `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx` | [#59497](https://github.com/sgl-project/sglang/pull/59497) |
| `docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx` | [#59497](https://github.com/sgl-project/sglang/pull/59497) |
| `docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx` | [#59497](https://github.com/sgl-project/sglang/pull/59497) |
| `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` | [#34271](https://github.com/sgl-project/sglang/pull/34271), [#51951](https://github.com/sgl-project/sglang/pull/51951) |
| `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` | [#34271](https://github.com/sgl-project/sglang/pull/34271), [#34323](https://github.com/sgl-project/sglang/pull/34323), [#34626](https://github.com/sgl-project/sglang/pull/34626), [#47990](https://github.com/sgl-project/sglang/pull/47990), [#50798](https://github.com/sgl-project/sglang/pull/50798), [#51951](https://github.com/sgl-project/sglang/pull/51951), [#54980](https://github.com/sgl-project/sglang/pull/54980), [#56375](https://github.com/sgl-project/sglang/pull/56375), [#57391](https://github.com/sgl-project/sglang/pull/57391) |
| `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#51951](https://github.com/sgl-project/sglang/pull/51951) |
| `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B-NVFP4.json` | [#59497](https://github.com/sgl-project/sglang/pull/59497) |
| `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B.json` | [#59497](https://github.com/sgl-project/sglang/pull/59497) |
| `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#51951](https://github.com/sgl-project/sglang/pull/51951) |
| `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` | [#37087](https://github.com/sgl-project/sglang/pull/37087), [#40971](https://github.com/sgl-project/sglang/pull/40971) |
| `python/sglang/srt/configs/muse_glimmer.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#34524](https://github.com/sgl-project/sglang/pull/34524), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#44624](https://github.com/sgl-project/sglang/pull/44624) |
| `python/sglang/srt/configs/muse_glimmer_processing.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262) |
| `python/sglang/srt/function_call/muse_glimmer_detector.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#34781](https://github.com/sgl-project/sglang/pull/34781), [#44666](https://github.com/sgl-project/sglang/pull/44666) |
| `python/sglang/srt/function_call/muse_glimmer_format.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#51173](https://github.com/sgl-project/sglang/pull/51173) |
| `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#37210](https://github.com/sgl-project/sglang/pull/37210) |
| `python/sglang/srt/models/muse_glimmer.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#37510](https://github.com/sgl-project/sglang/pull/37510), [#39538](https://github.com/sgl-project/sglang/pull/39538), [#40357](https://github.com/sgl-project/sglang/pull/40357), [#44624](https://github.com/sgl-project/sglang/pull/44624), [#44845](https://github.com/sgl-project/sglang/pull/44845), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#50855](https://github.com/sgl-project/sglang/pull/50855), [#55842](https://github.com/sgl-project/sglang/pull/55842), ... (15 total) |
| `python/sglang/srt/multimodal/processors/muse_glimmer.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#47731](https://github.com/sgl-project/sglang/pull/47731) |
| `test/registered/spec/dflash/test_muse_glimmer_dflash_assistant_gsm8k.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262) |
| `test/registered/unit/function_call/test_muse_glimmer_detector.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#53957](https://github.com/sgl-project/sglang/pull/53957) |
| `test/registered/unit/function_call/test_muse_glimmer_format.py` | [#37015](https://github.com/sgl-project/sglang/pull/37015), [#43503](https://github.com/sgl-project/sglang/pull/43503), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` | [#34262](https://github.com/sgl-project/sglang/pull/34262), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#37436](https://github.com/sgl-project/sglang/pull/37436), [#38238](https://github.com/sgl-project/sglang/pull/38238), [#50874](https://github.com/sgl-project/sglang/pull/50874) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 47
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 47
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-08-10 | [#34271](https://github.com/sgl-project/sglang/pull/34271) | merged | Muse Glimmer Cookbook | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-08-10 | [#34278](https://github.com/sgl-project/sglang/pull/34278) | merged | Muse Glimmer Cookbook: install from the PR branch | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-08-10 | [#34281](https://github.com/sgl-project/sglang/pull/34281) | merged | Muse Glimmer Cookbook: install from the PR branch | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-08-10 | [#34323](https://github.com/sgl-project/sglang/pull/34323) | merged | [Docs] Muse Glimmer cookbook: drop --speculative-dflash-block-size 5 | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` |
| 2026-08-11 | [#34262](https://github.com/sgl-project/sglang/pull/34262) | merged | [Feature] Add Muse Glimmer model support | `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py`, `test/registered/unit/function_call/test_muse_glimmer_detector.py` |
| 2026-08-12 | [#34524](https://github.com/sgl-project/sglang/pull/34524) | merged | Fix DFlash sliding attention causality defaults | `python/sglang/srt/configs/muse_glimmer.py` |
| 2026-08-12 | [#34626](https://github.com/sgl-project/sglang/pull/34626) | merged | [Docs] Use Meta's canonical Muse Glimmer GGUF filename | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` |
| 2026-08-14 | [#34781](https://github.com/sgl-project/sglang/pull/34781) | merged | fix(muse-glimmer): parse required/named tool calls natively | `python/sglang/srt/function_call/muse_glimmer_detector.py` |
| 2026-08-21 | [#35920](https://github.com/sgl-project/sglang/pull/35920) | merged | [Docs] Add --prerelease=allow to cookbook uv install commands | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-08-30 | [#37087](https://github.com/sgl-project/sglang/pull/37087) | merged | [Config] Round 5.2: the per-model declarations get their own modules | `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py`, `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `python/sglang/srt/configs/muse_glimmer.py` |
| 2026-09-05 | [#37510](https://github.com/sgl-project/sglang/pull/37510) | merged | Fix Muse Glimmer ModelOpt mixed weight mapping | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-09-07 | [#38238](https://github.com/sgl-project/sglang/pull/38238) | merged | chore: update CI test est_time values | `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` |
| 2026-09-07 | [#37436](https://github.com/sgl-project/sglang/pull/37436) | merged | [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines) | `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`, `.github/workflows/pr-test-multimodal-gen.yml`, `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-09-13 | [#37015](https://github.com/sgl-project/sglang/pull/37015) | merged | [Test] Add unit test for muse_glimmer_format | `test/registered/unit/function_call/test_muse_glimmer_format.py` |
| 2026-09-22 | [#40357](https://github.com/sgl-project/sglang/pull/40357) | merged | [MM] Keep scheduler padding in packed token arrays | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-09-23 | [#39538](https://github.com/sgl-project/sglang/pull/39538) | merged | [CPU] Add fused_sigmod_mul_cpu operators to the Meta Muse Glimmer model. | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-09-23 | [#40971](https://github.com/sgl-project/sglang/pull/40971) | merged | [Refactor] Trim server configuration and runtime context comments | `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` |
| 2026-10-10 | [#43503](https://github.com/sgl-project/sglang/pull/43503) | merged | [CI] Drop CPU tests with no bug-catching signal and run Rust workspace tests in their own workflow | `test/registered/unit/function_call/test_muse_glimmer_format.py`, `python/sglang/srt/environ.py`, `python/sglang/kernels/ops/attention/decode_attention.py` |
| 2026-10-15 | [#44527](https://github.com/sgl-project/sglang/pull/44527) | merged | [Cookbook] Add cookbook for muse spark open | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-10-17 | [#44845](https://github.com/sgl-project/sglang/pull/44845) | merged | [Refactor] multimodal: Replace padding strategies with helpers | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-10-18 | [#44666](https://github.com/sgl-project/sglang/pull/44666) | merged | [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5) | `python/sglang/srt/function_call/muse_glimmer_detector.py` |
| 2026-10-19 | [#44624](https://github.com/sgl-project/sglang/pull/44624) | merged | [Feat] [CPU] model: Support Muse models on CPU | `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/configs/muse_glimmer.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_muse_glimmer_format.py` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/multimodal/processors/muse_glimmer.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-11-16 | [#50855](https://github.com/sgl-project/sglang/pull/50855) | merged | [Fix] muse-glimmer: Fix vision embedding order | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-11-17 | [#50874](https://github.com/sgl-project/sglang/pull/50874) | merged | [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check | `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`, `.github/workflows/pr-test-multimodal-gen.yml` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` |
| 2026-11-24 | [#51951](https://github.com/sgl-project/sglang/pull/51951) | merged | [Doc] cookbook: Use one hardware id, rtxpro6000, for the RTX PRO 6000 | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/function_call/test_muse_glimmer_format.py` |
| 2026-11-30 | [#50798](https://github.com/sgl-project/sglang/pull/50798) | merged | [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/function_call/test_muse_glimmer_format.py` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-12-09 | [#54980](https://github.com/sgl-project/sglang/pull/54980) | merged | [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` |
| 2026-12-10 | [#56375](https://github.com/sgl-project/sglang/pull/56375) | merged | [Doc] [CPU] cookbook: Add Intel Xeon CPU recipes for FireRed-Image-Edit and Hunyuan3D-2 | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` |
| 2026-12-10 | [#51173](https://github.com/sgl-project/sglang/pull/51173) | merged | [Fix] parser: Muse structured output frames the constrained answer (Muse Glimmer, Muse Spark Open) | `python/sglang/srt/function_call/muse_glimmer_format.py` |
| 2026-12-12 | [#57391](https://github.com/sgl-project/sglang/pull/57391) | merged | [Refactor] benchmark: Rename the three entries and remove `offline_throughput` | `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` |
| 2026-12-19 | [#59497](https://github.com/sgl-project/sglang/pull/59497) | merged | [Doc] cookbook: Add Muse Glimmer 1.5 cookbook | `docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx`, `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/muse_glimmer.py` |
| 2026-12-21 | [#59333](https://github.com/sgl-project/sglang/pull/59333) | merged | [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode | `python/sglang/srt/models/muse_glimmer.py` |

## Per-PR Diff Audit Cards

### PR #34271 - Muse Glimmer Cookbook

- Link: https://github.com/sgl-project/sglang/pull/34271
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `a6c34df0442b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +761/-10, 811 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0 (522 lines); hunks: -0,0 +1,522; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23; `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0 (205 lines); hunks: -0,0 +1,205.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0 (522 lines); hunks: -0,0 +1,522
  - `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0 (205 lines); hunks: -0,0 +1,205
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -0,0 +1,522 @@
+export const config = {
+  modelName: "Muse Glimmer",
+  supportedHardware: ["b200", "h200", "rtx5090", "rtx6000", "dgx-spark", "mac"],
+  hardware: [
+    // RTX 5090 and RTX PRO 6000 are Blackwell-generation but not in the shared
+    // HARDWARE_CATALOG (consumer/workstation cards, not the datacenter SKUs
diff -- docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx
@@ -0,0 +1,23 @@
+export const benchmarks = [
+  { match: { hw: "rtx5090", variant: "default", quant: "gguf",  strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtx5090", variant: "default", quant: "gguf",  strategy: "dflash",   nodes: "single" } },
+  { match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "dflash",   nodes: "single" } },
+  { match: { hw: "rtx6000", variant: "default", quant: "bf16",  strategy: "standard", nodes: "single" } },
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -0,0 +1,205 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0; `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34278 - Muse Glimmer Cookbook: install from the PR branch

- Link: https://github.com/sgl-project/sglang/pull/34278
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `d96b1533eac2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -19,7 +19,9 @@ See the official SGLang installation guide.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -19,7 +19,9 @@ See the official SGLang installation guide
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -19,7 +19,9 @@ See the [official SGLang installation guide](../../../docs/get-started/install)
-uv pip install sglang
+# Muse Glimmer support is not in a release yet -- install the commit from
+# https://github.com/sgl-project/sglang/pull/34262
+uv pip install "sglang[all] @ git+https://github.com/sgl-project/sglang@caa91b7d01ca610bb2e37bc095af6e427aa7e358#subdirectory=python"
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34281 - Muse Glimmer Cookbook: install from the PR branch

- Link: https://github.com/sgl-project/sglang/pull/34281
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `d95e824a4976`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +4/-2, 14 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2 (6 lines); hunks: -19,9 +19,11 @@ See the official SGLang installation guide.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2 (6 lines); hunks: -19,9 +19,11 @@ See the official SGLang installation guide
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -19,9 +19,11 @@ See the [official SGLang installation guide](../../../docs/get-started/install)
-# Muse Glimmer support is not in a release yet -- install the commit from
+# Muse Glimmer support is not in a release yet -- build the PR branch:
-uv pip install "sglang[all] @ git+https://github.com/sgl-project/sglang@caa91b7d01ca610bb2e37bc095af6e427aa7e358#subdirectory=python"
+git clone -b muse-glimmer https://github.com/sgl-project/sglang.git
+cd sglang
+uv pip install -e "python[all]"
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34323 - [Docs] Muse Glimmer cookbook: drop --speculative-dflash-block-size 5

- Link: https://github.com/sgl-project/sglang/pull/34323
- Status/date: merged / 2026-08-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `b86c90215f5a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-11, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11 (12 lines); hunks: -127,8 +127,7 @@ export const config = {; -164,7 +163,6 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11 (12 lines); hunks: -127,8 +127,7 @@ export const config = {; -164,7 +163,6 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -127,8 +127,7 @@ export const config = {
-                  "--speculative-draft-model-path {{DRAFT_PATH}}",
-                  "--speculative-dflash-block-size 5"] },
+                  "--speculative-draft-model-path {{DRAFT_PATH}}"] },
@@ -164,7 +163,6 @@ export const config = {
-        "--speculative-dflash-block-size 5",
@@ -214,7 +212,6 @@ export const config = {
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34262 - [Feature] Add Muse Glimmer model support

- Link: https://github.com/sgl-project/sglang/pull/34262
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/configs/muse_glimmer_processing.py`, `python/sglang/srt/function_call/muse_glimmer_detector.py`, `python/sglang/srt/function_call/muse_glimmer_format.py`, `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` and 10 files; associated commits `fde9ad253161`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 47 files, +5009/-50, 5837 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` added +1027/-0 (1027 lines); hunks: -0,0 +1,1027; symbols: _vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP, __init__, touching `_vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP`; `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: flatten_rc_config, ModelArgs, from_dict, __post_init__, touching `flatten_rc_config, ModelArgs, from_dict`; `test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0 (432 lines); hunks: -0,0 +1,432; symbols: atem, TestMuseGlimmerDetector, setUp, parse, touching `atem, TestMuseGlimmerDetector, setUp`; `python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor, _preprocess, touching `get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` added +1027/-0 (1027 lines); hunks: -0,0 +1,1027; symbols: _vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP, __init__
  - `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: flatten_rc_config, ModelArgs, from_dict, __post_init__
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0 (432 lines); hunks: -0,0 +1,432; symbols: atem, TestMuseGlimmerDetector, setUp, parse
  - `python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor, _preprocess
  - `python/sglang/srt/configs/muse_glimmer.py` added +282/-0 (282 lines); hunks: -0,0 +1,282; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__, MuseGlimmerConfig
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -0,0 +1,1027 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py
@@ -0,0 +1,740 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- test/registered/unit/function_call/test_muse_glimmer_detector.py
@@ -0,0 +1,432 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` added +1027/-0; `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0; `python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0; `python/sglang/srt/configs/muse_glimmer.py` added +282/-0; `python/sglang/srt/function_call/muse_glimmer_detector.py` added +259/-0; `python/sglang/srt/multimodal/processors/muse_glimmer.py` added +61/-0
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_detector.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34524 - Fix DFlash sliding attention causality defaults

- Link: https://github.com/sgl-project/sglang/pull/34524
- Status/date: merged / 2026-08-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/muse_glimmer.py`; associated commits `0dab252ffcfe`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-11, 49 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7; symbols: MuseGlimmerAssistantConfig, touching `MuseGlimmerAssistantConfig`.
- Code diff details:
  - `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7; symbols: MuseGlimmerAssistantConfig
- Key code excerpts:

```diff
diff -- python/sglang/srt/configs/muse_glimmer.py
@@ -28,6 +28,7 @@
+    is_causal = False
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34626 - [Docs] Use Meta's canonical Muse Glimmer GGUF filename

- Link: https://github.com/sgl-project/sglang/pull/34626
- Status/date: merged / 2026-08-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `198b7e924031`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -63,7 +63,7 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -63,7 +63,7 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -63,7 +63,7 @@ export const config = {
-    "default|gguf": "meta-models/Muse-Glimmer-30B-GGUF/muse-glimmer-30B-kquant-17gb.gguf",
+    "default|gguf": "meta-models/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34781 - fix(muse-glimmer): parse required/named tool calls natively

- Link: https://github.com/sgl-project/sglang/pull/34781
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/muse_glimmer_detector.py`; associated commits `42e8718d3da7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +5/-0, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0 (5 lines); hunks: -251,6 +251,11 @@ def _consume_body(; symbols: _consume_body, supports_structural_tag, parses_required_natively, structure_info, touching `_consume_body, supports_structural_tag, parses_required_natively`.
- Code diff details:
  - `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0 (5 lines); hunks: -251,6 +251,11 @@ def _consume_body(; symbols: _consume_body, supports_structural_tag, parses_required_natively, structure_info
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/muse_glimmer_detector.py
@@ -251,6 +251,11 @@ def _consume_body(
+    def parses_required_natively(self) -> bool:
+        """The model only ever emits ATEM tool calls, so the JSON-array grammar
+        the default required/named path forces cannot parse its output."""
+        return True
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/muse_glimmer_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- Link: https://github.com/sgl-project/sglang/pull/35920
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `fe8f9d7457c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +36/-32, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ pip install uv.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ pip install uv
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -23,7 +23,7 @@ pip install uv
-uv pip install -e "python[all]"
+uv pip install --prerelease=allow -e "python[all]"
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- Link: https://github.com/sgl-project/sglang/pull/37087
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`; associated commits `e51a3ae65e34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +2898/-1730, 5205 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: _muse_glimmer_fp4_gemm_runner_overrides, touching `_muse_glimmer_fp4_gemm_runner_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: _muse_glimmer_fp4_gemm_runner_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py
@@ -0,0 +1,24 @@
+"""Config-time override declarations for muse_glimmer.
+Architectures: MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration.
+"""
+import logging
+from typing import Any
+from sglang.srt.arg_groups.model_override_base import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- Link: https://github.com/sgl-project/sglang/pull/37210
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py`, `python/sglang/srt/models/muse_glimmer.py`, `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; associated commits `28262c20df6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1411 files, +7767/-8177, 38144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2 (3 lines); hunks: -182,8 +182,7 @@ def flatten_rc_config(config: dict) -> dict:; symbols: flatten_rc_config, touching `flatten_rc_config`; `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2 (3 lines); hunks: -400,8 +400,7 @@ def test_stream_end_flushes_partial_marker(self):; symbols: test_stream_end_flushes_partial_marker, touching `test_stream_end_flushes_partial_marker`; `python/sglang/srt/configs/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -26,15 +26,13; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__, touching `MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__`; `python/sglang/srt/models/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -522,7 +522,6 @@ def forward(; -611,7 +610,6 @@ def forward(; symbols: forward, MuseGlimmerVisionRotaryEmbedding, __init__, MuseGlimmerVisionModel, touching `forward, MuseGlimmerVisionRotaryEmbedding, __init__`.
- Code diff details:
  - `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2 (3 lines); hunks: -182,8 +182,7 @@ def flatten_rc_config(config: dict) -> dict:; symbols: flatten_rc_config
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2 (3 lines); hunks: -400,8 +400,7 @@ def test_stream_end_flushes_partial_marker(self):; symbols: test_stream_end_flushes_partial_marker
  - `python/sglang/srt/configs/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -26,15 +26,13; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__
  - `python/sglang/srt/models/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -522,7 +522,6 @@ def forward(; -611,7 +610,6 @@ def forward(; symbols: forward, MuseGlimmerVisionRotaryEmbedding, __init__, MuseGlimmerVisionModel
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +5/-6 (11 lines); hunks: -98,14 +98,13 @@ def _raw_weights(args):; symbols: _raw_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py
@@ -182,8 +182,7 @@ def flatten_rc_config(config: dict) -> dict:
-            f"RC config has hidden_activation={activation!r}; this port "
-            "hardcodes silu"
+            f"RC config has hidden_activation={activation!r}; this port hardcodes silu"
diff -- test/registered/unit/function_call/test_muse_glimmer_detector.py
@@ -400,8 +400,7 @@ def test_stream_end_flushes_partial_marker(self):
-            " to=self<|message|>r<|eom|>"
-            "<|start|>assistant to=user<|message|>answer<|st"
+            " to=self<|message|>r<|eom|><|start|>assistant to=user<|message|>answer<|st"
diff -- python/sglang/srt/configs/muse_glimmer.py
@@ -26,15 +26,13 @@
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -522,7 +522,6 @@ def forward(
@@ -611,7 +610,6 @@ def forward(
diff -- test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py
@@ -98,14 +98,13 @@ def _raw_weights(args):
-                p
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2; `python/sglang/srt/configs/muse_glimmer.py` modified +0/-2; `python/sglang/srt/models/muse_glimmer.py` modified +0/-2
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2; `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +5/-6
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37510 - Fix Muse Glimmer ModelOpt mixed weight mapping

- Link: https://github.com/sgl-project/sglang/pull/37510
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `991368d8800c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +84/-15, 144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +20/-15 (35 lines); hunks: -13,7 +13,6; -57,7 +56,7; symbols: _vendor_weight_name, get_attention_sliding_window_size, load_weights, MuseGlimmerForConditionalGeneration, touching `_vendor_weight_name, get_attention_sliding_window_size, load_weights`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +20/-15 (35 lines); hunks: -13,7 +13,6; -57,7 +56,7; symbols: _vendor_weight_name, get_attention_sliding_window_size, load_weights, MuseGlimmerForConditionalGeneration
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -13,7 +13,6 @@
-import re
@@ -57,7 +56,7 @@
-from sglang.srt.models.utils import apply_qk_norm, permute_inv
+from sglang.srt.models.utils import WeightsMapper, apply_qk_norm, permute_inv
@@ -84,22 +83,26 @@
-# Vendor tensor names -> this port's; applied simultaneously.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +20/-15
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38238 - chore: update CI test est_time values

- Link: https://github.com/sgl-project/sglang/pull/38238
- Status/date: merged / 2026-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; associated commits `6252993afe07`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1016 files, +1051/-1051, 9214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7.
- Code diff details:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
- Key code excerpts:

```diff
diff -- test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py
@@ -23,7 +23,7 @@
-register_cpu_ci(est_time=6, suite="base-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37436 - [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines)

- Link: https://github.com/sgl-project/sglang/pull/37436
- Status/date: merged / 2026-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; associated commits `4d23a4fa6d06`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 199 files, +1186/-11813, 14286 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2 (3 lines); hunks: -20,10 +20,9; `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:; `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides, touching `_minicpm_sala_overrides`; `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7.
- Code diff details:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2 (3 lines); hunks: -20,10 +20,9
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides
  - `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7
  - `python/sglang/srt/server_args.py` modified +1/-2 (3 lines); hunks: -797,8 +797,7 @@ def m3_fp8_attn_gemm_enabled(args) -> bool:; symbols: m3_fp8_attn_gemm_enabled, _underscore_field_names
- Key code excerpts:

```diff
diff -- test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py
@@ -20,10 +20,9 @@
-from sglang.test.ci.ci_register import register_cpu_ci, register_mlx_ci
+from sglang.test.ci.ci_register import register_mlx_ci
-register_cpu_ci(est_time=10, suite="base-a-test-cpu")
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -119,17 +119,16 @@ jobs:
-          CONTINUE_ON_ERROR_FLAG: ${{ inputs.continue_on_error == 'true' && '--continue-on-error' || '' }}
-          PARTITION_PLAN_JSON: ${{ needs.compute-diffusion-partitions.outputs.plan-1gpu }}
+          DIFFUSION_CONTINUE_ON_ERROR: ${{ inputs.continue_on_error }}
+          DIFFUSION_PARTITION_ID: ${{ matrix.part }}
+          DIFFUSION_TOTAL_PARTITIONS: ${{ needs.compute-diffusion-partitions.outputs['partition-count-1gpu'] }}
+          DIFFUSION_PARTITION_PLAN_JSON: ${{ needs.compute-diffusion-partitions.outputs.plan-1gpu }}
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any) -> dict:
-        # Literal keys keep the written-field set statically derivable; a loop
-        # variable hides it from the census in test_chain_read_ratchet.py.
+        # Keep the three backend decisions explicit so each resolved field is
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40; `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2; `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2; `python/sglang/srt/server_args.py` modified +1/-2
- Risk and verification: The selected diff files include tests in `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37015 - [Test] Add unit test for muse_glimmer_format

- Link: https://github.com/sgl-project/sglang/pull/37015
- Status/date: merged / 2026-09-13
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_muse_glimmer_format.py`; associated commits `d24eacaecd56`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +200/-0, 201 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected, touching `TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker`.
- Code diff details:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -0,0 +1,200 @@
+"""Unit tests for muse_glimmer_format helpers — no server, no model loading.
+These functions decide, while a Muse Glimmer stream is still arriving, whether
+to emit text now or hold it back because it might still become a channel header
+or ATEM marker. A wrong True/False here either leaks markup into assistant
+content or swallows real text until the next chunk (which may never come).
+"""
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- Link: https://github.com/sgl-project/sglang/pull/40357
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `b77833c50462`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 64 files, +376/-110, 1458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -977,7 +978,7 @@ def __init__(; symbols: __init__, pad_input_ids, touching `__init__, pad_input_ids`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -977,7 +978,7 @@ def __init__(; symbols: __init__, pad_input_ids
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -13,6 +13,7 @@
+from array import array
@@ -977,7 +978,7 @@ def __init__(
-    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39538 - [CPU] Add fused_sigmod_mul_cpu operators to the Meta Muse Glimmer model.

- Link: https://github.com/sgl-project/sglang/pull/39538
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `0b0f94726555`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +12/-2, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +12/-2 (14 lines); hunks: -58,12 +58,22; -302,7 +312,7 @@ def forward(; symbols: fused_sigmoid_mul, forward, touching `fused_sigmoid_mul, forward`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +12/-2 (14 lines); hunks: -58,12 +58,22; -302,7 +312,7 @@ def forward(; symbols: fused_sigmoid_mul, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -58,12 +58,22 @@
-from sglang.srt.utils import add_prefix, is_cuda
+from sglang.srt.utils import add_prefix, is_cpu, is_cuda
+_is_cpu = is_cpu()
+elif _is_cpu:
+    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu
+    def fused_sigmoid_mul(x, gate, inplace=True):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +12/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- Link: https://github.com/sgl-project/sglang/pull/40971
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`; associated commits `f766397f2eda`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 53 files, +256/-1199, 2483 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for muse_glimmer.
-Architectures: MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration.
-"""
+"""Config-time override declarations for muse_glimmer."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43503 - [CI] Drop CPU tests with no bug-catching signal and run Rust workspace tests in their own workflow

- Link: https://github.com/sgl-project/sglang/pull/43503
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_muse_glimmer_format.py`; associated commits `c55790d38ba0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 126 files, +159/-6444, 8036 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9 (9 lines); hunks: -185,15 +185,6 @@ def test_complete_message_wins_over_whitespace_in_recipient...; symbols: test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token, test_max_marker_covers_function_calls_open, touching `test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token`; `python/sglang/srt/environ.py` modified +3/-3 (6 lines); hunks: -385,9 +385,6 @@ class Envs:; -1987,6 +1984,9 @@ def apply(self, old_name: str):; symbols: Envs, apply, touching `Envs, apply`; `python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2 (4 lines); hunks: -77,8 +77,8 @@ class _MlaBucket(NamedTuple):; symbols: _MlaBucket, touching `_MlaBucket`.
- Code diff details:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9 (9 lines); hunks: -185,15 +185,6 @@ def test_complete_message_wins_over_whitespace_in_recipient...; symbols: test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token, test_max_marker_covers_function_calls_open
  - `python/sglang/srt/environ.py` modified +3/-3 (6 lines); hunks: -385,9 +385,6 @@ class Envs:; -1987,6 +1984,9 @@ def apply(self, old_name: str):; symbols: Envs, apply
  - `python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2 (4 lines); hunks: -77,8 +77,8 @@ class _MlaBucket(NamedTuple):; symbols: _MlaBucket
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -185,15 +185,6 @@ def test_complete_message_wins_over_whitespace_in_recipient(self):
-class TestMarkerLengthInvariants(CustomTestCase):
-    def test_max_channel_marker_tracks_the_longest_framing_token(self):
-        self.assertEqual(MAX_CHANNEL_MARKER, max(len(m) for m in _CHANNEL_MARKERS))
-    def test_max_marker_covers_function_calls_open(self):
-        self.assertEqual(MAX_MARKER, max(MAX_CHANNEL_MARKER, len(FUNCTION_CALLS_OPEN)))
-        self.assertGreaterEqual(MAX_MARKER, len(INVOKE_OPEN))
diff -- python/sglang/srt/environ.py
@@ -385,9 +385,6 @@ class Envs:
-    # Set to true by the check-changes CI job when a PR touches no Rust workspace
-    # inputs; default false so local and scheduled runs never skip the cargo tests.
-    SGLANG_SKIP_RUST_TESTS = EnvBool(False)
@@ -1987,6 +1984,9 @@ def apply(self, old_name: str):
+    "SGLANG_SKIP_RUST_TESTS": _DeprecatedEnv(
+        note="The Rust tests run in pr-test-rust-workspace.yml now."
diff -- python/sglang/kernels/ops/attention/decode_attention.py
@@ -77,8 +77,8 @@ class _MlaBucket(NamedTuple):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9
  - runtime: `python/sglang/srt/environ.py` modified +3/-3; `python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44527 - [Cookbook] Add cookbook for muse spark open

- Link: https://github.com/sgl-project/sglang/pull/44527
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `a8aaf95b58e0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1206/-20, 1411 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -1,7 +1,6 @@
-tag: NEW
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- Link: https://github.com/sgl-project/sglang/pull/44845
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `e01dfd3cbc53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +424/-280, 1714 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +2/-4 (6 lines); hunks: -48,8 +48,8; -989,9 +989,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_image_feature, touching `__init__, pad_input_ids, get_image_feature`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-4 (6 lines); hunks: -48,8 +48,8; -989,9 +989,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_image_feature
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -48,8 +48,8 @@
-    MultiModalityDataPaddingPatternMultimodalTokens,
+    pad_mm_tokens,
@@ -989,9 +989,7 @@ def __init__(
-        return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
-            input_ids, mm_inputs
-        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44666 - [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5)

- Link: https://github.com/sgl-project/sglang/pull/44666
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/muse_glimmer_detector.py`; associated commits `d33dd0566a1a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 82 files, +9175/-224, 10625 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7; symbols: _is_tool_channel, touching `_is_tool_channel`.
- Code diff details:
  - `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7; symbols: _is_tool_channel
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/muse_glimmer_detector.py
@@ -38,7 +38,7 @@
-_NON_TOOL_RECIPIENTS = frozenset({"self", "user"})
+_NON_TOOL_RECIPIENTS = frozenset({"commentary", "self", "user"})
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/muse_glimmer_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44624 - [Feat] [CPU] model: Support Muse models on CPU

- Link: https://github.com/sgl-project/sglang/pull/44624
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/models/muse_glimmer.py`; associated commits `9a93a17c080b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +30/-4, 103 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +6/-4 (10 lines); hunks: -595,7 +595,8 @@ def __init__(; -644,7 +645,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/configs/muse_glimmer.py` modified +6/-0 (6 lines); hunks: -51,12 +51,17 @@ def __init__(; -140,6 +145,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +6/-4 (10 lines); hunks: -595,7 +595,8 @@ def __init__(; -644,7 +645,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/configs/muse_glimmer.py` modified +6/-0 (6 lines); hunks: -51,12 +51,17 @@ def __init__(; -140,6 +145,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -595,7 +595,8 @@ def __init__(
-            projection_size=config.hidden_size,
+            head_dim=config.head_dim,
+            projection_size=config.num_attention_heads * config.head_dim,
@@ -644,7 +645,7 @@ def __init__(
-            config.hidden_size // config.num_attention_heads, config.rope_theta
+            config.head_dim, config.rope_theta
diff -- python/sglang/srt/configs/muse_glimmer.py
@@ -51,12 +51,17 @@ def __init__(
+        head_dim: Optional[int] = None,
+        # Pinned so it survives CPU TP padding of num_attention_heads.
+        self.head_dim = (
+            head_dim if head_dim is not None else hidden_size // num_attention_heads
+        )
@@ -140,6 +145,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +6/-4; `python/sglang/srt/configs/muse_glimmer.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/configs/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46481 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/46481
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_muse_glimmer_format.py`; associated commits `fb40bdcff3b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1142 files, +1170/-1170, 10330 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7.
- Code diff details:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -24,7 +24,7 @@
-register_cpu_ci(est_time=1, suite="base-a-test-cpu")
+register_cpu_ci(est_time=11, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- Link: https://github.com/sgl-project/sglang/pull/47731
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/multimodal/processors/muse_glimmer.py`; associated commits `efdcb420c75e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 597 files, +1964/-2096, 9318 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -51,7 +51,8; `python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -51,7 +51,8
  - `python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -51,7 +51,8 @@
-from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem
+from sglang.srt.managers.schedule_batch import MultimodalInputs
diff -- python/sglang/srt/multimodal/processors/muse_glimmer.py
@@ -15,7 +15,7 @@
-from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
+from sglang.srt.managers.req_types import MultimodalProcessorOutput
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1; `python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/multimodal/processors/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ export const config = {; `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ export const config = {
  - `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19
  - `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0
  - `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
  - `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -86,7 +86,7 @@ export const config = {
-`python3 -m sglang.bench_serving \\
+`python3 -m sglang.benchmark.serving \\
diff -- python/sglang/srt/models/deepseek_v4.py
@@ -91,7 +91,11 @@
-from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
+from sglang.srt.layers.linear import (
+    ColumnParallelLinear,
+    ReplicatedLinear,
+    RowParallelLinear,
+)
diff -- python/sglang/srt/layers/attention/nsa/__init__.py
@@ -1,11 +0,0 @@
-# [Deprecated] attention/nsa/ is a thin re-export shim for backward compatibility.
-# Use attention/dsa/ instead. This directory will be removed in a future release.
-import warnings
-warnings.warn(
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +14/-11; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/transform_index.py` removed +0/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py`, `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- Link: https://github.com/sgl-project/sglang/pull/48087
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `751fa99d7e9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 134 files, +646/-672, 2382 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -51,8 +51,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -43,6 +43,7; -59,7 +60,7.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -43,6 +43,7; -59,7 +60,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -43,6 +43,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -59,7 +60,7 @@
-from sglang.srt.utils import add_prefix, is_cpu, is_cuda
+from sglang.srt.utils import is_cpu, is_cuda
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50855 - [Fix] muse-glimmer: Fix vision embedding order

- Link: https://github.com/sgl-project/sglang/pull/50855
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `5dfa6c8ab6ad`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +3/-1 (4 lines); hunks: -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(; symbols: muse_glimmer_bilinear_pos_embed_lookup, touching `muse_glimmer_bilinear_pos_embed_lookup`.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +3/-1 (4 lines); hunks: -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(; symbols: muse_glimmer_bilinear_pos_embed_lookup
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(
-        t, h, w = int(t), int(h), int(w)
+        # Matches the trainer reference, which samples the position grid with
+        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.
+        t, h, w = int(t), int(w), int(h)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- Link: https://github.com/sgl-project/sglang/pull/50874
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; associated commits `31e55a512052`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 972 files, +2408/-5845, 18337 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7; `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:.
- Code diff details:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- Key code excerpts:

```diff
diff -- test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py
@@ -23,7 +23,7 @@
-register_mlx_ci(est_time=6, suite="stage-a-unit-test-mlx")
+register_mlx_ci(est_time=6, suite="extra-unit-test-mlx")
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -77,7 +77,8 @@ jobs:
-      runner_config: diffusion-1-gpu-h100
+      stage: base-b-diffusion
+      runner_config: 1-gpu-large
@@ -91,7 +92,8 @@ jobs:
-      runner_config: diffusion-1-gpu-5090
+      stage: base-b-diffusion
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- Risk and verification: The selected diff files include tests in `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0 (6 lines); hunks: -0,0 +1,6; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6.
- Code diff details:
  - `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"rtx5090","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=rtx5090&variant=default&quant=nvfp4
+  {"hw":"rtx6000","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=rtx6000&variant=default&quant=nvfp4
+  {"hw":"dgx-spark","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=dgx-spark&variant=default&quant=n
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=b200&variant=default&quant=nvfp4&strat
+]
diff -- python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json
@@ -0,0 +1,6 @@
+[
+  {"hw":"rtx6000","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=rtx6000&variant=default&quant=bf16&
+  {"hw":"dgx-spark","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=dgx-spark&variant=default&quant=b
+  {"hw":"h200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=h200&variant=default&quant=bf16&strate
+  {"hw":"b200","mode":null,"verified":"verified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Meta/MuseGlimmer#hw=b200&variant=default&quant=bf16&strate
+]
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51951 - [Doc] cookbook: Use one hardware id, rtxpro6000, for the RTX PRO 6000

- Link: https://github.com/sgl-project/sglang/pull/51951
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`; associated commits `f4858fcff9f6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 37 files, +116/-116, 867 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7 (14 lines); hunks: -1,14 +1,14; -105,7 +105,7 @@ export const config = {; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4 (8 lines); hunks: -4,10 +4,10 @@ export const benchmarks = [; `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7 (14 lines); hunks: -1,14 +1,14; -105,7 +105,7 @@ export const config = {
  - `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4 (8 lines); hunks: -4,10 +4,10 @@ export const benchmarks = [
  - `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6
  - `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -1,14 +1,14 @@
-  supportedHardware: ["b200", "h200", "rtx5090", "rtx6000", "dgx-spark", "mac"],
+  supportedHardware: ["b200", "h200", "rtx5090", "rtxpro6000", "dgx-spark", "mac"],
-    { id: "rtx6000",   label: "RTX PRO 6000", vram: "96GB",  vendor: "blackwell" },
+    { id: "rtxpro6000",   label: "RTX PRO 6000", vram: "96GB",  vendor: "blackwell" },
@@ -105,7 +105,7 @@ export const config = {
-    rtx6000: "lmsysorg/sglang:dev-muse-glimmer",
diff -- docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx
@@ -4,10 +4,10 @@ export const benchmarks = [
-  { match: { hw: "rtx6000", variant: "default", quant: "bf16",  strategy: "standard", nodes: "single" } },
-  { match: { hw: "rtx6000", variant: "default", quant: "bf16",  strategy: "dflash",   nodes: "single" } },
-  { match: { hw: "rtx6000", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" } },
-  { match: { hw: "rtx6000", variant: "default", quant: "nvfp4", strategy: "dflash",   nodes: "single" } },
+  { match: { hw: "rtxpro6000", variant: "default", quant: "bf16",  strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtxpro6000", variant: "default", quant: "bf16",  strategy: "dflash",   nodes: "single" } },
diff -- python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json
@@ -1,6 +1,6 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4
  - runtime: `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- Link: https://github.com/sgl-project/sglang/pull/53964
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_muse_glimmer_format.py`; associated commits `356e47594239`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 982 files, +475/-152267, 165295 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92 (92 lines); hunks: -9,16 +9,13; -30,44 +27,7; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected, touching `TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker`.
- Code diff details:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92 (92 lines); hunks: -9,16 +9,13; -30,44 +27,7; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -9,16 +9,13 @@
-    FUNCTION_CALLS_CLOSE,
-    INVOKE_CLOSE,
-    has_atem_markers,
@@ -30,44 +27,7 @@
-class TestHasAtemMarkers(CustomTestCase):
-    def test_invoke_open_is_a_marker(self):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50798 - [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models

- Link: https://github.com/sgl-project/sglang/pull/50798
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `80dc25fdc0b3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +375/-22, 777 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3 (26 lines); hunks: -1,9 +1,10; -32,7 +33,7 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3 (26 lines); hunks: -1,9 +1,10; -32,7 +33,7 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -1,9 +1,10 @@
-  supportedHardware: ["b200", "h200", "rtx5090", "rtxpro6000", "dgx-spark", "mac"],
+  supportedHardware: ["b200", "h200", "rtx5090", "rtxpro6000", "dgx-spark", "mac", "xeon"],
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
@@ -32,7 +33,7 @@ export const config = {
-  runModes: (s) => (s.hw === "mac" ? ["python"] : ["python", "docker"]),
+  runModes: (s) => (s.hw === "mac" || s.hw === "xeon" ? ["python"] : ["python", "docker"]),
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7.
- Code diff details:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/function_call/test_muse_glimmer_format.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7; `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7.
- Code diff details:
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
- Key code excerpts:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_detector.py
@@ -16,7 +16,7 @@
-register_cpu_ci(1.0, "base-a-test-cpu")
+register_cpu_ci(2, "base-a-test-cpu")
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -21,7 +21,7 @@
-register_cpu_ci(est_time=11, suite="base-a-test-cpu")
+register_cpu_ci(est_time=2, suite="base-a-test-cpu")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1; `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/function_call/test_muse_glimmer_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- Link: https://github.com/sgl-project/sglang/pull/55842
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `a64280166190`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +854/-1102, 2985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -40,6 +40,7; -58,7 +59,7.
- Code diff details:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -40,6 +40,7; -58,7 +59,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -40,6 +40,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -58,7 +59,7 @@
-from sglang.srt.models.utils import WeightsMapper, apply_qk_norm, permute_inv
+from sglang.srt.models.utils import WeightsMapper, permute_inv
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/muse_glimmer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #54980 - [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models

- Link: https://github.com/sgl-project/sglang/pull/54980
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `f35b8b9cd24d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +181/-26, 421 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1 (1 lines); hunks: -116,7 +116,6 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1 (1 lines); hunks: -116,7 +116,6 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -116,7 +116,6 @@ export const config = {
-    normalizeDeltas: (deltas, derived, base) => base.hw === "xeon" ? {} : deltas,
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #56375 - [Doc] [CPU] cookbook: Add Intel Xeon CPU recipes for FireRed-Image-Edit and Hunyuan3D-2

- Link: https://github.com/sgl-project/sglang/pull/56375
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `85cd04fee136`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +39/-22, 223 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7 @@ export const config = {.
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7 @@ export const config = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -4,7 +4,7 @@ export const config = {
-    { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #51173 - [Fix] parser: Muse structured output frames the constrained answer (Muse Glimmer, Muse Spark Open)

- Link: https://github.com/sgl-project/sglang/pull/51173
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/muse_glimmer_format.py`; associated commits `cec3a490e1fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +718/-53, 1146 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0 (16 lines); hunks: -8,6 +8,22.
- Code diff details:
  - `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0 (16 lines); hunks: -8,6 +8,22
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/muse_glimmer_format.py
@@ -8,6 +8,22 @@
+END_OF_TEXT = "<|end_of_text|>"
+# IDs from the Muse checkpoints' tokenizer_config.json (Glimmer and Spark Open
+# share the tokenizer).
+MUSE_SPECIAL_TOKEN_IDS = {
+    END_OF_TEXT: 200001,
+    EOM: 200007,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/muse_glimmer_format.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- Link: https://github.com/sgl-project/sglang/pull/57391
- Status/date: merged / 2026-12-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`; associated commits `c1e8dcc57aa1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 352 files, +8440/-8966, 17764 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -87,7 +87,7 @@ export const config = {; `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10; `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines).
- Code diff details:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -87,7 +87,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
  - `python/sglang/benchmark/server_traffic.py` added +2923/-0 (2923 lines)
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -87,7 +87,7 @@ export const config = {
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
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- Link: https://github.com/sgl-project/sglang/pull/54831
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `4629df29925d`
- Generated inventory (not a manual audit): GitHub files API, 128 files, +1671/-381, 2898 patch lines available.

- `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -2,6 +2,7 @@
+capabilities: [vlm, mllm, vqa]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -2,9 +2,11

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -2,9 +2,11 @@
-capabilities: [vlm, mllm, vqa]
+capabilities: [vlm, mllm, vqa, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #59497 - [Doc] cookbook: Add Muse Glimmer 1.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/59497
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx`, `docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B.json`; associated commits `17682c446e5f`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +678/-4, 736 patch lines available.

- `docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx` added +455/-0 (455 lines); hunks: -0,0 +1,455
- `docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx` added +21/-0 (21 lines); hunks: -0,0 +1,21
- `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx` added +184/-0 (184 lines); hunks: -0,0 +1,184
- `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B-NVFP4.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx
@@ -0,0 +1,455 @@
+// Muse Glimmer 1.5 — same architecture as Muse Glimmer 1.0 (MuseGlimmerForConditionalGeneration),
+// new weights. The recipes are specific to the 1.5 checkpoints:
+//   - DFlash-2 uses the matching BF16 or NVFP4 assistant. GGUF is Standard only.
+//   - NVFP4 is the vendor's ModelOpt repo, served with the vendor's flags
+//     (GETTING_STARTED.md in meta-models/Muse-Glimmer-1.5-30B);
+//   - no MLX artifact is published, so there is no Apple Silicon row.
diff -- docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx
@@ -0,0 +1,21 @@
+export const benchmarks = [
+  { match: { hw: "rtx5090", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtx5090", variant: "default", quant: "nvfp4", strategy: "dflash", nodes: "single" } },
+  { match: { hw: "rtxpro6000", variant: "default", quant: "gguf", strategy: "standard", nodes: "single" } },
+  { match: { hw: "rtxpro6000", variant: "default", quant: "bf16", strategy: "standard", nodes: "single" } },
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx
@@ -0,0 +1,184 @@
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `python/sglang/srt/models/muse_glimmer.py` modified +2/-9 (11 lines); hunks: -55,7 +55,7; -884,14 +884,7 @@ def set_dflash_layers_to_capture(self, layer_ids: List[int]):; symbols: set_dflash_layers_to_capture, load_weights

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -55,7 +55,7 @@
-from sglang.srt.model_loader.auto_loader import WeightsMapper
+from sglang.srt.model_loader.auto_loader import STANDARD_STACKED_MAPPING, WeightsMapper
@@ -884,14 +884,7 @@ def set_dflash_layers_to_capture(self, layer_ids: List[int]):
-        stacked_params_mapping = [
-            # (param_name, shard_name, shard_id)
-            ("qkv_proj", "q_proj", "q"),
```

### PR #59333 - [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode

- Link: https://github.com/sgl-project/sglang/pull/59333
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/muse_glimmer.py`; associated commits `21a0050bd822`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +508/-212, 2014 patch lines available.

- `python/sglang/srt/models/muse_glimmer.py` modified +14/-11 (25 lines); hunks: -52,6 +52,7; -61,7 +62,7; symbols: fused_sigmoid_mul, load_weights, MuseGlimmerForConditionalGeneration, __init__

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -52,6 +52,7 @@
+    require_vision_tower,
@@ -61,7 +62,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_parallel, should_skip_vision_tower
@@ -89,12 +90,12 @@ def fused_sigmoid_mul(x, gate, inplace=True):
-_VISION_NAME_FRAGMENTS = (
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
