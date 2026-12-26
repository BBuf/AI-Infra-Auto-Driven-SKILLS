# vLLM Llama 3.3 70B Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#62245](https://github.com/vllm-project/vllm/pull/62245), [#68680](https://github.com/vllm-project/vllm/pull/68680), [#69605](https://github.com/vllm-project/vllm/pull/69605) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 4
- Extra PRs preserved from existing docs: 11
- Total PRs in this document: 15
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-11-19 | [#28697](https://github.com/vllm-project/vllm/pull/28697) | merged | Add CPU support model | `docs/models/hardware_supported_models/cpu.md` |
| 2025-11-27 | [#29380](https://github.com/vllm-project/vllm/pull/29380) | merged | add xpu supported model and model id for cpu | `docs/models/hardware_supported_models/xpu.md`, `docs/models/hardware_supported_models/cpu.md` |
| 2026-01-24 | [#32963](https://github.com/vllm-project/vllm/pull/32963) | merged | Update CPU doc according to feedback | `docs/models/hardware_supported_models/cpu.md`, `docs/models/hardware_supported_models/xpu.md`, `docs/benchmarking/dashboard.md` |
| 2026-02-12 | [#34128](https://github.com/vllm-project/vllm/pull/34128) | merged | Vllm CPU benchmark suite improvement | `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` |
| 2026-03-09 | [#36398](https://github.com/vllm-project/vllm/pull/36398) | merged | Allow `markdownlint` to run locally | `docs/models/hardware_supported_models/xpu.md`, `docs/models/supported_models.md`, `docs/models/hardware_supported_models/cpu.md` |
| 2026-03-12 | [#35086](https://github.com/vllm-project/vllm/pull/35086) | merged | more models for vLLM Benchmark Suite | `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` |
| 2026-03-31 | [#38576](https://github.com/vllm-project/vllm/pull/38576) | merged | vLLM Benchmark Suite perf regression after PR#32723 | `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests.json`, `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` |
| 2026-05-15 | [#42607](https://github.com/vllm-project/vllm/pull/42607) | merged | Update Intel Xeon model list and vLLM Benchmark Suite BKMs | `docs/models/hardware_supported_models/cpu.md`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` |
| 2026-06-03 | [#44128](https://github.com/vllm-project/vllm/pull/44128) | merged | [Misc] Remove dead VLLM_RPC_TIMEOUT env var and fix profiling doc that references it | `vllm/envs.py`, `docs/contributing/profiling.md`, `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json` |
| 2026-06-16 | [#42726](https://github.com/vllm-project/vllm/pull/42726) | merged | [ZenCPU] Add zencpu Platform Runtime Logging and Docs | `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py`, `vllm/model_executor/layers/utils.py`, `docs/models/hardware_supported_models/cpu.md` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` |
| 2026-10-18 | [#62245](https://github.com/vllm-project/vllm/pull/62245) | merged | [Doc][Recipe] Fix for redhat fp8 xeon support issue | `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-25 | [#69605](https://github.com/vllm-project/vllm/pull/69605) | merged | [XPU] Enable XPU graph mode for 6 recipes | `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` |
| 2026-12-03 | [#68680](https://github.com/vllm-project/vllm/pull/68680) | merged | [ROCm][Recipe] Llama-3.3-70B-Instruct: add AMD FP8 variant (MI300X/MI325X/MI350X/MI355X, TP1) | `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` |

## Per-PR Diff Audit Cards

### PR #28697 - Add CPU support model

- Link: https://github.com/vllm-project/vllm/pull/28697
- Status/date: merged / 2025-11-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/28697 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +26/-0, 27 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add CPU support model"; model line: Llama 3.3 70B; category: docs/tests/CI; main diff: `docs/models/hardware_supported_models/cpu.md`; technical summary: Covers "Add CPU support model"; the main implementation surface is `docs/models/hardware_supported_models/cpu.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/models/hardware_supported_models/cpu.md` added +26/-0 (26 lines); hunks: -0,0 +1,26.
- Code diff details:
  - `docs/models/hardware_supported_models/cpu.md` added +26/-0 (26 lines); hunks: -0,0 +1,26
- Key code excerpts:

```diff
diff -- docs/models/hardware_supported_models/cpu.md
@@ -0,0 +1,26 @@
+# CPU - Intel® Xeon®
+## Supported Models
+### Text-only Language Models
+| Model                                | Architecture                             | Supported |
+|--------------------------------------|-------------------------------------------|-----------|
+| meta-llama/Llama-3.1 / 3.3           | LlamaForCausalLM                          | ✅        |
```

- Reviewed files:
  - docs: `docs/models/hardware_supported_models/cpu.md` added +26/-0
- Risk and verification: This is mostly docs/examples in `docs/models/hardware_supported_models/cpu.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29380 - add xpu supported model and model id for cpu

- Link: https://github.com/vllm-project/vllm/pull/29380
- Status/date: merged / 2025-11-27
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/29380 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +82/-9, 109 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "add xpu supported model and model id for cpu"; model line: Llama 3.3 70B; category: docs/tests/CI; main diff: `docs/models/hardware_supported_models/xpu.md`, `docs/models/hardware_supported_models/cpu.md`; technical summary: Covers "add xpu supported model and model id for cpu"; the main implementation surface is `docs/models/hardware_supported_models/xpu.md`, `docs/models/hardware_supported_models/cpu.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/models/hardware_supported_models/xpu.md` added +65/-0 (65 lines); hunks: -0,0 +1,65; `docs/models/hardware_supported_models/cpu.md` modified +17/-9 (26 lines); hunks: -1,25 +1,33.
- Code diff details:
  - `docs/models/hardware_supported_models/xpu.md` added +65/-0 (65 lines); hunks: -0,0 +1,65
  - `docs/models/hardware_supported_models/cpu.md` modified +17/-9 (26 lines); hunks: -1,25 +1,33
- Key code excerpts:

```diff
diff -- docs/models/hardware_supported_models/xpu.md
@@ -0,0 +1,65 @@
+# XPU - Intel® GPUs
+## Validated Hardware
+| Hardware                                 |
+| ----------------------------------------- |
+| [Intel® Arc™ Pro B-Series Graphics](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/workstations/b-series/overview.html)                   |
+## Supported Models
diff -- docs/models/hardware_supported_models/cpu.md
@@ -1,25 +1,33 @@
+## Validated Hardware
+| Hardware                                 |
+| ----------------------------------------- |
+| [Intel® Xeon® 6 Processors](https://www.intel.com/content/www/us/en/products/details/processors/xeon.html)                   |
+| [Intel® Xeon® 5 Processors](https://www.intel.com/content/www/us/en/products/docs/processors/xeon/5th-gen-xeon-scalable-processors.html)              |
-| meta-llama/Llama-3.1 / 3.3           | LlamaForCausalLM                          | ✅        |
```

- Reviewed files:
  - docs: `docs/models/hardware_supported_models/xpu.md` added +65/-0; `docs/models/hardware_supported_models/cpu.md` modified +17/-9
- Risk and verification: This is mostly docs/examples in `docs/models/hardware_supported_models/cpu.md`, `docs/models/hardware_supported_models/xpu.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #32963 - Update CPU doc according to feedback

- Link: https://github.com/vllm-project/vllm/pull/32963
- Status/date: merged / 2026-01-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32963 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +4/-4, 35 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update CPU doc according to feedback"; model line: Llama 3.3 70B; category: docs/tests/CI; main diff: `docs/models/hardware_supported_models/cpu.md`, `docs/models/hardware_supported_models/xpu.md`, `docs/benchmarking/dashboard.md`; technical summary: Covers "Update CPU doc according to feedback"; the main implementation surface is `docs/models/hardware_supported_models/cpu.md`, `docs/models/hardware_supported_models/xpu.md`, `docs/benchmarking/dashboard.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/models/hardware_supported_models/cpu.md` modified +1/-1 (2 lines); hunks: -7,7 +7,7; `docs/models/hardware_supported_models/xpu.md` modified +1/-1 (2 lines); hunks: -6,7 +6,7; `docs/benchmarking/dashboard.md` modified +2/-2 (4 lines); hunks: -13,14 +13,14 @@ For x86 CPU environment, please use the image with "-cpu" po....
- Code diff details:
  - `docs/models/hardware_supported_models/cpu.md` modified +1/-1 (2 lines); hunks: -7,7 +7,7
  - `docs/models/hardware_supported_models/xpu.md` modified +1/-1 (2 lines); hunks: -6,7 +6,7
  - `docs/benchmarking/dashboard.md` modified +2/-2 (4 lines); hunks: -13,14 +13,14 @@ For x86 CPU environment, please use the image with "-cpu" po...
- Key code excerpts:

```diff
diff -- docs/models/hardware_supported_models/cpu.md
@@ -7,7 +7,7 @@
-## Supported Models
+## Recommended Models
diff -- docs/models/hardware_supported_models/xpu.md
@@ -6,7 +6,7 @@
-## Supported Models
+## Recommended Models
diff -- docs/benchmarking/dashboard.md
@@ -13,14 +13,14 @@ For x86 CPU environment, please use the image with "-cpu" postfix. For AArch64 C
-export VLLM_COMMIT=1da94e673c257373280026f75ceb4effac80e892 # use full commit hash from the main branch
+export VLLM_COMMIT=7f42dc20bb2800d09faa72b26f25d54e26f1b694 # use full commit hash from the main branch
-docker run -it --entrypoint /bin/bash -v /data/huggingface:/root/.cache/huggingface -e HF_TOKEN=$HF_TOKEN -e ON_ARM64_CPU=1 --shm-size=16g --name vllm-cpu-ci public.ecr.aws/q9t5s3
+docker run -it --entrypoint /bin/bash -v /data/huggingface:/root/.cache/huggingface -e HF_TOKEN=$HF_TOKEN -e ON_CPU=1 --shm-size=16g --name vllm-cpu-ci public.ecr.aws/q9t5s3a7/vll
```

- Reviewed files:
  - docs: `docs/models/hardware_supported_models/cpu.md` modified +1/-1; `docs/models/hardware_supported_models/xpu.md` modified +1/-1; `docs/benchmarking/dashboard.md` modified +2/-2
- Risk and verification: This is mostly docs/examples in `docs/benchmarking/dashboard.md`, `docs/models/hardware_supported_models/cpu.md`, `docs/models/hardware_supported_models/xpu.md`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34128 - Vllm CPU benchmark suite improvement

- Link: https://github.com/vllm-project/vllm/pull/34128
- Status/date: merged / 2026-02-12
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/34128 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +802/-254, 1243 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Vllm CPU benchmark suite improvement"; model line: Llama 3.3 70B; category: performance/backend optimization; main diff: `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`; technical summary: Covers "Vllm CPU benchmark suite improvement"; the main implementation surface is `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +368/-77 (445 lines); hunks: -9,8 +9,10; -275,6 +277,131 @@ def _apply_two_decimals(; symbols: _apply_two_decimals, _sanitize_sheet_name, _group_to_sheet_base, _write_tables_to_excel_sheet, touching `_apply_two_decimals, _sanitize_sheet_name, _group_to_sheet_base`; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` added +283/-0 (283 lines); hunks: -0,0 +1,283; `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +87/-46 (133 lines); hunks: -1,6 +1,4; -9,6 +7,11; `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +0/-130 (130 lines); hunks: -148,136 +148,6.
- Code diff details:
  - `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +368/-77 (445 lines); hunks: -9,8 +9,10; -275,6 +277,131 @@ def _apply_two_decimals(; symbols: _apply_two_decimals, _sanitize_sheet_name, _group_to_sheet_base, _write_tables_to_excel_sheet
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` added +283/-0 (283 lines); hunks: -0,0 +1,283
  - `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +87/-46 (133 lines); hunks: -1,6 +1,4; -9,6 +7,11
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +0/-130 (130 lines); hunks: -148,136 +148,6
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-embed.json` added +41/-0 (41 lines); hunks: -0,0 +1,41
- Key code excerpts:

```diff
diff -- .buildkite/performance-benchmarks/scripts/compare-json-results.py
@@ -9,8 +9,10 @@
+from pathlib import Path
+import regex as re
@@ -275,6 +277,131 @@ def _apply_two_decimals(
+# -----------------------------
+# Export helpers (Excel + CSV)
+# -----------------------------
diff -- .buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json
@@ -0,0 +1,283 @@
+{
+  "defaults": {
+    "qps_list": [
+      "inf"
+    ],
+    "max_concurrency_list": [12, 16, 24, 32, 64, 128, 200],
diff -- .buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh
@@ -1,6 +1,4 @@
```

- Reviewed files:
  - other: `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +368/-77; `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +87/-46
  - tests: `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` added +283/-0; `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +0/-130; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-embed.json` added +41/-0
  - docs: `docs/getting_started/installation/cpu.md` modified +23/-1
- Risk and verification: The diff ships test coverage in `.buildkite/performance-benchmarks/tests/serving-tests-cpu-embed.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #36398 - Allow `markdownlint` to run locally

- Link: https://github.com/vllm-project/vllm/pull/36398
- Status/date: merged / 2026-03-09
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36398 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 47 files, +394/-392, 1933 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Allow `markdownlint` to run locally"; model line: Llama 3.3 70B; category: docs/tests/CI; main diff: `docs/models/hardware_supported_models/xpu.md`, `docs/models/supported_models.md`, `docs/models/hardware_supported_models/cpu.md`; technical summary: Covers "Allow `markdownlint` to run locally"; the main implementation surface is `docs/models/hardware_supported_models/xpu.md`, `docs/models/supported_models.md`, `docs/models/hardware_supported_models/cpu.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/models/hardware_supported_models/xpu.md` modified +40/-40 (80 lines); hunks: -2,63 +2,63; `docs/models/supported_models.md` modified +31/-31 (62 lines); hunks: -179,7 +179,7 @@ class MyConfig(PretrainedConfig):; -363,7 +363,7 @@ th {; symbols: MyConfig, touching `MyConfig`; `docs/models/hardware_supported_models/cpu.md` modified +16/-16 (32 lines); hunks: -2,32 +2,32; `docs/models/pooling_models.md` modified +7/-7 (14 lines); hunks: -31,7 +31,7 @@ vLLM will attempt to automatically convert the model according...; -46,7 +46,7 @@ Each pooling model in vLLM supports one or more of these tasks....
- Code diff details:
  - `docs/models/hardware_supported_models/xpu.md` modified +40/-40 (80 lines); hunks: -2,63 +2,63
  - `docs/models/supported_models.md` modified +31/-31 (62 lines); hunks: -179,7 +179,7 @@ class MyConfig(PretrainedConfig):; -363,7 +363,7 @@ th {; symbols: MyConfig
  - `docs/models/hardware_supported_models/cpu.md` modified +16/-16 (32 lines); hunks: -2,32 +2,32
  - `docs/models/pooling_models.md` modified +7/-7 (14 lines); hunks: -31,7 +31,7 @@ vLLM will attempt to automatically convert the model according...; -46,7 +46,7 @@ Each pooling model in vLLM supports one or more of these tasks...
  - `docs/features/reasoning_outputs.md` modified +1/-1 (2 lines); hunks: -12,7 +12,7 @@ Reasoning models return an additional `reasoning` field in the...
- Key code excerpts:

```diff
diff -- docs/models/hardware_supported_models/xpu.md
@@ -2,63 +2,63 @@
-| Hardware                                 |
-| ----------------------------------------- |
-| [Intel® Arc™ Pro B-Series Graphics](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/workstations/b-series/overview.html)                   |
+| Hardware |
+| -------- |
+| [Intel® Arc™ Pro B-Series Graphics](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/workstations/b-series/overview.html) |
diff -- docs/models/supported_models.md
@@ -179,7 +179,7 @@ class MyConfig(PretrainedConfig):
-|--------------|--------|-------------------|
+| ------------ | ------ | ----------------- |
@@ -363,7 +363,7 @@ th {
-|--------------|--------|-------------------|----------------------|---------------------------|
+| ------------ | ------ | ----------------- | -------------------- | ------------------------- |
@@ -387,7 +387,7 @@ th {
diff -- docs/models/hardware_supported_models/cpu.md
@@ -2,32 +2,32 @@
```

- Reviewed files:
  - docs: `docs/models/hardware_supported_models/xpu.md` modified +40/-40; `docs/models/supported_models.md` modified +31/-31; `docs/models/hardware_supported_models/cpu.md` modified +16/-16; `docs/models/pooling_models.md` modified +7/-7; `docs/features/reasoning_outputs.md` modified +1/-1; `docs/getting_started/installation/cpu.arm.inc.md` modified +27/-25
- Risk and verification: Runtime changes concentrate in `vllm/lora/ops/triton_ops/README_TUNING.md`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35086 - more models for vLLM Benchmark Suite

- Link: https://github.com/vllm-project/vllm/pull/35086
- Status/date: merged / 2026-03-12
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35086 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +800/-119, 1301 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "more models for vLLM Benchmark Suite"; model line: Llama 3.3 70B; category: performance/backend optimization; main diff: `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`; technical summary: Covers "more models for vLLM Benchmark Suite"; the main implementation surface is `.buildkite/performance-benchmarks/scripts/compare-json-results.py`, `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +301/-90 (391 lines); hunks: -7,12 +7,12; -33,6 +33,45; symbols: _find_concurrency_col, _normalize_concurrency_in_df, compare_data_columns, touching `_find_concurrency_col, _normalize_concurrency_in_df, compare_data_columns`; `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +361/-4 (365 lines); hunks: -12,6 +12,13 @@ DRY_RUN="${DRY_RUN:-0}"; -183,6 +190,304 @@ upload_to_buildkite() {; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +72/-0 (72 lines); hunks: -149,6 +149,39; -188,6 +221,45; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` added +37/-0 (37 lines); hunks: -0,0 +1,37.
- Code diff details:
  - `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +301/-90 (391 lines); hunks: -7,12 +7,12; -33,6 +33,45; symbols: _find_concurrency_col, _normalize_concurrency_in_df, compare_data_columns
  - `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +361/-4 (365 lines); hunks: -12,6 +12,13 @@ DRY_RUN="${DRY_RUN:-0}"; -183,6 +190,304 @@ upload_to_buildkite() {
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +72/-0 (72 lines); hunks: -149,6 +149,39; -188,6 +221,45
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` added +37/-0 (37 lines); hunks: -0,0 +1,37
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +12/-23 (35 lines); hunks: -72,17 +72,6; -106,20 +95,20
- Key code excerpts:

```diff
diff -- .buildkite/performance-benchmarks/scripts/compare-json-results.py
@@ -7,12 +7,12 @@
+from contextlib import nullcontext
-import regex as re
@@ -33,6 +33,45 @@
+# -----------------------------
+# Concurrency normalization (NEW, small)
+# -----------------------------
diff -- .buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh
@@ -12,6 +12,13 @@ DRY_RUN="${DRY_RUN:-0}"
+# Adaptive search controls
+ENABLE_ADAPTIVE_CONCURRENCY="${ENABLE_ADAPTIVE_CONCURRENCY:-0}"
+SLA_TTFT_MS="${SLA_TTFT_MS:-3000}"
+SLA_TPOT_MS="${SLA_TPOT_MS:-100}"
+ADAPTIVE_MAX_PROBES="${ADAPTIVE_MAX_PROBES:-8}"
+ADAPTIVE_MAX_CONCURRENCY="${ADAPTIVE_MAX_CONCURRENCY:-1024}"
diff -- .buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json
@@ -149,6 +149,39 @@
```

- Reviewed files:
  - other: `.buildkite/performance-benchmarks/scripts/compare-json-results.py` modified +301/-90; `.buildkite/performance-benchmarks/scripts/run-performance-benchmarks.sh` modified +361/-4; `requirements/test.txt` modified +7/-1; `requirements/test.in` modified +4/-1
  - tests: `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +72/-0; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` added +37/-0; `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +12/-23
  - docs: `docs/benchmarking/dashboard.md` modified +6/-0
- Risk and verification: The diff ships test coverage in `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38576 - vLLM Benchmark Suite perf regression after PR#32723

- Link: https://github.com/vllm-project/vllm/pull/38576
- Status/date: merged / 2026-03-31
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38576 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +15/-1, 119 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "vLLM Benchmark Suite perf regression after PR#32723"; model line: Llama 3.3 70B; category: bug fix; main diff: `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests.json`, `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json`; technical summary: Covers "vLLM Benchmark Suite perf regression after PR#32723"; the main implementation surface is `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests.json`, `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json` modified +6/-0 (6 lines); hunks: -21,6 +21,7; -47,6 +48,7; `.buildkite/performance-benchmarks/tests/serving-tests.json` modified +4/-0 (4 lines); hunks: -13,6 +13,7; -30,6 +31,7; `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` modified +2/-1 (3 lines); hunks: -36,6 +36,7; -127,4 +128,4; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` modified +1/-0 (1 lines); hunks: -22,6 +22,7.
- Code diff details:
  - `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json` modified +6/-0 (6 lines); hunks: -21,6 +21,7; -47,6 +48,7
  - `.buildkite/performance-benchmarks/tests/serving-tests.json` modified +4/-0 (4 lines); hunks: -13,6 +13,7; -30,6 +31,7
  - `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` modified +2/-1 (3 lines); hunks: -36,6 +36,7; -127,4 +128,4
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` modified +1/-0 (1 lines); hunks: -22,6 +22,7
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +1/-0 (1 lines); hunks: -26,6 +26,7
- Key code excerpts:

```diff
diff -- .buildkite/performance-benchmarks/tests/serving-tests-hpu.json
@@ -21,6 +21,7 @@
+            "temperature": 0,
@@ -47,6 +48,7 @@
+            "temperature": 0,
@@ -73,6 +75,7 @@
+            "temperature": 0,
@@ -100,6 +103,7 @@
diff -- .buildkite/performance-benchmarks/tests/serving-tests.json
@@ -13,6 +13,7 @@
+            "temperature": 0,
@@ -30,6 +31,7 @@
+            "temperature": 0,
@@ -47,6 +49,7 @@
+            "temperature": 0,
@@ -67,6 +70,7 @@
diff -- .buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json
@@ -36,6 +36,7 @@
```

- Reviewed files:
  - tests: `.buildkite/performance-benchmarks/tests/serving-tests-hpu.json` modified +6/-0; `.buildkite/performance-benchmarks/tests/serving-tests.json` modified +4/-0; `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` modified +2/-1; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` modified +1/-0; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +1/-0; `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json` modified +1/-0
- Risk and verification: The diff ships test coverage in `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42607 - Update Intel Xeon model list and vLLM Benchmark Suite BKMs

- Link: https://github.com/vllm-project/vllm/pull/42607
- Status/date: merged / 2026-05-15
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42607 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +118/-159, 465 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update Intel Xeon model list and vLLM Benchmark Suite BKMs"; model line: Llama 3.3 70B; category: performance/backend optimization; main diff: `docs/models/hardware_supported_models/cpu.md`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`; technical summary: Covers "Update Intel Xeon model list and vLLM Benchmark Suite BKMs"; the main implementation surface is `docs/models/hardware_supported_models/cpu.md`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/models/hardware_supported_models/cpu.md` modified +42/-16 (58 lines); hunks: -11,24 +11,50; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +76/-143 (219 lines); hunks: -31,30 +31,9; -63,290 +42,244.
- Code diff details:
  - `docs/models/hardware_supported_models/cpu.md` modified +42/-16 (58 lines); hunks: -11,24 +11,50
  - `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +76/-143 (219 lines); hunks: -31,30 +31,9; -63,290 +42,244
- Key code excerpts:

```diff
diff -- docs/models/hardware_supported_models/cpu.md
@@ -11,24 +11,50 @@
-| Model                                | Architecture                             | Supported |
+| Model | Architecture | Supported |
-| meta-llama/Llama-3.1-8B-Instruct     | LlamaForCausalLM                         | ✅        |
-| meta-llama/Llama-3.2-3B-Instruct     | LlamaForCausalLM                         | ✅        |
-| ibm-granite/granite-3.2-2b-instruct  | GraniteForCausalLM                       | ✅        |
-| Qwen/Qwen3-1.7B                      | Qwen3ForCausalLM                         | ✅        |
diff -- .buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json
@@ -31,30 +31,9 @@
-    {
-      "test_name": "serving_llama8B_tp1_sharegpt",
-      "server_parameters": {
-        "tensor_parallel_size": 1
-      },
-      "client_parameters": {
```

- Reviewed files:
  - docs: `docs/models/hardware_supported_models/cpu.md` modified +42/-16
  - tests: `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +76/-143
- Risk and verification: The diff ships test coverage in `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44128 - [Misc] Remove dead VLLM_RPC_TIMEOUT env var and fix profiling doc that references it

- Link: https://github.com/vllm-project/vllm/pull/44128
- Status/date: merged / 2026-06-03
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/44128 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +1/-15, 100 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Misc] Remove dead VLLM_RPC_TIMEOUT env var and fix profiling doc that references it"; model line: Llama 3.3 70B; category: bug fix; main diff: `vllm/envs.py`, `docs/contributing/profiling.md`, `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json`; technical summary: Covers "[Misc] Remove dead VLLM_RPC_TIMEOUT env var and fix profiling doc that references it"; the main implementation surface is `vllm/envs.py`, `docs/contributing/profiling.md`, `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/envs.py` modified +0/-4 (4 lines); hunks: -95,7 +95,6; -1015,9 +1014,6 @@ def _resolve_rust_frontend_path() -> str | None:; symbols: _resolve_rust_frontend_path, touching `_resolve_rust_frontend_path`; `docs/contributing/profiling.md` modified +1/-2 (3 lines); hunks: -35,8 +35,7 @@ Traces can be visualized using .; `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json` modified +0/-1 (1 lines); hunks: -2,7 +2,6; `.buildkite/performance-benchmarks/tests/latency-tests-cpu.json` modified +0/-1 (1 lines); hunks: -2,7 +2,6.
- Code diff details:
  - `vllm/envs.py` modified +0/-4 (4 lines); hunks: -95,7 +95,6; -1015,9 +1014,6 @@ def _resolve_rust_frontend_path() -> str | None:; symbols: _resolve_rust_frontend_path
  - `docs/contributing/profiling.md` modified +1/-2 (3 lines); hunks: -35,8 +35,7 @@ Traces can be visualized using .
  - `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json` modified +0/-1 (1 lines); hunks: -2,7 +2,6
  - `.buildkite/performance-benchmarks/tests/latency-tests-cpu.json` modified +0/-1 (1 lines); hunks: -2,7 +2,6
  - `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` modified +0/-1 (1 lines); hunks: -13,7 +13,6
- Key code excerpts:

```diff
diff -- vllm/envs.py
@@ -95,7 +95,6 @@
-    VLLM_RPC_TIMEOUT: int = 10000  # ms
@@ -1015,9 +1014,6 @@ def _resolve_rust_frontend_path() -> str | None:
-    # Time in ms for the zmq client to wait for a response from the backend
-    # server for simple data operations
-    "VLLM_RPC_TIMEOUT": lambda: int(os.getenv("VLLM_RPC_TIMEOUT", "10000")),
diff -- docs/contributing/profiling.md
@@ -35,8 +35,7 @@ Traces can be visualized using <https://ui.perfetto.dev/>.
-    Set the env variable VLLM_RPC_TIMEOUT to a big number before you start the server. Say something like 30 minutes.
-    `export VLLM_RPC_TIMEOUT=1800000`
+    The engine client waits for this flush to complete without timing out, so simply allow the stop call to run to completion.
diff -- .buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json
@@ -2,7 +2,6 @@
-            "VLLM_RPC_TIMEOUT": 100000,
diff -- .buildkite/performance-benchmarks/tests/latency-tests-cpu.json
@@ -2,7 +2,6 @@
-            "VLLM_RPC_TIMEOUT": 100000,
```

- Reviewed files:
  - runtime: `vllm/envs.py` modified +0/-4
  - docs: `docs/contributing/profiling.md` modified +1/-2
  - tests: `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json` modified +0/-1; `.buildkite/performance-benchmarks/tests/latency-tests-cpu.json` modified +0/-1; `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json` modified +0/-1; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json` modified +0/-1; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-embed.json` modified +0/-1; `.buildkite/performance-benchmarks/tests/serving-tests-cpu-text.json` modified +0/-1
- Risk and verification: The diff ships test coverage in `.buildkite/performance-benchmarks/tests/latency-tests-arm64-cpu.json`, `.buildkite/performance-benchmarks/tests/latency-tests-cpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests-arm64-cpu.json`, `.buildkite/performance-benchmarks/tests/serving-tests-cpu-asr.json`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42726 - [ZenCPU] Add zencpu Platform Runtime Logging and Docs

- Link: https://github.com/vllm-project/vllm/pull/42726
- Status/date: merged / 2026-06-16
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42726 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +108/-3, 200 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[ZenCPU] Add zencpu Platform Runtime Logging and Docs"; model line: Llama 3.3 70B; category: docs/tests/CI; main diff: `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py`, `vllm/model_executor/layers/utils.py`, `docs/models/hardware_supported_models/cpu.md`; technical summary: Covers "[ZenCPU] Add zencpu Platform Runtime Logging and Docs"; the main implementation surface is `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py`, `vllm/model_executor/layers/utils.py`, `docs/models/hardware_supported_models/cpu.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py` modified +23/-0 (23 lines); hunks: -66,3 +66,26 @@ def test_dispatch_cpu_unquantized_gemm_zen_remove_weight(monk...; symbols: test_dispatch_cpu_unquantized_gemm_zen_remove_weight, test_dispatch_cpu_unquantized_gemm_logs_zentorch_dispatch, touching `test_dispatch_cpu_unquantized_gemm_zen_remove_weight, test_dispatch_cpu_unquantized_gemm_logs_zentorch_dispatch`; `vllm/model_executor/layers/utils.py` modified +11/-0 (11 lines); hunks: -272,6 +272,10 @@ def dispatch_cpu_unquantized_gemm(; -285,6 +289,9 @@ def dispatch_cpu_unquantized_gemm(; symbols: dispatch_cpu_unquantized_gemm, cpu_unquantized_gemm, touching `dispatch_cpu_unquantized_gemm, cpu_unquantized_gemm`; `docs/models/hardware_supported_models/cpu.md` modified +3/-0 (3 lines); hunks: -1,5 +1,8; `docs/getting_started/installation/cpu.x86.inc.md` modified +45/-2 (47 lines); hunks: -1,4 +1,4; -200,7 +200,19 @@ docker build -f docker/Dockerfile.cpu \.
- Code diff details:
  - `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py` modified +23/-0 (23 lines); hunks: -66,3 +66,26 @@ def test_dispatch_cpu_unquantized_gemm_zen_remove_weight(monk...; symbols: test_dispatch_cpu_unquantized_gemm_zen_remove_weight, test_dispatch_cpu_unquantized_gemm_logs_zentorch_dispatch
  - `vllm/model_executor/layers/utils.py` modified +11/-0 (11 lines); hunks: -272,6 +272,10 @@ def dispatch_cpu_unquantized_gemm(; -285,6 +289,9 @@ def dispatch_cpu_unquantized_gemm(; symbols: dispatch_cpu_unquantized_gemm, cpu_unquantized_gemm
  - `docs/models/hardware_supported_models/cpu.md` modified +3/-0 (3 lines); hunks: -1,5 +1,8
  - `docs/getting_started/installation/cpu.x86.inc.md` modified +45/-2 (47 lines); hunks: -1,4 +1,4; -200,7 +200,19 @@ docker build -f docker/Dockerfile.cpu \
  - `docs/getting_started/installation/cpu.md` modified +25/-0 (25 lines); hunks: -142,19 +142,25 @@ VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_VARIANT=cpu...; -227,6 +233,25 @@ By providing MODEL_FILTER and DTYPE_FILTER, only commands f...
- Key code excerpts:

```diff
diff -- tests/model_executor/test_cpu_unquantized_gemm_dispatch.py
@@ -66,3 +66,26 @@ def test_dispatch_cpu_unquantized_gemm_zen_remove_weight(monkeypatch):
+@pytest.mark.usefixtures("_mock_zentorch_linear_unary")
+def test_dispatch_cpu_unquantized_gemm_logs_zentorch_dispatch(monkeypatch):
+    monkeypatch.setattr(current_platform, "is_zen_cpu", lambda: True)
+    expected_prepacked = bool(utils.envs.VLLM_ZENTORCH_WEIGHT_PREPACK) and hasattr(
+        torch.ops.zentorch, "zentorch_weight_prepack_for_linear"
+    )
diff -- vllm/model_executor/layers/utils.py
@@ -272,6 +272,10 @@ def dispatch_cpu_unquantized_gemm(
+        logger.debug_once(
+            "CPU unquantized GEMM dispatch: using zentorch_linear_unary (prepacked=%s)",
+            is_prepacked,
+        )
@@ -285,6 +289,9 @@ def dispatch_cpu_unquantized_gemm(
+        logger.debug_once(
diff -- docs/models/hardware_supported_models/cpu.md
@@ -1,5 +1,8 @@
```

- Reviewed files:
  - tests: `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py` modified +23/-0
  - runtime: `vllm/model_executor/layers/utils.py` modified +11/-0; `vllm/platforms/__init__.py` modified +1/-1
  - docs: `docs/models/hardware_supported_models/cpu.md` modified +3/-0; `docs/getting_started/installation/cpu.x86.inc.md` modified +45/-2; `docs/getting_started/installation/cpu.md` modified +25/-0
- Risk and verification: The diff ships test coverage in `tests/model_executor/test_cpu_unquantized_gemm_dispatch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` added +307/-0 (307 lines); hunks: -0,0 +1,307.
- Code diff details:
  - `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` added +307/-0 (307 lines); hunks: -0,0 +1,307
- Key code excerpts:

```diff
diff -- recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml
@@ -0,0 +1,307 @@
+meta:
+  title: "Llama-3.3-70B"
+  slug: "llama3.3-70b"
+  provider: "Meta"
+  description: "Llama 3.3 70B dense model with NVIDIA FP8/FP4 quantized variants for Hopper and Blackwell GPUs"
+  date_added: 2025-08-06
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` added +307/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #62245 - [Doc][Recipe] Fix for redhat fp8 xeon support issue

- Link: https://github.com/vllm-project/vllm/pull/62245
- Status/date: merged / 2026-10-18
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; associated commits `1b2a666391f2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +11/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +3/-0 (3 lines).
- Code diff details:
  - `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +3/-0 (3 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +3/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; associated commits `1bd28e713bb9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +78/-100, 268 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \; `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm; `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:; `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \.
- Code diff details:
  - `docker/Dockerfile.efa` modified +10/-77 (87 lines); hunks: -1,100 +1,33; -153,4 +86,4 @@ LABEL org.opencontainers.image.revision="${VLLM_BUILD_COMMIT}" \
  - `docker/Dockerfile` modified +36/-0 (36 lines); hunks: -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=; -1210,6 +1213,8 @@ RUN mv vllm src/vllm
  - `docs/contributing/dockerfile/dockerfile.md` modified +12/-11 (23 lines); hunks: -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional so...; -51,7 +45,14 @@ EFA, set it per connector:
  - `requirements/test/kv_connectors_cuda.txt` modified +11/-9 (20 lines); hunks: -1328,15 +1328,17 @@ mdurl==0.1.2 \
  - `docker/versions.json` modified +6/-0 (6 lines); hunks: -16,6 +16,12
- Key code excerpts:

```diff
diff -- docker/Dockerfile.efa
@@ -1,100 +1,33 @@
-# AWS EFA variant of a vllm-openai image. Adds the EFA userspace stack
-# (libfabric, aws-ofi-nccl, hwloc), the EFA Mooncake wheel (x86_64 only),
-# and DeepEP rebuilt from the amazon-contributing fork for NCCL GIN over EFA.
+# DeepEP for AWS EFA on top of a vllm-openai image: rebuilds DeepEP from the
+# amazon-contributing fork, whose deepep_v2 backend carries EP traffic over EFA
+# through NCCL GIN, and routes NCCL over aws-ofi-nccl. Published as *-efa.
diff -- docker/Dockerfile
@@ -33,6 +33,9 @@ ARG TRITON_INSTALL_FROM_SOURCE_REVISION=
+# AWS EFA userspace (libfabric, aws-ofi-nccl), installed with the KV connectors.
+ARG EFA_INSTALLER_VERSION=1.51.0
+ARG EFA_INSTALLER_SHA256=83993044fa4df3dc2f8b5c2f7051d61b9689441be023a2c92ea51d3f53f2465c
@@ -1210,6 +1213,8 @@ RUN mv vllm src/vllm
+ARG EFA_INSTALLER_VERSION
+ARG EFA_INSTALLER_SHA256
diff -- docs/contributing/dockerfile/dockerfile.md
@@ -29,16 +29,10 @@ The `extensions-build` stage can also produce an optional source-built Triton
```

- Extracted files (not manually reviewed):
  - other: `docker/Dockerfile.efa` modified +10/-77; `docker/Dockerfile` modified +36/-0; `docker/versions.json` modified +6/-0; `requirements/kv_connectors.txt` modified +1/-1; `requirements/kv_connectors_cu12.txt` modified +1/-1
  - docs: `docs/contributing/dockerfile/dockerfile.md` modified +12/-11
  - tests: `requirements/test/kv_connectors_cuda.txt` modified +11/-9; `requirements/test/kv_connectors_cuda.in` modified +1/-1
- Risk and verification: The selected diff files include tests in `requirements/test/kv_connectors_cuda.txt`, `requirements/test/kv_connectors_cuda.in`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69605 - [XPU] Enable XPU graph mode for 6 recipes

- Link: https://github.com/vllm-project/vllm/pull/69605
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; associated commits `d51a5147112a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +26/-31, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +1/-3 (4 lines).
- Code diff details:
  - `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +1/-3 (4 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +1/-3
- Risk and verification: The matched documentation or recipe is in `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68680 - [ROCm][Recipe] Llama-3.3-70B-Instruct: add AMD FP8 variant (MI300X/MI325X/MI350X/MI355X, TP1)

- Link: https://github.com/vllm-project/vllm/pull/68680
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; associated commits `fee6e17c7a8e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +62/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +62/-2 (64 lines).
- Code diff details:
  - `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +62/-2 (64 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml` modified +62/-2
- Risk and verification: The matched documentation or recipe is in `recipes/models/meta-llama/Llama-3.3-70B-Instruct.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
