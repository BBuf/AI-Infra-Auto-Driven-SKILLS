# SGLang Muse Glimmer 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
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

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 47
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 47
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #34271 - Muse Glimmer Cookbook

- 链接: https://github.com/sgl-project/sglang/pull/34271
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `a6c34df0442b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+761/-10，可读 patch 811 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0 (522 lines); hunks: -0,0 +1,522；`docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23；`docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0 (205 lines); hunks: -0,0 +1,205。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0 (522 lines); hunks: -0,0 +1,522
  - `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0 (23 lines); hunks: -0,0 +1,23
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0 (205 lines); hunks: -0,0 +1,205
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` added +522/-0; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` added +23/-0; `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` added +205/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34278 - Muse Glimmer Cookbook: install from the PR branch

- 链接: https://github.com/sgl-project/sglang/pull/34278
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `d96b1533eac2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -19,7 +19,9 @@ See the official SGLang installation guide。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -19,7 +19,9 @@ See the official SGLang installation guide
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -19,7 +19,9 @@ See the [official SGLang installation guide](../../../docs/get-started/install)
-uv pip install sglang
+# Muse Glimmer support is not in a release yet -- install the commit from
+# https://github.com/sgl-project/sglang/pull/34262
+uv pip install "sglang[all] @ git+https://github.com/sgl-project/sglang@caa91b7d01ca610bb2e37bc095af6e427aa7e358#subdirectory=python"
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34281 - Muse Glimmer Cookbook: install from the PR branch

- 链接: https://github.com/sgl-project/sglang/pull/34281
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `d95e824a4976`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+4/-2，可读 patch 14 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2 (6 lines); hunks: -19,9 +19,11 @@ See the official SGLang installation guide。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2 (6 lines); hunks: -19,9 +19,11 @@ See the official SGLang installation guide
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +4/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34323 - [Docs] Muse Glimmer cookbook: drop --speculative-dflash-block-size 5

- 链接: https://github.com/sgl-project/sglang/pull/34323
- 状态/时间: merged / 2026-08-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `b86c90215f5a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-11，可读 patch 82 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11 (12 lines); hunks: -127,8 +127,7 @@ export const config = {; -164,7 +163,6 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11 (12 lines); hunks: -127,8 +127,7 @@ export const config = {; -164,7 +163,6 @@ export const config = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-11
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34262 - [Feature] Add Muse Glimmer model support

- 链接: https://github.com/sgl-project/sglang/pull/34262
- 状态/时间: merged / 2026-08-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/configs/muse_glimmer_processing.py`, `python/sglang/srt/function_call/muse_glimmer_detector.py`, `python/sglang/srt/function_call/muse_glimmer_format.py`, `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` 等 10 个文件；关联提交 `fde9ad253161`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 47 个文件，+5009/-50，可读 patch 5837 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` added +1027/-0 (1027 lines); hunks: -0,0 +1,1027; symbols: _vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP, __init__，涉及 `_vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP`；`python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: flatten_rc_config, ModelArgs, from_dict, __post_init__，涉及 `flatten_rc_config, ModelArgs, from_dict`；`test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0 (432 lines); hunks: -0,0 +1,432; symbols: atem, TestMuseGlimmerDetector, setUp, parse，涉及 `atem, TestMuseGlimmerDetector, setUp`；`python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor, _preprocess，涉及 `get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` added +1027/-0 (1027 lines); hunks: -0,0 +1,1027; symbols: _vendor_weight_name, get_attention_sliding_window_size, MuseGlimmerMLP, __init__
  - `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: flatten_rc_config, ModelArgs, from_dict, __post_init__
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0 (432 lines); hunks: -0,0 +1,432; symbols: atem, TestMuseGlimmerDetector, setUp, parse
  - `python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: get_aspect_ratio_preserving_size, MuseGlimmerImageProcessorKwargs, MuseGlimmerImageProcessor, _preprocess
  - `python/sglang/srt/configs/muse_glimmer.py` added +282/-0 (282 lines); hunks: -0,0 +1,282; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__, MuseGlimmerConfig
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` added +1027/-0; `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` added +740/-0; `python/sglang/srt/configs/muse_glimmer_processing.py` added +302/-0; `python/sglang/srt/configs/muse_glimmer.py` added +282/-0; `python/sglang/srt/function_call/muse_glimmer_detector.py` added +259/-0; `python/sglang/srt/multimodal/processors/muse_glimmer.py` added +61/-0
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` added +432/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_detector.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #34524 - Fix DFlash sliding attention causality defaults

- 链接: https://github.com/sgl-project/sglang/pull/34524
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/muse_glimmer.py`；关联提交 `0dab252ffcfe`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+14/-11，可读 patch 49 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7; symbols: MuseGlimmerAssistantConfig，涉及 `MuseGlimmerAssistantConfig`。
- 代码 diff 细节:
  - `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0 (1 lines); hunks: -28,6 +28,7; symbols: MuseGlimmerAssistantConfig
- 关键代码摘录:

```diff
diff -- python/sglang/srt/configs/muse_glimmer.py
@@ -28,6 +28,7 @@
+    is_causal = False
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/configs/muse_glimmer.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #34626 - [Docs] Use Meta's canonical Muse Glimmer GGUF filename

- 链接: https://github.com/sgl-project/sglang/pull/34626
- 状态/时间: merged / 2026-08-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `198b7e924031`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+1/-1，可读 patch 9 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -63,7 +63,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -63,7 +63,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -63,7 +63,7 @@ export const config = {
-    "default|gguf": "meta-models/Muse-Glimmer-30B-GGUF/muse-glimmer-30B-kquant-17gb.gguf",
+    "default|gguf": "meta-models/Muse-Glimmer-30B-GGUF/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #34781 - fix(muse-glimmer): parse required/named tool calls natively

- 链接: https://github.com/sgl-project/sglang/pull/34781
- 状态/时间: merged / 2026-08-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/muse_glimmer_detector.py`；关联提交 `42e8718d3da7`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+5/-0，可读 patch 12 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0 (5 lines); hunks: -251,6 +251,11 @@ def _consume_body(; symbols: _consume_body, supports_structural_tag, parses_required_natively, structure_info，涉及 `_consume_body, supports_structural_tag, parses_required_natively`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0 (5 lines); hunks: -251,6 +251,11 @@ def _consume_body(; symbols: _consume_body, supports_structural_tag, parses_required_natively, structure_info
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/muse_glimmer_detector.py
@@ -251,6 +251,11 @@ def _consume_body(
+    def parses_required_natively(self) -> bool:
+        """The model only ever emits ATEM tool calls, so the JSON-array grammar
+        the default required/named path forces cannot parse its output."""
+        return True
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +5/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/muse_glimmer_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- 链接: https://github.com/sgl-project/sglang/pull/35920
- 状态/时间: merged / 2026-08-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `fe8f9d7457c5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+36/-32，可读 patch 276 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ pip install uv。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1 (2 lines); hunks: -23,7 +23,7 @@ pip install uv
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -23,7 +23,7 @@ pip install uv
-uv pip install -e "python[all]"
+uv pip install --prerelease=allow -e "python[all]"
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #37087 - [Config] Round 5.2: the per-model declarations get their own modules

- 链接: https://github.com/sgl-project/sglang/pull/37087
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`；关联提交 `e51a3ae65e34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+2898/-1730，可读 patch 5205 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: _muse_glimmer_fp4_gemm_runner_overrides，涉及 `_muse_glimmer_fp4_gemm_runner_overrides`。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0 (24 lines); hunks: -0,0 +1,24; symbols: _muse_glimmer_fp4_gemm_runner_overrides
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` added +24/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py`, `python/sglang/srt/models/muse_glimmer.py`, `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2 (3 lines); hunks: -182,8 +182,7 @@ def flatten_rc_config(config: dict) -> dict:; symbols: flatten_rc_config，涉及 `flatten_rc_config`；`test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2 (3 lines); hunks: -400,8 +400,7 @@ def test_stream_end_flushes_partial_marker(self):; symbols: test_stream_end_flushes_partial_marker，涉及 `test_stream_end_flushes_partial_marker`；`python/sglang/srt/configs/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -26,15 +26,13; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__，涉及 `MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__`；`python/sglang/srt/models/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -522,7 +522,6 @@ def forward(; -611,7 +610,6 @@ def forward(; symbols: forward, MuseGlimmerVisionRotaryEmbedding, __init__, MuseGlimmerVisionModel，涉及 `forward, MuseGlimmerVisionRotaryEmbedding, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2 (3 lines); hunks: -182,8 +182,7 @@ def flatten_rc_config(config: dict) -> dict:; symbols: flatten_rc_config
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2 (3 lines); hunks: -400,8 +400,7 @@ def test_stream_end_flushes_partial_marker(self):; symbols: test_stream_end_flushes_partial_marker
  - `python/sglang/srt/configs/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -26,15 +26,13; symbols: MuseGlimmerAssistantConfig, MuseGlimmerVisionConfig, __init__
  - `python/sglang/srt/models/muse_glimmer.py` modified +0/-2 (2 lines); hunks: -522,7 +522,6 @@ def forward(; -611,7 +610,6 @@ def forward(; symbols: forward, MuseGlimmerVisionRotaryEmbedding, __init__, MuseGlimmerVisionModel
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +5/-6 (11 lines); hunks: -98,14 +98,13 @@ def _raw_weights(args):; symbols: _raw_weights
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/hardware_backend/mlx/models/muse_glimmer_mlx.py` modified +1/-2; `python/sglang/srt/configs/muse_glimmer.py` modified +0/-2; `python/sglang/srt/models/muse_glimmer.py` modified +0/-2
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-2; `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +5/-6
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37510 - Fix Muse Glimmer ModelOpt mixed weight mapping

- 链接: https://github.com/sgl-project/sglang/pull/37510
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `991368d8800c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+84/-15，可读 patch 144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +20/-15 (35 lines); hunks: -13,7 +13,6; -57,7 +56,7; symbols: _vendor_weight_name, get_attention_sliding_window_size, load_weights, MuseGlimmerForConditionalGeneration，涉及 `_vendor_weight_name, get_attention_sliding_window_size, load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +20/-15 (35 lines); hunks: -13,7 +13,6; -57,7 +56,7; symbols: _vendor_weight_name, get_attention_sliding_window_size, load_weights, MuseGlimmerForConditionalGeneration
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +20/-15
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38238 - chore: update CI test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/38238
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；关联提交 `6252993afe07`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1016 个文件，+1051/-1051，可读 patch 9214 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7。
- 代码 diff 细节:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
- 关键代码摘录:

```diff
diff -- test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py
@@ -23,7 +23,7 @@
-register_cpu_ci(est_time=6, suite="base-a-test-cpu")
+register_cpu_ci(est_time=10, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37436 - [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines)

- 链接: https://github.com/sgl-project/sglang/pull/37436
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；关联提交 `4d23a4fa6d06`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 199 个文件，+1186/-11813，可读 patch 14286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2 (3 lines); hunks: -20,10 +20,9；`.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:；`python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`；`python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7。
- 代码 diff 细节:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2 (3 lines); hunks: -20,10 +20,9
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides
  - `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7
  - `python/sglang/srt/server_args.py` modified +1/-2 (3 lines); hunks: -797,8 +797,7 @@ def m3_fp8_attn_gemm_enabled(args) -> bool:; symbols: m3_fp8_attn_gemm_enabled, _underscore_field_names
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-2
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40; `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2; `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2; `python/sglang/srt/server_args.py` modified +1/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #37015 - [Test] Add unit test for muse_glimmer_format

- 链接: https://github.com/sgl-project/sglang/pull/37015
- 状态/时间: merged / 2026-09-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_muse_glimmer_format.py`；关联提交 `d24eacaecd56`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+200/-0，可读 patch 201 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected，涉及 `TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0 (200 lines); hunks: -0,0 +1,200; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` added +200/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_format.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- 链接: https://github.com/sgl-project/sglang/pull/40357
- 状态/时间: merged / 2026-09-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `b77833c50462`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 64 个文件，+376/-110，可读 patch 1458 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -977,7 +978,7 @@ def __init__(; symbols: __init__, pad_input_ids，涉及 `__init__, pad_input_ids`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -13,6 +13,7; -977,7 +978,7 @@ def __init__(; symbols: __init__, pad_input_ids
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -13,6 +13,7 @@
+from array import array
@@ -977,7 +978,7 @@ def __init__(
-    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #39538 - [CPU] Add fused_sigmod_mul_cpu operators to the Meta Muse Glimmer model.

- 链接: https://github.com/sgl-project/sglang/pull/39538
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `0b0f94726555`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+12/-2，可读 patch 33 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +12/-2 (14 lines); hunks: -58,12 +58,22; -302,7 +312,7 @@ def forward(; symbols: fused_sigmoid_mul, forward，涉及 `fused_sigmoid_mul, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +12/-2 (14 lines); hunks: -58,12 +58,22; -302,7 +312,7 @@ def forward(; symbols: fused_sigmoid_mul, forward
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +12/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40971 - [Refactor] Trim server configuration and runtime context comments

- 链接: https://github.com/sgl-project/sglang/pull/40971
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`；关联提交 `f766397f2eda`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 53 个文件，+256/-1199，可读 patch 2483 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4。
- 代码 diff 细节:
  - `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4 (5 lines); hunks: -1,7 +1,4
- 关键代码摘录:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py
@@ -1,7 +1,4 @@
-"""Config-time override declarations for muse_glimmer.
-Architectures: MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration.
-"""
+"""Config-time override declarations for muse_glimmer."""
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/arg_groups/model_overrides/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43503 - [CI] Drop CPU tests with no bug-catching signal and run Rust workspace tests in their own workflow

- 链接: https://github.com/sgl-project/sglang/pull/43503
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_muse_glimmer_format.py`；关联提交 `c55790d38ba0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 126 个文件，+159/-6444，可读 patch 8036 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9 (9 lines); hunks: -185,15 +185,6 @@ def test_complete_message_wins_over_whitespace_in_recipient...; symbols: test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token, test_max_marker_covers_function_calls_open，涉及 `test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token`；`python/sglang/srt/environ.py` modified +3/-3 (6 lines); hunks: -385,9 +385,6 @@ class Envs:; -1987,6 +1984,9 @@ def apply(self, old_name: str):; symbols: Envs, apply，涉及 `Envs, apply`；`python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2 (4 lines); hunks: -77,8 +77,8 @@ class _MlaBucket(NamedTuple):; symbols: _MlaBucket，涉及 `_MlaBucket`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9 (9 lines); hunks: -185,15 +185,6 @@ def test_complete_message_wins_over_whitespace_in_recipient...; symbols: test_complete_message_wins_over_whitespace_in_recipient, TestMarkerLengthInvariants, test_max_channel_marker_tracks_the_longest_framing_token, test_max_marker_covers_function_calls_open
  - `python/sglang/srt/environ.py` modified +3/-3 (6 lines); hunks: -385,9 +385,6 @@ class Envs:; -1987,6 +1984,9 @@ def apply(self, old_name: str):; symbols: Envs, apply
  - `python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2 (4 lines); hunks: -77,8 +77,8 @@ class _MlaBucket(NamedTuple):; symbols: _MlaBucket
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-9
  - runtime: `python/sglang/srt/environ.py` modified +3/-3; `python/sglang/kernels/ops/attention/decode_attention.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_format.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44527 - [Cookbook] Add cookbook for muse spark open

- 链接: https://github.com/sgl-project/sglang/pull/44527
- 状态/时间: merged / 2026-10-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `a8aaf95b58e0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 7 个文件，+1206/-20，可读 patch 1411 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -1,7 +1,6 @@
-tag: NEW
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- 链接: https://github.com/sgl-project/sglang/pull/44845
- 状态/时间: merged / 2026-10-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `e01dfd3cbc53`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 60 个文件，+424/-280，可读 patch 1714 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +2/-4 (6 lines); hunks: -48,8 +48,8; -989,9 +989,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_image_feature，涉及 `__init__, pad_input_ids, get_image_feature`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-4 (6 lines); hunks: -48,8 +48,8; -989,9 +989,7 @@ def __init__(; symbols: __init__, pad_input_ids, get_image_feature
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44666 - [Feat] srt: Add muse spark runtime, multimodal support and tests (3/5)

- 链接: https://github.com/sgl-project/sglang/pull/44666
- 状态/时间: merged / 2026-10-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/muse_glimmer_detector.py`；关联提交 `d33dd0566a1a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 82 个文件，+9175/-224，可读 patch 10625 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7; symbols: _is_tool_channel，涉及 `_is_tool_channel`。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -38,7 +38,7; symbols: _is_tool_channel
- 关键代码摘录:

```diff
diff -- python/sglang/srt/function_call/muse_glimmer_detector.py
@@ -38,7 +38,7 @@
-_NON_TOOL_RECIPIENTS = frozenset({"self", "user"})
+_NON_TOOL_RECIPIENTS = frozenset({"commentary", "self", "user"})
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/muse_glimmer_detector.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/muse_glimmer_detector.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44624 - [Feat] [CPU] model: Support Muse models on CPU

- 链接: https://github.com/sgl-project/sglang/pull/44624
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/configs/muse_glimmer.py`, `python/sglang/srt/models/muse_glimmer.py`；关联提交 `9a93a17c080b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+30/-4，可读 patch 103 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +6/-4 (10 lines); hunks: -595,7 +595,8 @@ def __init__(; -644,7 +645,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/configs/muse_glimmer.py` modified +6/-0 (6 lines); hunks: -51,12 +51,17 @@ def __init__(; -140,6 +145,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +6/-4 (10 lines); hunks: -595,7 +595,8 @@ def __init__(; -644,7 +645,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/configs/muse_glimmer.py` modified +6/-0 (6 lines); hunks: -51,12 +51,17 @@ def __init__(; -140,6 +145,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +6/-4; `python/sglang/srt/configs/muse_glimmer.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/configs/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #46481 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/46481
- 状态/时间: merged / 2026-10-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_muse_glimmer_format.py`；关联提交 `fb40bdcff3b5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1142 个文件，+1170/-1170，可读 patch 10330 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
- 关键代码摘录:

```diff
diff -- test/registered/unit/function_call/test_muse_glimmer_format.py
@@ -24,7 +24,7 @@
-register_cpu_ci(est_time=1, suite="base-a-test-cpu")
+register_cpu_ci(est_time=11, suite="base-a-test-cpu")
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_format.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- 链接: https://github.com/sgl-project/sglang/pull/47731
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/multimodal/processors/muse_glimmer.py`；关联提交 `efdcb420c75e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 597 个文件，+1964/-2096，可读 patch 9318 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -51,7 +51,8；`python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -51,7 +51,8
  - `python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1 (2 lines); hunks: -15,7 +15,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1; `python/sglang/srt/multimodal/processors/muse_glimmer.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`, `python/sglang/srt/multimodal/processors/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- 链接: https://github.com/sgl-project/sglang/pull/47990
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `5bffd7427425`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 648 个文件，+1559/-3192，可读 patch 13111 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ export const config = {；`python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19；`python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0；`python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -86,7 +86,7 @@ export const config = {
  - `python/sglang/srt/models/deepseek_v4.py` modified +14/-11 (25 lines); hunks: -91,7 +91,11; -106,16 +110,19
  - `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11 (11 lines); hunks: -1,11 +0,0
  - `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
  - `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10 (10 lines); hunks: -1,10 +0,0
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/deepseek_v4.py` modified +14/-11; `python/sglang/srt/layers/attention/nsa/__init__.py` removed +0/-11; `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_backend_mtp_precompute.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/nsa_indexer.py` removed +0/-10; `python/sglang/srt/layers/attention/nsa/transform_index.py` removed +0/-10
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/deepseek_v4.py`, `python/sglang/srt/layers/attention/nsa/__init__.py`, `python/sglang/srt/layers/attention/nsa/dequant_k_cache.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- 链接: https://github.com/sgl-project/sglang/pull/48087
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `751fa99d7e9e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 134 个文件，+646/-672，可读 patch 2382 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +1/-2 (3 lines); hunks: -51,8 +51,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -51,8 +51,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -43,6 +43,7; -59,7 +60,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -43,6 +43,7; -59,7 +60,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -43,6 +43,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -59,7 +60,7 @@
-from sglang.srt.utils import add_prefix, is_cpu, is_cuda
+from sglang.srt.utils import is_cpu, is_cuda
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50855 - [Fix] muse-glimmer: Fix vision embedding order

- 链接: https://github.com/sgl-project/sglang/pull/50855
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `5dfa6c8ab6ad`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+3/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +3/-1 (4 lines); hunks: -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(; symbols: muse_glimmer_bilinear_pos_embed_lookup，涉及 `muse_glimmer_bilinear_pos_embed_lookup`。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +3/-1 (4 lines); hunks: -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(; symbols: muse_glimmer_bilinear_pos_embed_lookup
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -440,7 +440,9 @@ def muse_glimmer_bilinear_pos_embed_lookup(
-        t, h, w = int(t), int(h), int(w)
+        # Matches the trainer reference, which samples the position grid with
+        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.
+        t, h, w = int(t), int(w), int(h)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50874 - [CI] suites: Unify CI suite and command names, skip instead of fail without run-ci, and share one finish-job check

- 链接: https://github.com/sgl-project/sglang/pull/50874
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；关联提交 `31e55a512052`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 972 个文件，+2408/-5845，可读 patch 18337 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7；`.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:。
- 代码 diff 细节:
  - `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1 (2 lines); hunks: -23,7 +23,7
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9 (26 lines); hunks: -77,7 +77,8 @@ jobs:; -91,7 +92,8 @@ jobs:
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py` modified +1/-1
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +17/-9
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/hardware_backend/mlx/test_muse_glimmer_mlx_model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- 链接: https://github.com/sgl-project/sglang/pull/50106
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`；关联提交 `b1970bc473cf`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 139 个文件，+1357/-137，可读 patch 1738 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0 (6 lines); hunks: -0,0 +1,6；`python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6。
- 代码 diff 细节:
  - `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
  - `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0 (6 lines); hunks: -0,0 +1,6
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` added +6/-0; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` added +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #51951 - [Doc] cookbook: Use one hardware id, rtxpro6000, for the RTX PRO 6000

- 链接: https://github.com/sgl-project/sglang/pull/51951
- 状态/时间: merged / 2026-11-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`, `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`；关联提交 `f4858fcff9f6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 37 个文件，+116/-116，可读 patch 867 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7 (14 lines); hunks: -1,14 +1,14; -105,7 +105,7 @@ export const config = {；`docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4 (8 lines); hunks: -4,10 +4,10 @@ export const benchmarks = [；`python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6；`python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7 (14 lines); hunks: -1,14 +1,14; -105,7 +105,7 @@ export const config = {
  - `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4 (8 lines); hunks: -4,10 +4,10 @@ export const benchmarks = [
  - `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1 (2 lines); hunks: -1,6 +1,6
  - `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1 (2 lines); hunks: -1,5 +1,5
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +7/-7; `docs/src/snippets/configs/meta-models/muse-glimmer-benchmarks.jsx` modified +4/-4
  - runtime: `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json` modified +1/-1; `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/cli/_commands/RadixArk--Muse-Glimmer-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-30B.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- 链接: https://github.com/sgl-project/sglang/pull/53964
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_muse_glimmer_format.py`；关联提交 `356e47594239`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 982 个文件，+475/-152267，可读 patch 165295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92 (92 lines); hunks: -9,16 +9,13; -30,44 +27,7; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected，涉及 `TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker`。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92 (92 lines); hunks: -9,16 +9,13; -30,44 +27,7; symbols: TestHasAtemMarkers, test_invoke_open_is_a_marker, test_function_calls_open_is_a_marker, test_invoke_inside_prose_is_still_detected
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +0/-92
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_format.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50798 - [Doc] [Intel] cookbook: add validated Xeon recipes for 21 autoregressive models

- 链接: https://github.com/sgl-project/sglang/pull/50798
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `80dc25fdc0b3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+375/-22，可读 patch 777 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3 (26 lines); hunks: -1,9 +1,10; -32,7 +33,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3 (26 lines); hunks: -1,9 +1,10; -32,7 +33,7 @@ export const config = {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +23/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53957 - [Chore] ci: Update test est_time values

- 链接: https://github.com/sgl-project/sglang/pull/53957
- 状态/时间: merged / 2026-12-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/function_call/test_muse_glimmer_format.py`；关联提交 `22a8bda2c80b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1259 个文件，+1284/-1284，可读 patch 11371 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7；`test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7。
- 代码 diff 细节:
  - `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1 (2 lines); hunks: -16,7 +16,7
  - `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/unit/function_call/test_muse_glimmer_detector.py` modified +1/-1; `test/registered/unit/function_call/test_muse_glimmer_format.py` modified +1/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/function_call/test_muse_glimmer_detector.py`, `test/registered/unit/function_call/test_muse_glimmer_format.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- 链接: https://github.com/sgl-project/sglang/pull/55842
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `a64280166190`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+854/-1102，可读 patch 2985 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -40,6 +40,7; -58,7 +59,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/muse_glimmer.py` modified +2/-1 (3 lines); hunks: -40,6 +40,7; -58,7 +59,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/muse_glimmer.py
@@ -40,6 +40,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -58,7 +59,7 @@
-from sglang.srt.models.utils import WeightsMapper, apply_qk_norm, permute_inv
+from sglang.srt.models.utils import WeightsMapper, permute_inv
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/muse_glimmer.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/muse_glimmer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #54980 - [Doc] [Intel] cookbook: add validated Xeon recipes for 10 autoregressive and VLA models

- 链接: https://github.com/sgl-project/sglang/pull/54980
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `f35b8b9cd24d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 13 个文件，+181/-26，可读 patch 421 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1 (1 lines); hunks: -116,7 +116,6 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1 (1 lines); hunks: -116,7 +116,6 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -116,7 +116,6 @@ export const config = {
-    normalizeDeltas: (deltas, derived, base) => base.hw === "xeon" ? {} : deltas,
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +0/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #56375 - [Doc] [CPU] cookbook: Add Intel Xeon CPU recipes for FireRed-Image-Edit and Hunyuan3D-2

- 链接: https://github.com/sgl-project/sglang/pull/56375
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `85cd04fee136`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 11 个文件，+39/-22，可读 patch 223 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7 @@ export const config = {。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -4,7 +4,7 @@ export const config = {
- 关键代码摘录:

```diff
diff -- docs/src/snippets/configs/meta-models/muse-glimmer.jsx
@@ -4,7 +4,7 @@ export const config = {
-    { id: "xeon", label: "XEON", vram: "CPU", vendor: "cpu" },
+    { id: "xeon", label: "XEON", vram: "CPU", vendor: "intel" },
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #51173 - [Fix] parser: Muse structured output frames the constrained answer (Muse Glimmer, Muse Spark Open)

- 链接: https://github.com/sgl-project/sglang/pull/51173
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/function_call/muse_glimmer_format.py`；关联提交 `cec3a490e1fc`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+718/-53，可读 patch 1146 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0 (16 lines); hunks: -8,6 +8,22。
- 代码 diff 细节:
  - `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0 (16 lines); hunks: -8,6 +8,22
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/function_call/muse_glimmer_format.py` modified +16/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/function_call/muse_glimmer_format.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #57391 - [Refactor] benchmark: Rename the three entries and remove `offline_throughput`

- 链接: https://github.com/sgl-project/sglang/pull/57391
- 状态/时间: merged / 2026-12-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/src/snippets/configs/meta-models/muse-glimmer.jsx`；关联提交 `c1e8dcc57aa1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 352 个文件，+8440/-8966，可读 patch 17764 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -87,7 +87,7 @@ export const config = {；`python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10；`python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1 (2 lines); hunks: -87,7 +87,7 @@ export const config = {
  - `python/sglang/srt/models/torch_native_llama.py` modified +2/-2 (4 lines); hunks: -30,10 +30,10
  - `python/sglang/srt/models/zaya.py` modified +1/-1 (2 lines); hunks: -497,7 +497,7 @@ def __init__(; symbols: __init__
  - `python/sglang/benchmark/serving.py` modified +13/-2915 (2928 lines)
  - `python/sglang/benchmark/server_traffic.py` added +2923/-0 (2923 lines)
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/configs/meta-models/muse-glimmer.jsx` modified +1/-1
  - runtime: `python/sglang/srt/models/torch_native_llama.py` modified +2/-2; `python/sglang/srt/models/zaya.py` modified +1/-1; `python/sglang/benchmark/serving.py` modified +13/-2915; `python/sglang/benchmark/server_traffic.py` added +2923/-0; `python/sglang/benchmark/one_batch_server.py` modified +15/-1839; `python/sglang/benchmark/server_batch.py` added +1845/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/torch_native_llama.py`, `python/sglang/srt/models/zaya.py`, `python/sglang/benchmark/serving.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- 链接: https://github.com/sgl-project/sglang/pull/54831
- 状态/时间: merged / 2026-12-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `4629df29925d`
- 自动提取（不是人工审计）: GitHub files API，128 个文件，+1671/-381，可读补丁 2898 行。

- `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -2,6 +2,7 @@
+capabilities: [vlm, mllm, vqa]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx` modified +3/-1 (4 lines); hunks: -2,9 +2,11

```diff
diff -- docs/cookbook/autoregressive/Meta/MuseGlimmer.mdx
@@ -2,9 +2,11 @@
-capabilities: [vlm, mllm, vqa]
+capabilities: [vlm, mllm, vqa, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #59497 - [Doc] cookbook: Add Muse Glimmer 1.5 cookbook

- 链接: https://github.com/sgl-project/sglang/pull/59497
- 状态/时间: merged / 2026-12-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Meta/MuseGlimmer1.5.mdx`, `docs/src/snippets/configs/meta-models/muse-glimmer-1.5-benchmarks.jsx`, `docs/src/snippets/configs/meta-models/muse-glimmer-1.5.jsx`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B-NVFP4.json`, `python/sglang/cli/_commands/meta-models--Muse-Glimmer-1.5-30B.json`；关联提交 `17682c446e5f`
- 自动提取（不是人工审计）: GitHub files API，10 个文件，+678/-4，可读补丁 736 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/59333
- 状态/时间: merged / 2026-12-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/muse_glimmer.py`；关联提交 `21a0050bd822`
- 自动提取（不是人工审计）: GitHub files API，43 个文件，+508/-212，可读补丁 2014 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
