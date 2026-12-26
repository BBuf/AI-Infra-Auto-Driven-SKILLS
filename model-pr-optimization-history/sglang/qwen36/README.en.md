# SGLang Qwen3.6 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` | [#38678](https://github.com/sgl-project/sglang/pull/38678), [#44707](https://github.com/sgl-project/sglang/pull/44707), [#54858](https://github.com/sgl-project/sglang/pull/54858), [#61189](https://github.com/sgl-project/sglang/pull/61189) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_6_27b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_6_35b_a3b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` | [#50267](https://github.com/sgl-project/sglang/pull/50267) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_35b_a3b.mdx` | no retained PR matched this path |
| `docs/src/snippets/configs/Qwen/qwen36.jsx` | [#61189](https://github.com/sgl-project/sglang/pull/61189) |
| `test/manual/ascend/llm_models/test_npu_qwen3_6_27b_modelslim_mxfp8_kv_gpqa.py` | no retained PR matched this path |
| `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` | [#46212](https://github.com/sgl-project/sglang/pull/46212) |
| `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` | [#39813](https://github.com/sgl-project/sglang/pull/39813), [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` | [#39813](https://github.com/sgl-project/sglang/pull/39813), [#40889](https://github.com/sgl-project/sglang/pull/40889), [#48640](https://github.com/sgl-project/sglang/pull/48640), [#53543](https://github.com/sgl-project/sglang/pull/53543), [#54020](https://github.com/sgl-project/sglang/pull/54020), [#58277](https://github.com/sgl-project/sglang/pull/58277) |
| `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` | [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` | [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1024x1024_30_out1024_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` | [#49544](https://github.com/sgl-project/sglang/pull/49544) |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_2p_in64k_out1k_prefix90_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in64k_out1k_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in128k_out1k_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` | [#53543](https://github.com/sgl-project/sglang/pull/53543) |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_prefix90_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in3k5_out1k5_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_50ms.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms.py` | no retained PR matched this path |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 13
- Extra PRs preserved from existing docs: 4
- Total PRs in this document: 17
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-04-22 | [#23486](https://github.com/sgl-project/sglang/pull/23486) | merged | docs(cookbook): add Qwen3.6-27B dense variant | `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` |
| 2026-07-02 | [#29905](https://github.com/sgl-project/sglang/pull/29905) | merged | docs: add Qwen3.6-27B-NVFP4 variant to cookbook | `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` |
| 2026-07-07 | [#29964](https://github.com/sgl-project/sglang/pull/29964) | merged | [Docs] Use trtllm_mha for Qwen3.6 B300 | `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` |
| 2026-07-25 | [#31413](https://github.com/sgl-project/sglang/pull/31413) | merged | [Docs] Add Qwen3.6 35B NVFP4 to cookbook | `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` |
| 2026-09-16 | [#39813](https://github.com/sgl-project/sglang/pull/39813) | merged | [NPU][CI] Fail fast and speed up long-running qwen3.6 accuracy cases | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` |
| 2026-10-16 | [#44707](https://github.com/sgl-project/sglang/pull/44707) | merged | [Doc] cookbook: Add RTX Spark Qwen3.6 NVFP4 recipe | `docs/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` |
| 2026-10-21 | [#38678](https://github.com/sgl-project/sglang/pull/38678) | merged | [Doc] [NPU] cookbook: add NPU (A3 series) deployment scenarios for Qwen3.6 | `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx` |
| 2026-10-21 | [#40889](https://github.com/sgl-project/sglang/pull/40889) | merged | [Fix] [NPU] qwen3_6: Set accuracy cases to greedy decoding and tune retries | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` |
| 2026-10-29 | [#46212](https://github.com/sgl-project/sglang/pull/46212) | merged | [Feat] [NPU] Quant: support Qwen3.6-35B-A3B-FP8 which is block FP8 MOE. | `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/layers/moe/moe_runner/ascend.py` |
| 2026-11-05 | [#48640](https://github.com/sgl-project/sglang/pull/48640) | merged | [Test] [NPU] qwen3.6-27b: fail fast on collapsed spec acceptance | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` |
| 2026-11-12 | [#49544](https://github.com/sgl-project/sglang/pull/49544) | merged | [Test] [NPU] qwen3.6-27b: enable expandable_segments for 1080p perf case | `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` |
| 2026-11-13 | [#50267](https://github.com/sgl-project/sglang/pull/50267) | merged | [Doc] [NPU] tutorials: Add deployment scripts for dsv4-flash，glm5.2-w4a8，qwen3.6-27b | `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` |
| 2026-11-28 | [#53543](https://github.com/sgl-project/sglang/pull/53543) | merged | [Test] [NPU] qwen3.6-27b: fix the 16k perf OOM and the GPQA W8A8 accuracy drift | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` |
| 2026-11-30 | [#54020](https://github.com/sgl-project/sglang/pull/54020) | merged | [Test] [NPU] qwen3.6-27b: restore eval batch 16 and trim decode graph sizes | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` |
| 2026-12-10 | [#54858](https://github.com/sgl-project/sglang/pull/54858) | merged | [Doc] cookbook: Use marlin MoE runner for Qwen3.6-35B-A3B NVFP4 on RTX Spark | `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx` |
| 2026-12-15 | [#58277](https://github.com/sgl-project/sglang/pull/58277) | merged | [Test] [NPU] qwen3.6-27b: update GPQA sampling config and accuracy baseline | `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` |
| 2026-12-24 | [#61189](https://github.com/sgl-project/sglang/pull/61189) | merged | [Doc] cookbook: Update Qwen3.6 speculative serving config | `docs/src/snippets/configs/Qwen/qwen36.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` |

## Per-PR Diff Audit Cards

### PR #23486 - docs(cookbook): add Qwen3.6-27B dense variant

- Link: https://github.com/sgl-project/sglang/pull/23486
- Status/date: merged / 2026-04-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +55/-17, 170 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs(cookbook): add Qwen3.6-27B dense variant"; model line: Qwen3.6; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; technical summary: Covers "docs(cookbook): add Qwen3.6-27B dense variant"; the main implementation surface is `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10 (40 lines); hunks: -1,26 +1,29; -29,30 +32,43 @@ Qwen3.6 features a Gated Delta Networks combined with sparse...; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7 (32 lines); hunks: -10,6 +10,14 @@ export const Qwen36Deployment = () => {; -66,9 +74,18 @@ export const Qwen36Deployment = () => {.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10 (40 lines); hunks: -1,26 +1,29; -29,30 +32,43 @@ Qwen3.6 features a Gated Delta Networks combined with sparse...
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7 (32 lines); hunks: -10,6 +10,14 @@ export const Qwen36Deployment = () => {; -66,9 +74,18 @@ export const Qwen36Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx
@@ -1,26 +1,29 @@
-    description: "Deploy Qwen3.6 with SGLang - open-weight 35B MoE multimodal model with 3B active parameters, thinking preservation, tool calling, MTP, and long-context support."
+    description: "Deploy Qwen3.6 with SGLang - open-weight multimodal series with a 35B MoE (3B active) variant and a 27B dense variant, hybrid reasoning, tool calling, MTP, and l
-[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) is the first open-weight variant of the Qwen3.6 series developed by Alibaba. Built on direct feedback from the commu
+The Qwen3.6 series is developed by Alibaba. Built on direct feedback from the community, Qwen3.6 prioritizes stability and real-world utility, delivering substantial upgrades in a
-Qwen3.6 features a Gated Delta Networks combined with sparse Mixture-of-Experts architecture (35B total parameters, 3B activated), supporting multimodal inputs (text, image, video
+- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) — **Sparse MoE** (35B total, 3B active) on a Gated Delta Networks backbone.
diff -- docs_new/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -10,6 +10,14 @@ export const Qwen36Deployment = () => {
+    modelSize: {
+      name: 'modelSize',
+      title: 'Model Size',
+      items: [
+        { id: '35b-a3b', label: '35B-A3B (MoE)', default: true },
+        { id: '27b', label: '27B (Dense)', default: false },
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29905 - docs: add Qwen3.6-27B-NVFP4 variant to cookbook

- Link: https://github.com/sgl-project/sglang/pull/29905
- Status/date: merged / 2026-07-02
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +50/-12, 111 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs: add Qwen3.6-27B-NVFP4 variant to cookbook"; model line: Qwen3.6; category: performance/backend optimization; main diff: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`; technical summary: Covers "docs: add Qwen3.6-27B-NVFP4 variant to cookbook"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12 (54 lines); hunks: -23,10 +23,19 @@ export const Qwen36Deployment = () => {; -93,8 +102,8 @@ export const Qwen36Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0 (8 lines); hunks: -57,6 +57,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -75,6 +80,9 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12 (54 lines); hunks: -23,10 +23,19 @@ export const Qwen36Deployment = () => {; -93,8 +102,8 @@ export const Qwen36Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0 (8 lines); hunks: -57,6 +57,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -75,6 +80,9 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -23,10 +23,19 @@ export const Qwen36Deployment = () => {
-      items: [
-        { id: 'fp8', label: 'FP8', default: true },
-        { id: 'bf16', label: 'BF16', default: false },
-      ],
+      // NVFP4 is a Blackwell-only, 27B-only checkpoint (nvidia/Qwen3.6-27B-NVFP4);
+      // only surface it when both conditions hold so we never emit an unrunnable command.
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx
@@ -57,6 +57,11 @@ Both variants share the same hybrid reasoning, tool-calling, and multimodal inte
+    <tr>
+      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Qwen3.6-27B (NVFP4)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Dense 27B (Blackwell)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>[nvidia/Qwen3.6-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-27B-NVFP4)</td>
+    </tr>
@@ -75,6 +80,9 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#subdirectory=pytho
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12; `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29964 - [Docs] Use trtllm_mha for Qwen3.6 B300

- Link: https://github.com/sgl-project/sglang/pull/29964
- Status/date: merged / 2026-07-07
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-4, 14 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] Use trtllm_mha for Qwen3.6 B300"; model line: Qwen3.6; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; technical summary: Covers "[Docs] Use trtllm_mha for Qwen3.6 B300"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4 (5 lines); hunks: -222,12 +222,9 @@ export const Qwen36Deployment = () => {.
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4 (5 lines); hunks: -222,12 +222,9 @@ export const Qwen36Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -222,12 +222,9 @@ export const Qwen36Deployment = () => {
-    if (hardware === 'b200') {
+    if (hardware === 'b200' || hardware === 'b300') {
-    if (hardware === 'b300') {
-      cmd += ` \\\n  --attention-backend flashinfer`;
-    }
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4
- Risk and verification: This is mostly docs/examples in `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #31413 - [Docs] Add Qwen3.6 35B NVFP4 to cookbook

- Link: https://github.com/sgl-project/sglang/pull/31413
- Status/date: merged / 2026-07-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +26/-9, 115 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] Add Qwen3.6 35B NVFP4 to cookbook"; model line: Qwen3.6; category: performance/backend optimization; main diff: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; technical summary: Covers "[Docs] Add Qwen3.6 35B NVFP4 to cookbook"; the main implementation surface is `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3 (24 lines); hunks: -47,6 +47,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -78,7 +83,7 @@ uv pip install sglang; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6 (11 lines); hunks: -23,14 +23,13 @@ export const Qwen36Deployment = () => {; -94,8 +93,8 @@ export const Qwen36Deployment = () => {.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3 (24 lines); hunks: -47,6 +47,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -78,7 +83,7 @@ uv pip install sglang
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6 (11 lines); hunks: -23,14 +23,13 @@ export const Qwen36Deployment = () => {; -94,8 +93,8 @@ export const Qwen36Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx
@@ -47,6 +47,11 @@ Both variants share the same hybrid reasoning, tool-calling, and multimodal inte
+    <tr>
+      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>Qwen3.6-35B-A3B (NVFP4)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>MoE 35B / 3B active (Blackwell)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>[nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)</td>
+    </tr>
@@ -78,7 +83,7 @@ uv pip install sglang
diff -- docs_new/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -23,14 +23,13 @@ export const Qwen36Deployment = () => {
-      // NVFP4 is a Blackwell-only, 27B-only checkpoint (nvidia/Qwen3.6-27B-NVFP4);
-      // only surface it when both conditions hold so we never emit an unrunnable command.
+      // NVFP4 checkpoints are available for both model sizes on Blackwell (B200/B300).
-        const nvfp4Supported = values.modelSize === '27b' && (values.hardware === 'b200' || values.hardware === 'b300');
+        const nvfp4Supported = values.hardware === 'b200' || values.hardware === 'b300';
@@ -94,8 +93,8 @@ export const Qwen36Deployment = () => {
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #39813 - [NPU][CI] Fail fast and speed up long-running qwen3.6 accuracy cases

- Link: https://github.com/sgl-project/sglang/pull/39813
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; associated commits `00a9a81b6777`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +12/-3, 52 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1 (3 lines); hunks: -86,9 +86,10 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccuracy...; symbols: TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa, touching `TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa`; `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0 (1 lines); hunks: -91,6 +91,7 @@ class TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa(TestNpuA...; symbols: TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa, touching `TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa`.
- Code diff details:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1 (3 lines); hunks: -86,9 +86,10 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccuracy...; symbols: TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0 (1 lines); hunks: -91,6 +91,7 @@ class TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa(TestNpuA...; symbols: TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa
- Key code excerpts:

```diff
diff -- test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py
@@ -86,9 +86,10 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccuracyTestCaseBase):
+    max_retries = 1
-    eval_batch_size = 8
+    eval_batch_size = 16
diff -- test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py
@@ -91,6 +91,7 @@ class TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa(TestNpuAccuracyTestCaseBas
+    max_retries = 1
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1; `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44707 - [Doc] cookbook: Add RTX Spark Qwen3.6 NVFP4 recipe

- Link: https://github.com/sgl-project/sglang/pull/44707
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`; associated commits `56a3c4fa1676`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +56/-7, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5 (41 lines); `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2 (22 lines).
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5 (41 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2 (22 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5; `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #38678 - [Doc] [NPU] cookbook: add NPU (A3 series) deployment scenarios for Qwen3.6

- Link: https://github.com/sgl-project/sglang/pull/38678
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`; associated commits `9c10e0dd61f0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +202/-5, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2 (157 lines); `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3 (50 lines).
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2 (157 lines)
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3 (50 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2; `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #40889 - [Fix] [NPU] qwen3_6: Set accuracy cases to greedy decoding and tune retries

- Link: https://github.com/sgl-project/sglang/pull/40889
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py`; associated commits `43728298fe28`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +9/-6, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2 (4 lines); `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2 (4 lines); `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1 (3 lines); `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1 (3 lines).
- Code diff details:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2 (4 lines)
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2 (4 lines)
  - `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1 (3 lines)
  - `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1 (3 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2; `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2; `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1; `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46212 - [Feat] [NPU] Quant: support Qwen3.6-35B-A3B-FP8 which is block FP8 MOE.

- Link: https://github.com/sgl-project/sglang/pull/46212
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py`; associated commits `019008afe0b0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 11 files, +586/-54, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0 (141 lines); `python/sglang/srt/layers/quantization/fp8.py` modified +43/-3 (46 lines); `python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13 (28 lines); `python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0 (198 lines).
- Code diff details:
  - `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0 (141 lines)
  - `python/sglang/srt/layers/quantization/fp8.py` modified +43/-3 (46 lines)
  - `python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13 (28 lines)
  - `python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0 (198 lines)
  - `python/sglang/kernels/ops/gemm/npu_block_fp8.py` added +67/-0 (67 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0
  - runtime: `python/sglang/srt/layers/quantization/fp8.py` modified +43/-3; `python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13; `python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0; `python/sglang/kernels/ops/gemm/npu_block_fp8.py` added +67/-0; `python/sglang/srt/hardware_backend/npu/quantization/moe_methods.py` modified +25/-23; `python/sglang/srt/hardware_backend/npu/modules/qwen_vl_processor.py` modified +36/-8
- Risk and verification: The selected diff files include tests in `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48640 - [Test] [NPU] qwen3.6-27b: fail fast on collapsed spec acceptance

- Link: https://github.com/sgl-project/sglang/pull/48640
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; associated commits `2d5a2f51abda`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +59/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0 (59 lines).
- Code diff details:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0 (59 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0
- Risk and verification: The selected diff files include tests in `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49544 - [Test] [NPU] qwen3.6-27b: enable expandable_segments for 1080p perf case

- Link: https://github.com/sgl-project/sglang/pull/49544
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py`; associated commits `c9d2ecbfef0c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +8/-8, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8 (16 lines).
- Code diff details:
  - `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8 (16 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8
- Risk and verification: The selected diff files include tests in `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50267 - [Doc] [NPU] tutorials: Add deployment scripts for dsv4-flash，glm5.2-w4a8，qwen3.6-27b

- Link: https://github.com/sgl-project/sglang/pull/50267
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx`; associated commits `9db23378cafa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +316/-13, 426 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2 (119 lines); hunks: -59,6 +59,7 @@ Before following this tutorial, complete the environment setup...; -128,8 +129,122 @@ swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/....
- Code diff details:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2 (119 lines); hunks: -59,6 +59,7 @@ Before following this tutorial, complete the environment setup...; -128,8 +129,122 @@ swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/...
- Key code excerpts:

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx
@@ -59,6 +59,7 @@ Before following this tutorial, complete the environment setup in the documents
+- [Qwen/Qwen3.6-27B](https://www.modelscope.cn/models/Qwen/Qwen3.6-27B) (BF16, 51.77GB)
@@ -128,8 +129,122 @@ swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.
-with limited hardware resources. This scenario is already covered in the best practice. For the complete, optimized
-deployment commands and benchmark data, see
+with limited hardware resources. Select the tab for the weights you downloaded, then run the script inside the
+container. The two variants differ only in `--quantization modelslim`, which selects the W8A8 checkpoint.
```

- Extracted files (not manually reviewed):
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2
- Risk and verification: The matched documentation or recipe is in `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53543 - [Test] [NPU] qwen3.6-27b: fix the 16k perf OOM and the GPQA W8A8 accuracy drift

- Link: https://github.com/sgl-project/sglang/pull/53543
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py`; associated commits `fd7f03b2ef45`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +12/-1, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0 (9 lines); `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1 (3 lines).
- Code diff details:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0 (9 lines)
  - `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1 (3 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0; `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1
- Risk and verification: The selected diff files include tests in `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54020 - [Test] [NPU] qwen3.6-27b: restore eval batch 16 and trim decode graph sizes

- Link: https://github.com/sgl-project/sglang/pull/54020
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; associated commits `6d630df4674a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +9/-14, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7 (9 lines).
- Code diff details:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7 (9 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7
- Risk and verification: The selected diff files include tests in `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54858 - [Doc] cookbook: Use marlin MoE runner for Qwen3.6-35B-A3B NVFP4 on RTX Spark

- Link: https://github.com/sgl-project/sglang/pull/54858
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`; associated commits `99b6dbf498d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +14/-14, 49 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11 (21 lines); hunks: -110,17 +110,16 @@ Select **RTX Spark** in the generator above to use the sin...; `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3 (7 lines); hunks: -250,8 +250,9 @@ export const Qwen36Deployment = () => {; -260,7 +261,7 @@ export const Qwen36Deployment = () => {.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11 (21 lines); hunks: -110,17 +110,16 @@ Select **RTX Spark** in the generator above to use the sin...
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3 (7 lines); hunks: -250,8 +250,9 @@ export const Qwen36Deployment = () => {; -260,7 +261,7 @@ export const Qwen36Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx
@@ -110,17 +110,16 @@ Select **RTX Spark** in the generator above to use the single-node, single-GPU r
-memory. The contributor tested this command on SGLang `main`. The recipe uses
-the FlashInfer CUTLASS MoE runner,
-`extra_buffer` Mamba radix caching, and a static memory fraction of `0.8`.
-Speculative decoding is not enabled.
-The contributor reported **75 output tokens/s for a single request** on SGLang
-`main`. The exact commit, OS/runtime, memory configuration, input/output lengths,
diff -- docs/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -250,8 +250,9 @@ export const Qwen36Deployment = () => {
-    // RTX Spark (35B-A3B NVFP4 only): user-tested recipe; single GPU, no --attention-backend,
-    // flashinfer_cutlass MoE runner, --mem-fraction-static 0.8, no speculative decoding.
+    // RTX Spark (35B-A3B NVFP4 only): single GPU, no --attention-backend,
+    // marlin MoE runner (keeps 16-bit activations for W4A16_NVFP4 MoE layers),
+    // --mem-fraction-static 0.8, no speculative decoding.
@@ -260,7 +261,7 @@ export const Qwen36Deployment = () => {
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11; `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #58277 - [Test] [NPU] qwen3.6-27b: update GPQA sampling config and accuracy baseline

- Link: https://github.com/sgl-project/sglang/pull/58277
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`; associated commits `a9c1efc2fded`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +5/-11, 34 patch lines available.

- `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +5/-11 (16 lines); hunks: -35,14 +35,6; -107,13 +99,15 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccura...; symbols: TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa

```diff
diff -- test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py
@@ -35,14 +35,6 @@
-    # HCCL_DETERMINISTIC removed to re-measure the temperature=0 drift over
-    # a few nightly runs; put back "HCCL_DETERMINISTIC": "true" if accuracy
-    # failures beyond the 5-question tolerance reappear.
-    # GDN attention path used by the other qwen3.6-27b cases
-    # (test_npu_qwen3_6_27b_1p_gpqa.py and
-    # test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py). The nightly stage
```

### PR #61189 - [Doc] cookbook: Update Qwen3.6 speculative serving config

- Link: https://github.com/sgl-project/sglang/pull/61189
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/configs/Qwen/qwen36.jsx`; associated commits `012dabb7959f`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +31/-12, 100 patch lines available.

- `docs/src/snippets/configs/Qwen/qwen36.jsx` modified +24/-8 (32 lines); hunks: -101,8 +101,10 @@ export const config = (() => {; -121,15 +123,21 @@ export const config = (() => {
- `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +7/-4 (11 lines); hunks: -127,10 +127,11 @@ loss.; -349,6 +350,8 @@ sglang serve \

```diff
diff -- docs/src/snippets/configs/Qwen/qwen36.jsx
@@ -101,8 +101,10 @@ export const config = (() => {
-        const algo = values.hardware === 'a3' ? 'NEXTN' : 'EAGLE';
-        return `--speculative-algorithm ${algo} \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4`;
+        if (values.hardware === 'a3') {
+          return `--speculative-algorithm NEXTN \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4`;
+        }
+        return `--speculative-algorithm EAGLE \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4 \\\n  --max-running-requests
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx
@@ -127,10 +127,11 @@ loss.
-- Speculative decoding (MTP) can significantly reduce latency for interactive use cases.
-- **Mamba Radix Cache**: Qwen3.6's hybrid Gated Delta Networks architecture supports two mamba scheduling strategies via `--mamba-radix-cache-strategy`:
-  - **V1 (`no_buffer`)**: Default. No overlap scheduler, lower memory usage.
-  - **V2 (`extra_buffer`)**: Enables overlap scheduling and branching point caching with `--mamba-radix-cache-strategy extra_buffer --page-size 64`. Requires FLA kernel backend (N
+- Speculative decoding (MTP) can significantly reduce latency for interactive use cases. Pair it with `--max-running-requests 128` (or higher, depending on available GPU memory) s
+- **Mamba Radix Cache**: Qwen3.6's hybrid Gated Delta Networks architecture supports three mamba scheduling strategies via `--mamba-radix-cache-strategy`:
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
