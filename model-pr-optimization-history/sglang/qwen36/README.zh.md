# SGLang Qwen3.6 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` | [#38678](https://github.com/sgl-project/sglang/pull/38678), [#44707](https://github.com/sgl-project/sglang/pull/44707), [#54858](https://github.com/sgl-project/sglang/pull/54858), [#61189](https://github.com/sgl-project/sglang/pull/61189) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_6_27b.mdx` | 未匹配到收录的 PR |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_6_35b_a3b.mdx` | 未匹配到收录的 PR |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` | [#50267](https://github.com/sgl-project/sglang/pull/50267) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_35b_a3b.mdx` | 未匹配到收录的 PR |
| `docs/src/snippets/configs/Qwen/qwen36.jsx` | [#61189](https://github.com/sgl-project/sglang/pull/61189) |
| `test/manual/ascend/llm_models/test_npu_qwen3_6_27b_modelslim_mxfp8_kv_gpqa.py` | 未匹配到收录的 PR |
| `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` | [#46212](https://github.com/sgl-project/sglang/pull/46212) |
| `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` | [#39813](https://github.com/sgl-project/sglang/pull/39813), [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` | [#39813](https://github.com/sgl-project/sglang/pull/39813), [#40889](https://github.com/sgl-project/sglang/pull/40889), [#48640](https://github.com/sgl-project/sglang/pull/48640), [#53543](https://github.com/sgl-project/sglang/pull/53543), [#54020](https://github.com/sgl-project/sglang/pull/54020), [#58277](https://github.com/sgl-project/sglang/pull/58277) |
| `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` | [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` | [#40889](https://github.com/sgl-project/sglang/pull/40889) |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1024x1024_30_out1024_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` | [#49544](https://github.com/sgl-project/sglang/pull/49544) |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_2p_in64k_out1k_prefix90_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in64k_out1k_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in128k_out1k_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` | [#53543](https://github.com/sgl-project/sglang/pull/53543) |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in128k_out1k_prefix90_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in3k5_out1k5_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_50ms.py` | 未匹配到收录的 PR |
| `test/registered/npu/performance/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms.py` | 未匹配到收录的 PR |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 13
- 原文档显式引用补充 PR 数: 4
- 当前文档总 PR 数: 17
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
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

## 逐 PR diff 审计卡

### PR #23486 - docs(cookbook): add Qwen3.6-27B dense variant

- 链接: https://github.com/sgl-project/sglang/pull/23486
- 状态/时间: merged / 2026-04-22
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+55/-17，可读 patch 170 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs(cookbook): add Qwen3.6-27B dense variant」；模型线: Qwen3.6；类别: 文档/测试/CI；主要 diff: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；技术摘要: 覆盖「docs(cookbook): add Qwen3.6-27B dense variant」；主要实现面是 `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10 (40 lines); hunks: -1,26 +1,29; -29,30 +32,43 @@ Qwen3.6 features a Gated Delta Networks combined with sparse...；`docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7 (32 lines); hunks: -10,6 +10,14 @@ export const Qwen36Deployment = () => {; -66,9 +74,18 @@ export const Qwen36Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10 (40 lines); hunks: -1,26 +1,29; -29,30 +32,43 @@ Qwen3.6 features a Gated Delta Networks combined with sparse...
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7 (32 lines); hunks: -10,6 +10,14 @@ export const Qwen36Deployment = () => {; -66,9 +74,18 @@ export const Qwen36Deployment = () => {
- 关键代码摘录:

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

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +30/-10; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +25/-7
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29905 - docs: add Qwen3.6-27B-NVFP4 variant to cookbook

- 链接: https://github.com/sgl-project/sglang/pull/29905
- 状态/时间: merged / 2026-07-02
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+50/-12，可读 patch 111 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「docs: add Qwen3.6-27B-NVFP4 variant to cookbook」；模型线: Qwen3.6；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`；技术摘要: 覆盖「docs: add Qwen3.6-27B-NVFP4 variant to cookbook」；主要实现面是 `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12 (54 lines); hunks: -23,10 +23,19 @@ export const Qwen36Deployment = () => {; -93,8 +102,8 @@ export const Qwen36Deployment = () => {；`docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0 (8 lines); hunks: -57,6 +57,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -75,6 +80,9 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#...。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12 (54 lines); hunks: -23,10 +23,19 @@ export const Qwen36Deployment = () => {; -93,8 +102,8 @@ export const Qwen36Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0 (8 lines); hunks: -57,6 +57,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -75,6 +80,9 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#...
- 关键代码摘录:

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

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +42/-12; `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +8/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #29964 - [Docs] Use trtllm_mha for Qwen3.6 B300

- 链接: https://github.com/sgl-project/sglang/pull/29964
- 状态/时间: merged / 2026-07-07
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+1/-4，可读 patch 14 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Use trtllm_mha for Qwen3.6 B300」；模型线: Qwen3.6；类别: 文档/测试/CI；主要 diff: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；技术摘要: 覆盖「[Docs] Use trtllm_mha for Qwen3.6 B300」；主要实现面是 `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4 (5 lines); hunks: -222,12 +222,9 @@ export const Qwen36Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4 (5 lines); hunks: -222,12 +222,9 @@ export const Qwen36Deployment = () => {
- 关键代码摘录:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen36-deployment.jsx
@@ -222,12 +222,9 @@ export const Qwen36Deployment = () => {
-    if (hardware === 'b200') {
+    if (hardware === 'b200' || hardware === 'b300') {
-    if (hardware === 'b300') {
-      cmd += ` \\\n  --attention-backend flashinfer`;
-    }
```

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +1/-4
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #31413 - [Docs] Add Qwen3.6 35B NVFP4 to cookbook

- 链接: https://github.com/sgl-project/sglang/pull/31413
- 状态/时间: merged / 2026-07-25
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+26/-9，可读 patch 115 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Add Qwen3.6 35B NVFP4 to cookbook」；模型线: Qwen3.6；类别: 性能/后端优化；主要 diff: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；技术摘要: 覆盖「[Docs] Add Qwen3.6 35B NVFP4 to cookbook」；主要实现面是 `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3 (24 lines); hunks: -47,6 +47,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -78,7 +83,7 @@ uv pip install sglang；`docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6 (11 lines); hunks: -23,14 +23,13 @@ export const Qwen36Deployment = () => {; -94,8 +93,8 @@ export const Qwen36Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3 (24 lines); hunks: -47,6 +47,11 @@ Both variants share the same hybrid reasoning, tool-calling,...; -78,7 +83,7 @@ uv pip install sglang
  - `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6 (11 lines); hunks: -23,14 +23,13 @@ export const Qwen36Deployment = () => {; -94,8 +93,8 @@ export const Qwen36Deployment = () => {
- 关键代码摘录:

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

- 已读文件:
  - docs: `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +21/-3; `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx` modified +5/-6
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs_new/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #39813 - [NPU][CI] Fail fast and speed up long-running qwen3.6 accuracy cases

- 链接: https://github.com/sgl-project/sglang/pull/39813
- 状态/时间: merged / 2026-09-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；关联提交 `00a9a81b6777`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 4 个文件，+12/-3，可读 patch 52 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1 (3 lines); hunks: -86,9 +86,10 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccuracy...; symbols: TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa，涉及 `TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa`；`test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0 (1 lines); hunks: -91,6 +91,7 @@ class TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa(TestNpuA...; symbols: TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa，涉及 `TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa`。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1 (3 lines); hunks: -86,9 +86,10 @@ class TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa(TestNpuAccuracy...; symbols: TestNPUQwen3_6_27B_1P_In3k5_Out1k5_gpqa
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0 (1 lines); hunks: -91,6 +91,7 @@ class TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa(TestNpuA...; symbols: TestNPUQwen3_6_27B_1P_In64k_Out1k_Prefix90_gpqa
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-1; `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +1/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #44707 - [Doc] cookbook: Add RTX Spark Qwen3.6 NVFP4 recipe

- 链接: https://github.com/sgl-project/sglang/pull/44707
- 状态/时间: merged / 2026-10-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`；关联提交 `56a3c4fa1676`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+56/-7，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5 (41 lines)；`docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2 (22 lines)。
- 代码 diff 细节:
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5 (41 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2 (22 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +36/-5; `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +20/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/src/snippets/autoregressive/qwen36-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #38678 - [Doc] [NPU] cookbook: add NPU (A3 series) deployment scenarios for Qwen3.6

- 链接: https://github.com/sgl-project/sglang/pull/38678
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`；关联提交 `9c10e0dd61f0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+202/-5，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2 (157 lines)；`docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3 (50 lines)。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2 (157 lines)
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3 (50 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +155/-2; `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +47/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #40889 - [Fix] [NPU] qwen3_6: Set accuracy cases to greedy decoding and tune retries

- 链接: https://github.com/sgl-project/sglang/pull/40889
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py`；关联提交 `43728298fe28`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+9/-6，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2 (4 lines)；`test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2 (4 lines)；`test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1 (3 lines)；`test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1 (3 lines)。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2 (4 lines)
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2 (4 lines)
  - `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1 (3 lines)
  - `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1 (3 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py` modified +2/-2; `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-2; `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py` modified +2/-1; `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_1p_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_aime26.py`, `test/registered/npu/accuracy/qwen3_6_35b_a3b/test_npu_qwen3_6_35b_a3b_1p_in64k_out1k_prefix90_50ms_aime26.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #46212 - [Feat] [NPU] Quant: support Qwen3.6-35B-A3B-FP8 which is block FP8 MOE.

- 链接: https://github.com/sgl-project/sglang/pull/46212
- 状态/时间: merged / 2026-10-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py`；关联提交 `019008afe0b0`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 11 个文件，+586/-54，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0 (141 lines)；`python/sglang/srt/layers/quantization/fp8.py` modified +43/-3 (46 lines)；`python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13 (28 lines)；`python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0 (198 lines)。
- 代码 diff 细节:
  - `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0 (141 lines)
  - `python/sglang/srt/layers/quantization/fp8.py` modified +43/-3 (46 lines)
  - `python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13 (28 lines)
  - `python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0 (198 lines)
  - `python/sglang/kernels/ops/gemm/npu_block_fp8.py` added +67/-0 (67 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py` added +141/-0
  - runtime: `python/sglang/srt/layers/quantization/fp8.py` modified +43/-3; `python/sglang/srt/layers/moe/moe_runner/ascend.py` modified +15/-13; `python/sglang/srt/hardware_backend/npu/quantization/block_fp8_moe.py` added +198/-0; `python/sglang/kernels/ops/gemm/npu_block_fp8.py` added +67/-0; `python/sglang/srt/hardware_backend/npu/quantization/moe_methods.py` modified +25/-23; `python/sglang/srt/hardware_backend/npu/modules/qwen_vl_processor.py` modified +36/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/accuracy/models/test_npu_qwen36_block_fp8_gsm8k.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #48640 - [Test] [NPU] qwen3.6-27b: fail fast on collapsed spec acceptance

- 链接: https://github.com/sgl-project/sglang/pull/48640
- 状态/时间: merged / 2026-11-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；关联提交 `2d5a2f51abda`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+59/-0，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0 (59 lines)。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0 (59 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +59/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #49544 - [Test] [NPU] qwen3.6-27b: enable expandable_segments for 1080p perf case

- 链接: https://github.com/sgl-project/sglang/pull/49544
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py`；关联提交 `c9d2ecbfef0c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+8/-8，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8 (16 lines)。
- 代码 diff 细节:
  - `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8 (16 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py` modified +8/-8
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_1p_in1080p_30_out256_50ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #50267 - [Doc] [NPU] tutorials: Add deployment scripts for dsv4-flash，glm5.2-w4a8，qwen3.6-27b

- 链接: https://github.com/sgl-project/sglang/pull/50267
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx`；关联提交 `9db23378cafa`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 3 个文件，+316/-13，可读 patch 426 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2 (119 lines); hunks: -59,6 +59,7 @@ Before following this tutorial, complete the environment setup...; -128,8 +129,122 @@ swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/...。
- 代码 diff 细节:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2 (119 lines); hunks: -59,6 +59,7 @@ Before following this tutorial, complete the environment setup...; -128,8 +129,122 @@ swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/...
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx` modified +117/-2
- 验证与风险: 该 PR 主要落在文档/示例 `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_6_27b.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #53543 - [Test] [NPU] qwen3.6-27b: fix the 16k perf OOM and the GPQA W8A8 accuracy drift

- 链接: https://github.com/sgl-project/sglang/pull/53543
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py`；关联提交 `fd7f03b2ef45`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 3 个文件，+12/-1，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0 (9 lines)；`test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1 (3 lines)。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0 (9 lines)
  - `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1 (3 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +9/-0; `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py` modified +2/-1
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`, `test/registered/npu/performance/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_2p_in16k_out1k_50ms.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54020 - [Test] [NPU] qwen3.6-27b: restore eval batch 16 and trim decode graph sizes

- 链接: https://github.com/sgl-project/sglang/pull/54020
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；关联提交 `6d630df4674a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 2 个文件，+9/-14，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7 (9 lines)。
- 代码 diff 细节:
  - `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7 (9 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py` modified +2/-7
- 验证与风险: 选中的变更文件包含测试 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #54858 - [Doc] cookbook: Use marlin MoE runner for Qwen3.6-35B-A3B NVFP4 on RTX Spark

- 链接: https://github.com/sgl-project/sglang/pull/54858
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`；关联提交 `99b6dbf498d4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+14/-14，可读 patch 49 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11 (21 lines); hunks: -110,17 +110,16 @@ Select **RTX Spark** in the generator above to use the sin...；`docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3 (7 lines); hunks: -250,8 +250,9 @@ export const Qwen36Deployment = () => {; -260,7 +261,7 @@ export const Qwen36Deployment = () => {。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11 (21 lines); hunks: -110,17 +110,16 @@ Select **RTX Spark** in the generator above to use the sin...
  - `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3 (7 lines); hunks: -250,8 +250,9 @@ export const Qwen36Deployment = () => {; -260,7 +261,7 @@ export const Qwen36Deployment = () => {
- 关键代码摘录:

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

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx` modified +10/-11; `docs/src/snippets/autoregressive/qwen36-deployment.jsx` modified +4/-3
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/autoregressive/qwen36-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #58277 - [Test] [NPU] qwen3.6-27b: update GPQA sampling config and accuracy baseline

- 链接: https://github.com/sgl-project/sglang/pull/58277
- 状态/时间: merged / 2026-12-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/npu/accuracy/qwen3_6_27b/test_npu_qwen3_6_27b_w8a8_1p_in3k5_out1k5_50ms_gpqa.py`；关联提交 `a9c1efc2fded`
- 自动提取（不是人工审计）: GitHub files API，1 个文件，+5/-11，可读补丁 34 行。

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

- 链接: https://github.com/sgl-project/sglang/pull/61189
- 状态/时间: merged / 2026-12-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/Qwen/Qwen3.6.mdx`, `docs/src/snippets/configs/Qwen/qwen36.jsx`；关联提交 `012dabb7959f`
- 自动提取（不是人工审计）: GitHub files API，2 个文件，+31/-12，可读补丁 100 行。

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
