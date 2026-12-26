# TensorRT-LLM MiniCPM / MiniCPM-V / MiniCPM-o 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `tensorrt_llm/_torch/configs/minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976) |
| `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976), [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968), [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#21251](https://github.com/NVIDIA/TensorRT-LLM/pull/21251), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22121](https://github.com/NVIDIA/TensorRT-LLM/pull/22121), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#22500](https://github.com/NVIDIA/TensorRT-LLM/pull/22500), [#22896](https://github.com/NVIDIA/TensorRT-LLM/pull/22896), [#23949](https://github.com/NVIDIA/TensorRT-LLM/pull/23949) |
| `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976), [#21251](https://github.com/NVIDIA/TensorRT-LLM/pull/21251), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22121](https://github.com/NVIDIA/TensorRT-LLM/pull/22121), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |

## PR 覆盖总览

- Git 时间线核对至 [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f)（2026-12-26）
- git 追溯 PR 数: 11
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 11
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-07-28 | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976) | merged | [None][feat] Support MiniCPM-V 4.6 (image + video) on the PyTorch bac… | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tensorrt_llm/_torch/configs/minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` |
| 2026-09-05 | [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968) | merged | [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |
| 2026-11-03 | [#21251](https://github.com/NVIDIA/TensorRT-LLM/pull/21251) | merged | [https://nvbugs/7011503][fix] Pass max_seq_len to MiniCPM-V 4.6 vision attention metadata | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` |
| 2026-11-16 | [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802) | merged | [None][feat] Let users choose the attention backend for each multimodal encoder | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |
| 2026-11-18 | [#22121](https://github.com/NVIDIA/TensorRT-LLM/pull/22121) | merged | [None][refactor] Move family-specific state out of the shared hybrid KV cache manager | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` |
| 2026-11-20 | [#22500](https://github.com/NVIDIA/TensorRT-LLM/pull/22500) | merged | [TRTLLM-17969][refactor] Define the recurrent-state contract and the model-declared state spec | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |
| 2026-11-25 | [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334) | merged | [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |
| 2026-11-27 | [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333) | merged | [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` |
| 2026-12-02 | [#22896](https://github.com/NVIDIA/TensorRT-LLM/pull/22896) | merged | [TRTLLM-17812][refactor] Read the recurrent-state declaration before construction and unify V2 manager selection and construction | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |
| 2026-12-14 | [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) | merged | [None][test] Enable Pyrefly missing-attribute checks in tests | `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`, `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py`, `tensorrt_llm/_torch/pyexecutor/py_executor.py` |
| 2026-12-16 | [#23949](https://github.com/NVIDIA/TensorRT-LLM/pull/23949) | merged | [TRTLLM-18736][refactor] Declare recurrent cache dtype policy on model classes | `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` |

## 逐 PR diff 审计卡

### PR #15976 - [None][feat] Support MiniCPM-V 4.6 (image + video) on the PyTorch bac…

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/15976
- 状态/时间: merged / 2026-07-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/configs/minicpmv4_6.py`, `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；关联提交 `c4f33538bfb1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 8 个文件，+1444/-0，可读 patch 1522 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0 (967 lines); hunks: -0,0 +1,967; symbols: _gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings, __init__，涉及 `_gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings`；`tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: MiniCPMV4_6VisionConfig, __init__, window_hidden_size, window_intermediate_size，涉及 `MiniCPMV4_6VisionConfig, __init__, window_hidden_size`；`tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent, test_respects_explicit_string，涉及 `_minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0 (967 lines); hunks: -0,0 +1,967; symbols: _gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings, __init__
  - `tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: MiniCPMV4_6VisionConfig, __init__, window_hidden_size, window_intermediate_size
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent, test_respects_explicit_string
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -0,0 +1,967 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""MiniCPM-V 4.6 (openbmb/MiniCPM-V-4.6) for the TRT-LLM PyTorch backend.
+Composition:
+  * A SigLIP2-style variable-resolution ViT (NaViT-packed) with an intermediate
+    window-attention merger and a final 2x2 downsample-MLP merger, ported to
diff -- tensorrt_llm/_torch/configs/minicpmv4_6.py
@@ -0,0 +1,123 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""Self-contained config classes for MiniCPM-V 4.6.
+The composite ``minicpmv4_6`` HF config is only registered in
+``transformers>=5.7.0``.  TRT-LLM must load the model on older transformers
+releases too, so we ship lightweight ``PretrainedConfig`` subclasses that mirror
diff -- tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py
@@ -0,0 +1,266 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0; `tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- 状态/时间: merged / 2026-09-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `a56ec2039670`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 336 个文件，+1079/-925，可读 patch 5855 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4 (8 lines); hunks: -46,11 +46,11。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4 (8 lines); hunks: -46,11 +46,11
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -46,11 +46,11 @@
-from ..attention_backend import AttentionMetadata
-from ..attention_backend.interface import PredefinedAttentionMask
-from ..attention_backend.utils import get_attention_backend
+from ..attention.attention import Attention
+from ..attention.backends import AttentionMetadata
+from ..attention.backends.interface import PredefinedAttentionMask
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21251 - [https://nvbugs/7011503][fix] Pass max_seq_len to MiniCPM-V 4.6 vision attention metadata

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21251
- 状态/时间: merged / 2026-11-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；关联提交 `1f0801437c36`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2 个文件，+196/-7，可读 patch 243 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2 (27 lines); hunks: -57,6 +57,7; -489,7 +490,7 @@ def forward(; symbols: forward, MiniCPMV4_6VisionModel, __init__, setup_attn_metadata，涉及 `forward, MiniCPMV4_6VisionModel, __init__`；`tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5 (176 lines); hunks: -12,12 +12,12; -264,3 +264,169 @@ def test_native_minicpmv4_6_config_available():; symbols: test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids，涉及 `test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2 (27 lines); hunks: -57,6 +57,7; -489,7 +490,7 @@ def forward(; symbols: forward, MiniCPMV4_6VisionModel, __init__, setup_attn_metadata
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5 (176 lines); hunks: -12,12 +12,12; -264,3 +264,169 @@ def test_native_minicpmv4_6_config_available():; symbols: test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -57,6 +57,7 @@
+from .modeling_multimodal_encoder import MultimodalEncoderMixin
@@ -489,7 +490,7 @@ def forward(
-class MiniCPMV4_6VisionModel(nn.Module):
+class MiniCPMV4_6VisionModel(nn.Module, MultimodalEncoderMixin):
@@ -541,6 +542,26 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
+        # Per-segment capacity required by the shared encoder metadata helper.
diff -- tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py
@@ -12,12 +12,12 @@
-"""Unit tests for MiniCPM-V 4.6 config loading on the PyTorch backend.
+"""Unit tests for MiniCPM-V 4.6 configuration and multimodal forward.
-These tests are intentionally CPU-only and do not require model weights or a
-native ``minicpmv4_6`` transformers release, so they run (and protect the fix)
-on the repo's currently-pinned ``transformers==5.5.4`` CI as well as on
-``>=5.7.0``:
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- 状态/时间: merged / 2026-11-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `ed33911e7de4`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 43 个文件，+1097/-14，可读 patch 1633 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2 (10 lines); hunks: -526,7 +526,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -541,7 +543,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, call_with_text_prompt, MiniCPMV4_6Model，涉及 `__init__, call_with_text_prompt, MiniCPMV4_6Model`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2 (10 lines); hunks: -526,7 +526,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -541,7 +543,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, call_with_text_prompt, MiniCPMV4_6Model
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -526,7 +526,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
-            model_config, quant_config=QuantConfig(), mapping=Mapping()
+            model_config.with_encoder_attention_backend("vision"),
+            quant_config=QuantConfig(),
+            mapping=Mapping(),
@@ -541,7 +543,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig]):
-        self.metadata_cls = get_attention_backend(model_config.attn_backend).Metadata
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22121 - [None][refactor] Move family-specific state out of the shared hybrid KV cache manager

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22121
- 状态/时间: merged / 2026-11-18
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；关联提交 `e38092232283`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 60 个文件，+4624/-1790，可读 patch 8868 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0 (5 lines); hunks: -907,6 +907,11 @@ class MiniCPMV4_6Model(PreTrainedModel):; symbols: MiniCPMV4_6Model, mamba_metadata_cls, of, __init__，涉及 `MiniCPMV4_6Model, mamba_metadata_cls, of`；`tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -273,7 +273,7 @@ def test_minicpmv46_multimodal_forward():; -342,7 +342,7 @@ def test_minicpmv46_multimodal_forward():; symbols: test_minicpmv46_multimodal_forward，涉及 `test_minicpmv46_multimodal_forward`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0 (5 lines); hunks: -907,6 +907,11 @@ class MiniCPMV4_6Model(PreTrainedModel):; symbols: MiniCPMV4_6Model, mamba_metadata_cls, of, __init__
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -273,7 +273,7 @@ def test_minicpmv46_multimodal_forward():; -342,7 +342,7 @@ def test_minicpmv46_multimodal_forward():; symbols: test_minicpmv46_multimodal_forward
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -907,6 +907,11 @@ class MiniCPMV4_6Model(PreTrainedModel):
+    @property
+    def mamba_metadata_cls(self):
+        """The Mamba metadata class of the language model's recurrent layers."""
+        return getattr(self.llm, "mamba_metadata_cls", None)
diff -- tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py
@@ -273,7 +273,7 @@ def test_minicpmv46_multimodal_forward():
-    from tensorrt_llm._torch.modules.mamba.mamba2_metadata import Mamba2Metadata
+    from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
@@ -342,7 +342,7 @@ def test_minicpmv46_multimodal_forward():
-            mamba_metadata=Mamba2Metadata(1, chunk_size=128, max_num_tokens=4),
+            mamba_metadata=GDNMambaMetadata(1, chunk_size=128, max_num_tokens=4),
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22500 - [TRTLLM-17969][refactor] Define the recurrent-state contract and the model-declared state spec

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22500
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `dba48932d1b9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 15 个文件，+1149/-9，可读 patch 1402 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2 (23 lines); hunks: -22,7 +22,7; -65,7 +65,15; symbols: _gelu_tanh, mamba_metadata_cls, of, get_recurrent_state_spec，涉及 `_gelu_tanh, mamba_metadata_cls, of`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2 (23 lines); hunks: -22,7 +22,7; -65,7 +65,15; symbols: _gelu_tanh, mamba_metadata_cls, of, get_recurrent_state_spec
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -22,7 +22,7 @@
-from typing import Dict, List, Optional, Tuple
+from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
@@ -65,7 +65,15 @@
-from .modeling_utils import QuantConfig, _load_weights_impl, register_auto_model
+from .modeling_utils import (
+    QuantConfig,
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `5f937b573483`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+744/-352，可读 patch 2004 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3 (4 lines); hunks: -781,8 +781,6 @@ def _preprocess(; -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; symbols: _preprocess, get_num_tokens_per_image, get_num_tokens_per_video，涉及 `_preprocess, get_num_tokens_per_image, get_num_tokens_per_video`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3 (4 lines); hunks: -781,8 +781,6 @@ def _preprocess(; -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; symbols: _preprocess, get_num_tokens_per_image, get_num_tokens_per_video
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -781,8 +781,6 @@ def _preprocess(
-        # load_video hands us CHW float frames already scaled to [0, 1], so
-        # the HF rescale (x / 255) must be skipped for video.
@@ -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:
-        do_rescale = not (frames and isinstance(frames[0], torch.Tensor))
+        do_rescale = not (len(frames) and isinstance(frames[0], torch.Tensor))
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- 状态/时间: merged / 2026-11-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；关联提交 `b976c4136ca0`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 46 个文件，+2785/-211，可读 patch 3881 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9 (16 lines); hunks: -182,13 +182,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; -522,9 +520,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, forward，涉及 `__init__, forward`；`tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0 (4 lines); hunks: -392,6 +392,7 @@ def test_minicpmv46_multimodal_forward():; -413,6 +414,9 @@ def test_minicpmv46_vision_attn_capacity_is_stable_across_gr...; symbols: test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids，涉及 `test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9 (16 lines); hunks: -182,13 +182,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; -522,9 +520,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, forward
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0 (4 lines); hunks: -392,6 +392,7 @@ def test_minicpmv46_multimodal_forward():; -413,6 +414,9 @@ def test_minicpmv46_vision_attn_capacity_is_stable_across_gr...; symbols: test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -182,13 +182,11 @@ def __init__(self, model_config: ModelConfig[PretrainedConfig], layer_idx: int):
+            # Vision attention runs eagerly from the VL wrapper (outside the
+            # compiled LM region); unregistered, `forward_impl` uses the eager
+            # path with the vision-local `attn_metadata` instead of the LM's.
+            register_to_config=False,
-        # Vision attention runs eagerly from the VL wrapper (outside the
-        # compiled LM region); unregister so `forward_impl` uses the eager path
diff -- tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py
@@ -392,6 +392,7 @@ def test_minicpmv46_multimodal_forward():
+    from tensorrt_llm._torch.attention.attention import Attention
@@ -413,6 +414,9 @@ def test_minicpmv46_vision_attn_capacity_is_stable_across_grids():
+    # Vision attention stays out of the registry the decoder's custom op reads.
+    attentions = [module for module in vision.modules() if isinstance(module, Attention)]
+    assert attentions and not any(module.register_to_config for module in attentions)
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22896 - [TRTLLM-17812][refactor] Read the recurrent-state declaration before construction and unify V2 manager selection and construction

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22896
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `b4e1b6872a8d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 71 个文件，+2470/-1334，可读 patch 6026 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3 (12 lines); hunks: -69,6 +69,7; -916,17 +917,22 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec, get_recurrent_kv_cache_manager_cls，涉及 `mamba_metadata_cls, of, get_recurrent_state_spec`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3 (12 lines); hunks: -69,6 +69,7; -916,17 +917,22 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec, get_recurrent_kv_cache_manager_cls
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -69,6 +69,7 @@
+    resolve_recurrent_kv_cache_manager_cls,
@@ -916,17 +917,22 @@ def mamba_metadata_cls(self):
-    @classmethod
+    @staticmethod
-        cls,
-    ) -> "RecurrentStateSpec | None":
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`；关联提交 `be0ef84367a5`
- 自动提取（不是人工审计）: GitHub files API，479 个文件，+3945/-2004，可读补丁 19216 行。

- `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +1/-0 (1 lines); hunks: -261,6 +261,7 @@ def test_passes_on_supported_transformers(self, monkeypatch,...; symbols: test_passes_on_supported_transformers, test_native_minicpmv4_6_config_available
- `tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py` modified +3/-0 (3 lines); hunks: -23,6 +23,9 @@ class ConsumableWeightsDict:; symbols: ConsumableWeightsDict, __init__
- `tensorrt_llm/_torch/pyexecutor/py_executor.py` modified +85/-58 (143 lines); hunks: -19,7 +19,7; -58,6 +58,7; symbols: PyExecutor, _initialize_execution, on_detected, _maybe_record_hang_diagnostic_phase
- `tensorrt_llm/executor/zmq_wire/codec.py` modified +66/-55 (121 lines); hunks: -124,7 +124,7 @@ def put_blob(; -135,10 +135,10 @@ def get_blob(; symbols: put_blob, get_blob, track_shm
- `tensorrt_llm/llmapi/llm.py` modified +68/-9 (77 lines); hunks: -24,7 +24,7; -35,7 +35,8; symbols: RequestOutput, __init__, BaseLLM, _validate_prepared_media
- `tensorrt_llm/contracts/engine/v1/wire_codec.py` modified +42/-28 (70 lines); hunks: -148,11 +148,22 @@ class FrameRow:; -165,7 +176,7 @@ def encode_frame(; symbols: FrameRow, parsed_extra, encode_frame, _encode_frame_python
- `tensorrt_llm/_torch/utils.py` modified +36/-25 (61 lines); hunks: -8,7 +8,7; -23,30 +23,41; symbols: AuxStreamType, EventType, is_gdn_replay_enabled
- `tensorrt_llm/_torch/distributed/communicator.py` modified +35/-7 (42 lines); hunks: -22,7 +22,8; -59,6 +60,9; symbols: reduce_op_to_mpi, Distributed, recv_object, isend_object

```diff
diff -- tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py
@@ -261,6 +261,7 @@ def test_passes_on_supported_transformers(self, monkeypatch, version):
+    # pyrefly: ignore [missing-module-attribute]
diff -- tensorrt_llm/_torch/models/checkpoints/base_weight_loader.py
@@ -23,6 +23,9 @@ class ConsumableWeightsDict:
+    checkpoint_dir: str | None = None
+    checkpoint_prefix: str = ""
diff -- tensorrt_llm/_torch/pyexecutor/py_executor.py
@@ -19,7 +19,7 @@
-                    cast)
+                    cast, overload)
@@ -58,6 +58,7 @@
+                                          DSparkDecodingConfig,
@@ -121,7 +122,8 @@
-from .cuda_graph_runner import ADPShapeAgreement, CUDAGraphRunner
diff -- tensorrt_llm/executor/zmq_wire/codec.py
@@ -124,7 +124,7 @@ def put_blob(
-    ) -> ProtoMessage: ...
```

### PR #23949 - [TRTLLM-18736][refactor] Declare recurrent cache dtype policy on model classes

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23949
- 状态/时间: merged / 2026-12-16
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`；关联提交 `1939e7a049bb`
- 自动提取（不是人工审计）: GitHub files API，21 个文件，+645/-82，可读补丁 1098 行。

- `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +3/-0 (3 lines); hunks: -71,6 +71,7; -917,6 +918,8 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -71,6 +71,7 @@
+    resolve_text_recurrent_state_dtype,
@@ -917,6 +918,8 @@ def mamba_metadata_cls(self):
+    get_recurrent_state_dtype = staticmethod(resolve_text_recurrent_state_dtype)
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
