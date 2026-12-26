# TensorRT-LLM MiniCPM / MiniCPM-V / MiniCPM-o Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `tensorrt_llm/_torch/configs/minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976) |
| `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976), [#17968](https://github.com/NVIDIA/TensorRT-LLM/pull/17968), [#20802](https://github.com/NVIDIA/TensorRT-LLM/pull/20802), [#21251](https://github.com/NVIDIA/TensorRT-LLM/pull/21251), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22121](https://github.com/NVIDIA/TensorRT-LLM/pull/22121), [#22334](https://github.com/NVIDIA/TensorRT-LLM/pull/22334), [#22500](https://github.com/NVIDIA/TensorRT-LLM/pull/22500), [#22896](https://github.com/NVIDIA/TensorRT-LLM/pull/22896), [#23949](https://github.com/NVIDIA/TensorRT-LLM/pull/23949) |
| `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` | [#15976](https://github.com/NVIDIA/TensorRT-LLM/pull/15976), [#21251](https://github.com/NVIDIA/TensorRT-LLM/pull/21251), [#21333](https://github.com/NVIDIA/TensorRT-LLM/pull/21333), [#22121](https://github.com/NVIDIA/TensorRT-LLM/pull/22121), [#23630](https://github.com/NVIDIA/TensorRT-LLM/pull/23630) |

## PR Coverage Summary

- Git timeline checked through [84054dc4b464](https://github.com/NVIDIA/TensorRT-LLM/commit/84054dc4b4645ac7d09c4ea57cfccab2ccbe209f) on 2026-12-26
- Git-traced PRs: 11
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 11
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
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

## Per-PR Diff Audit Cards

### PR #15976 - [None][feat] Support MiniCPM-V 4.6 (image + video) on the PyTorch bac…

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/15976
- Status/date: merged / 2026-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/configs/minicpmv4_6.py`, `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; associated commits `c4f33538bfb1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1444/-0, 1522 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0 (967 lines); hunks: -0,0 +1,967; symbols: _gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings, __init__, touching `_gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings`; `tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: MiniCPMV4_6VisionConfig, __init__, window_hidden_size, window_intermediate_size, touching `MiniCPMV4_6VisionConfig, __init__, window_hidden_size`; `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent, test_respects_explicit_string, touching `_minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0 (967 lines); hunks: -0,0 +1,967; symbols: _gelu_tanh, _ensure_transformers_supports_minicpmv4_6, MiniCPMV4_6VisionEmbeddings, __init__
  - `tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0 (123 lines); hunks: -0,0 +1,123; symbols: MiniCPMV4_6VisionConfig, __init__, window_hidden_size, window_intermediate_size
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0 (266 lines); hunks: -0,0 +1,266; symbols: _minicpmv4_6_config_dict, TestResolveCompositeTorchDtype, test_defaults_to_bfloat16_when_absent, test_respects_explicit_string
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` added +967/-0; `tensorrt_llm/_torch/configs/minicpmv4_6.py` added +123/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` added +266/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #17968 - [TRTLLM-14558][chore] Consolidate the Attention domain: modules, backends and unit tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/17968
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `a56ec2039670`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 336 files, +1079/-925, 5855 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4 (8 lines); hunks: -46,11 +46,11.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4 (8 lines); hunks: -46,11 +46,11
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21251 - [https://nvbugs/7011503][fix] Pass max_seq_len to MiniCPM-V 4.6 vision attention metadata

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21251
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; associated commits `1f0801437c36`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +196/-7, 243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2 (27 lines); hunks: -57,6 +57,7; -489,7 +490,7 @@ def forward(; symbols: forward, MiniCPMV4_6VisionModel, __init__, setup_attn_metadata, touching `forward, MiniCPMV4_6VisionModel, __init__`; `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5 (176 lines); hunks: -12,12 +12,12; -264,3 +264,169 @@ def test_native_minicpmv4_6_config_available():; symbols: test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids, touching `test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2 (27 lines); hunks: -57,6 +57,7; -489,7 +490,7 @@ def forward(; symbols: forward, MiniCPMV4_6VisionModel, __init__, setup_attn_metadata
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5 (176 lines); hunks: -12,12 +12,12; -264,3 +264,169 @@ def test_native_minicpmv4_6_config_available():; symbols: test_native_minicpmv4_6_config_available, test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +25/-2
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +171/-5
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20802 - [None][feat] Let users choose the attention backend for each multimodal encoder

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/20802
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `ed33911e7de4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 43 files, +1097/-14, 1633 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2 (10 lines); hunks: -526,7 +526,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -541,7 +543,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, call_with_text_prompt, MiniCPMV4_6Model, touching `__init__, call_with_text_prompt, MiniCPMV4_6Model`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2 (10 lines); hunks: -526,7 +526,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; -541,7 +543,7 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, call_with_text_prompt, MiniCPMV4_6Model
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22121 - [None][refactor] Move family-specific state out of the shared hybrid KV cache manager

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22121
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; associated commits `e38092232283`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +4624/-1790, 8868 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0 (5 lines); hunks: -907,6 +907,11 @@ class MiniCPMV4_6Model(PreTrainedModel):; symbols: MiniCPMV4_6Model, mamba_metadata_cls, of, __init__, touching `MiniCPMV4_6Model, mamba_metadata_cls, of`; `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -273,7 +273,7 @@ def test_minicpmv46_multimodal_forward():; -342,7 +342,7 @@ def test_minicpmv46_multimodal_forward():; symbols: test_minicpmv46_multimodal_forward, touching `test_minicpmv46_multimodal_forward`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0 (5 lines); hunks: -907,6 +907,11 @@ class MiniCPMV4_6Model(PreTrainedModel):; symbols: MiniCPMV4_6Model, mamba_metadata_cls, of, __init__
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2 (4 lines); hunks: -273,7 +273,7 @@ def test_minicpmv46_multimodal_forward():; -342,7 +342,7 @@ def test_minicpmv46_multimodal_forward():; symbols: test_minicpmv46_multimodal_forward
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +5/-0
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22500 - [TRTLLM-17969][refactor] Define the recurrent-state contract and the model-declared state spec

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22500
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `dba48932d1b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +1149/-9, 1402 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2 (23 lines); hunks: -22,7 +22,7; -65,7 +65,15; symbols: _gelu_tanh, mamba_metadata_cls, of, get_recurrent_state_spec, touching `_gelu_tanh, mamba_metadata_cls, of`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2 (23 lines); hunks: -22,7 +22,7; -65,7 +65,15; symbols: _gelu_tanh, mamba_metadata_cls, of, get_recurrent_state_spec
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +21/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22334 - [None][perf] BREAKING: Decode images as PIL and video as uint8 by default and remove format and device from media_io_kwargs

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22334
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `5f937b573483`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +744/-352, 2004 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3 (4 lines); hunks: -781,8 +781,6 @@ def _preprocess(; -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; symbols: _preprocess, get_num_tokens_per_image, get_num_tokens_per_video, touching `_preprocess, get_num_tokens_per_image, get_num_tokens_per_video`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3 (4 lines); hunks: -781,8 +781,6 @@ def _preprocess(; -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:; symbols: _preprocess, get_num_tokens_per_image, get_num_tokens_per_video
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -781,8 +781,6 @@ def _preprocess(
-        # load_video hands us CHW float frames already scaled to [0, 1], so
-        # the HF rescale (x / 255) must be skipped for video.
@@ -812,7 +810,7 @@ def get_num_tokens_per_image(self, *, image, **kwargs) -> int:
-        do_rescale = not (frames and isinstance(frames[0], torch.Tensor))
+        do_rescale = not (len(frames) and isinstance(frames[0], torch.Tensor))
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +1/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21333 - [None][perf] Enable breakable prefill CUDA graphs for multimodal models, for text and media requests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21333
- Status/date: merged / 2026-11-27
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`, `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; associated commits `b976c4136ca0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 46 files, +2785/-211, 3881 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9 (16 lines); hunks: -182,13 +182,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; -522,9 +520,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, forward, touching `__init__, forward`; `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0 (4 lines); hunks: -392,6 +392,7 @@ def test_minicpmv46_multimodal_forward():; -413,6 +414,9 @@ def test_minicpmv46_vision_attn_capacity_is_stable_across_gr...; symbols: test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids, touching `test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9 (16 lines); hunks: -182,13 +182,11 @@ def __init__(self, model_config: ModelConfig[PretrainedCon...; -522,9 +520,9 @@ def __init__(self, model_config: ModelConfig[PretrainedConfi...; symbols: __init__, forward
  - `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0 (4 lines); hunks: -392,6 +392,7 @@ def test_minicpmv46_multimodal_forward():; -413,6 +414,9 @@ def test_minicpmv46_vision_attn_capacity_is_stable_across_gr...; symbols: test_minicpmv46_multimodal_forward, test_minicpmv46_vision_attn_capacity_is_stable_across_grids
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +7/-9
  - tests: `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py` modified +4/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22896 - [TRTLLM-17812][refactor] Read the recurrent-state declaration before construction and unify V2 manager selection and construction

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22896
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `b4e1b6872a8d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 71 files, +2470/-1334, 6026 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3 (12 lines); hunks: -69,6 +69,7; -916,17 +917,22 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec, get_recurrent_kv_cache_manager_cls, touching `mamba_metadata_cls, of, get_recurrent_state_spec`.
- Code diff details:
  - `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3 (12 lines); hunks: -69,6 +69,7; -916,17 +917,22 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec, get_recurrent_kv_cache_manager_cls
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23630 - [None][test] Enable Pyrefly missing-attribute checks in tests

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23630
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling/test_modeling_minicpmv4_6.py`; associated commits `be0ef84367a5`
- Generated inventory (not a manual audit): GitHub files API, 479 files, +3945/-2004, 19216 patch lines available.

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

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23949
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py`; associated commits `1939e7a049bb`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +645/-82, 1098 patch lines available.

- `tensorrt_llm/_torch/models/modeling_minicpmv4_6.py` modified +3/-0 (3 lines); hunks: -71,6 +71,7; -917,6 +918,8 @@ def mamba_metadata_cls(self):; symbols: mamba_metadata_cls, of, get_recurrent_state_spec

```diff
diff -- tensorrt_llm/_torch/models/modeling_minicpmv4_6.py
@@ -71,6 +71,7 @@
+    resolve_text_recurrent_state_dtype,
@@ -917,6 +918,8 @@ def mamba_metadata_cls(self):
+    get_recurrent_state_dtype = staticmethod(resolve_text_recurrent_state_dtype)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
