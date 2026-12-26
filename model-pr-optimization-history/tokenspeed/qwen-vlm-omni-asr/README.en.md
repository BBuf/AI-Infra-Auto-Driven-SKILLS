# TokenSpeed Qwen VLM/Omni/ASR Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `python/tokenspeed/runtime/configs/qwen3_vision_config.py` | no retained PR matched this path |
| `python/tokenspeed/runtime/models/qwen3_vision.py` | [#4701](https://github.com/lightseekorg/tokenspeed/pull/4701) |

## PR Coverage Summary

- Git timeline checked through [eb8571a7da6a](https://github.com/lightseekorg/tokenspeed/commit/eb8571a7da6a5612c7503c629325c41357b965cc) on 2026-12-26
- Git-traced PRs: 1
- Extra PRs preserved from existing docs: 3
- Total PRs in this document: 4
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-07-12 | [#654](https://github.com/lightseekorg/tokenspeed/pull/654) | merged | feat(multimodal): support ASR and Omni thinker | `python/tokenspeed/runtime/models/qwen3_audio.py`, `python/tokenspeed/runtime/models/qwen3_omni.py`, `test/runtime/models/test_qwen3_omni.py` |
| 2026-10-12 | [#2233](https://github.com/lightseekorg/tokenspeed/pull/2233) | merged | fix(qwen3_omni, qwen3_5): start Qwen3-Omni and add deepstack to the residual | `test/runtime/models/test_qwen3_omni.py`, `python/tokenspeed/runtime/models/qwen3_omni.py` |
| 2026-11-08 | [#3175](https://github.com/lightseekorg/tokenspeed/pull/3175) | merged | refactor(models): load Qwen3-Omni through the shared causal-LM loader | `test/runtime/models/test_qwen3_omni_loader.py`, `python/tokenspeed/runtime/models/qwen3_omni.py` |
| 2026-12-15 | [#4701](https://github.com/lightseekorg/tokenspeed/pull/4701) | merged | refactor(models): share the Qwen3-VL vision encoder glue between Qwen3.5 and Qwen3-Omni | `python/tokenspeed/runtime/models/qwen3_vision.py` |

## Per-PR Diff Audit Cards

### PR #654 - feat(multimodal): support ASR and Omni thinker

- Link: https://github.com/lightseekorg/tokenspeed/pull/654
- Status/date: merged / 2026-07-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/configs/qwen3_asr_config.py`, `python/tokenspeed/runtime/models/qwen3_asr.py`, `python/tokenspeed/runtime/models/qwen3_audio.py`, `python/tokenspeed/runtime/models/qwen3_omni.py`, `test/runtime/models/test_qwen3_audio.py` and 6 files; associated commits `5faf5725254f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +2505/-46, 2838 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/tokenspeed/runtime/models/qwen3_audio.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: _cnn_output_lengths, qwen3_audio_output_lengths, _one_item_feature_length, pack_qwen3_audio_features, touching `_cnn_output_lengths, qwen3_audio_output_lengths, _one_item_feature_length`; `python/tokenspeed/runtime/models/qwen3_omni.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: _get_thinker_config, _shared_vision_config, Qwen3OmniMoeTextModel, forward, touching `_get_thinker_config, _shared_vision_config, Qwen3OmniMoeTextModel`; `test/runtime/models/test_qwen3_omni.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: _omni_config, TestQwen3OmniConfig, test_architecture_flags_cover_asr_and_omni, test_model_config_unwraps_omni_thinker_text, touching `_omni_config, TestQwen3OmniConfig, test_architecture_flags_cover_asr_and_omni`; `test/runtime/models/test_qwen3_audio.py` added +287/-0 (287 lines); hunks: -0,0 +1,287; symbols: _upstream_output_lengths, _audio_item, _tiny_config, _tiny_asr_config, touching `_upstream_output_lengths, _audio_item, _tiny_config`.
- Code diff details:
  - `python/tokenspeed/runtime/models/qwen3_audio.py` added +559/-0 (559 lines); hunks: -0,0 +1,559; symbols: _cnn_output_lengths, qwen3_audio_output_lengths, _one_item_feature_length, pack_qwen3_audio_features
  - `python/tokenspeed/runtime/models/qwen3_omni.py` added +485/-0 (485 lines); hunks: -0,0 +1,485; symbols: _get_thinker_config, _shared_vision_config, Qwen3OmniMoeTextModel, forward
  - `test/runtime/models/test_qwen3_omni.py` added +414/-0 (414 lines); hunks: -0,0 +1,414; symbols: _omni_config, TestQwen3OmniConfig, test_architecture_flags_cover_asr_and_omni, test_model_config_unwraps_omni_thinker_text
  - `test/runtime/models/test_qwen3_audio.py` added +287/-0 (287 lines); hunks: -0,0 +1,287; symbols: _upstream_output_lengths, _audio_item, _tiny_config, _tiny_asr_config
  - `python/tokenspeed/runtime/models/qwen3_asr.py` added +274/-0 (274 lines); hunks: -0,0 +1,274; symbols: Qwen3ASRForConditionalGeneration, __init__, get_audio_feature, pad_input_ids
- Key code excerpts:

```diff
diff -- python/tokenspeed/runtime/models/qwen3_audio.py
@@ -0,0 +1,559 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/qwen3_omni.py
@@ -0,0 +1,485 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- test/runtime/models/test_qwen3_omni.py
@@ -0,0 +1,414 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/tokenspeed/runtime/models/qwen3_audio.py` added +559/-0; `python/tokenspeed/runtime/models/qwen3_omni.py` added +485/-0; `python/tokenspeed/runtime/models/qwen3_asr.py` added +274/-0; `python/tokenspeed/runtime/configs/qwen3_asr_config.py` added +204/-0
  - tests: `test/runtime/models/test_qwen3_omni.py` added +414/-0; `test/runtime/models/test_qwen3_audio.py` added +287/-0
- Risk and verification: The diff ships test coverage in `test/runtime/models/test_qwen3_audio.py`, `test/runtime/models/test_qwen3_omni.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #2233 - fix(qwen3_omni, qwen3_5): start Qwen3-Omni and add deepstack to the residual

- Link: https://github.com/lightseekorg/tokenspeed/pull/2233
- Status/date: merged / 2026-10-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3_omni.py`, `test/runtime/models/test_qwen3_omni.py`; associated commits `86a23fae77a8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +156/-6, 215 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_qwen3_omni.py` modified +26/-2 (28 lines); hunks: -14,6 +14,7; -271,7 +272,7 @@ def test_rejects_placeholder_grid_mismatch(self):; symbols: test_rejects_placeholder_grid_mismatch, _FakeCommManager, final_norm, _IdentityDecoderLayer, touching `test_rejects_placeholder_grid_mismatch, _FakeCommManager, final_norm`; `python/tokenspeed/runtime/models/qwen3_omni.py` modified +23/-2 (25 lines); hunks: -70,6 +70,24 @@ def _get_thinker_config(config):; -133,8 +151,10 @@ def forward(; symbols: _get_thinker_config, _ensure_layer_types, _shared_vision_config, forward, touching `_get_thinker_config, _ensure_layer_types, _shared_vision_config`.
- Code diff details:
  - `test/runtime/models/test_qwen3_omni.py` modified +26/-2 (28 lines); hunks: -14,6 +14,7; -271,7 +272,7 @@ def test_rejects_placeholder_grid_mismatch(self):; symbols: test_rejects_placeholder_grid_mismatch, _FakeCommManager, final_norm, _IdentityDecoderLayer
  - `python/tokenspeed/runtime/models/qwen3_omni.py` modified +23/-2 (25 lines); hunks: -70,6 +70,24 @@ def _get_thinker_config(config):; -133,8 +151,10 @@ def forward(; symbols: _get_thinker_config, _ensure_layer_types, _shared_vision_config, forward
- Key code excerpts:

```diff
diff -- test/runtime/models/test_qwen3_omni.py
@@ -14,6 +14,7 @@
+    _ensure_layer_types,
@@ -271,7 +272,7 @@ def test_rejects_placeholder_grid_mismatch(self):
-        return hidden_states, None
+        return hidden_states + residual, None
@@ -287,10 +288,33 @@ def forward(
-        return hidden_states, residual
diff -- python/tokenspeed/runtime/models/qwen3_omni.py
@@ -70,6 +70,24 @@ def _get_thinker_config(config):
+def _ensure_layer_types(text_config) -> None:
+    """Give the thinker text config the ``layer_types`` the Qwen3 attention reads.
+    ``Qwen3OmniMoeTextConfig`` declares none; derive them as ``Qwen3Config``
+    does, with sliding attention only where ``use_sliding_window`` enables it.
+    """
+    if getattr(text_config, "layer_types", None) is not None:
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_qwen3_omni.py` modified +26/-2
  - runtime: `python/tokenspeed/runtime/models/qwen3_omni.py` modified +23/-2
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_qwen3_omni.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #3175 - refactor(models): load Qwen3-Omni through the shared causal-LM loader

- Link: https://github.com/lightseekorg/tokenspeed/pull/3175
- Status/date: merged / 2026-11-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3_omni.py`, `test/runtime/models/test_qwen3_omni_loader.py`; associated commits `7c9d0a0e7588`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +209/-112, 367 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/runtime/models/test_qwen3_omni_loader.py` added +188/-0 (188 lines); hunks: -0,0 +1,188; symbols: _shard_loader, _expert_loader, _linear, _attention, touching `_shard_loader, _expert_loader, _linear`; `python/tokenspeed/runtime/models/qwen3_omni.py` modified +15/-107 (122 lines); hunks: -28,21 +28,16; -60,8 +55,6; symbols: _get_thinker_config, _map_visual_weight, load_weights, _rename_checkpoint_weights, touching `_get_thinker_config, _map_visual_weight, load_weights`.
- Code diff details:
  - `test/runtime/models/test_qwen3_omni_loader.py` added +188/-0 (188 lines); hunks: -0,0 +1,188; symbols: _shard_loader, _expert_loader, _linear, _attention
  - `python/tokenspeed/runtime/models/qwen3_omni.py` modified +15/-107 (122 lines); hunks: -28,21 +28,16; -60,8 +55,6; symbols: _get_thinker_config, _map_visual_weight, load_weights, _rename_checkpoint_weights
- Key code excerpts:

```diff
diff -- test/runtime/models/test_qwen3_omni_loader.py
@@ -0,0 +1,188 @@
+# Copyright (c) 2026 LightSeek Foundation
+#
+# Permission is hereby granted, free of charge, to any person obtaining a copy
+# of this software and associated documentation files (the "Software"), to deal
+# in the Software without restriction, including without limitation the rights
+# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
diff -- python/tokenspeed/runtime/models/qwen3_omni.py
@@ -28,21 +28,16 @@
-import logging
-from collections.abc import Iterable
+from collections.abc import Iterable, Iterator
+from typing import Any
-from tokenspeed.runtime.layers.moe import (
-    ExpertCheckpointSchema,
```

- Extracted files (not manually reviewed):
  - tests: `test/runtime/models/test_qwen3_omni_loader.py` added +188/-0
  - runtime: `python/tokenspeed/runtime/models/qwen3_omni.py` modified +15/-107
- Risk and verification: The selected diff files include tests in `test/runtime/models/test_qwen3_omni_loader.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #4701 - refactor(models): share the Qwen3-VL vision encoder glue between Qwen3.5 and Qwen3-Omni

- Link: https://github.com/lightseekorg/tokenspeed/pull/4701
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/tokenspeed/runtime/models/qwen3_vision.py`; associated commits `ec79688ef57c`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +135/-214, 453 patch lines available.

- `python/tokenspeed/runtime/models/qwen3_vision.py` modified +85/-1 (86 lines); hunks: -18,7 +18,7; -45,8 +45,13; symbols: forward_blocks, pre_encode, post_encode, encode

```diff
diff -- python/tokenspeed/runtime/models/qwen3_vision.py
@@ -18,7 +18,7 @@
-"""Qwen3 visual tower base reused by the Qwen3.5 target models."""
+"""Qwen3 visual tower and its encode path, shared by Qwen3.5 and Qwen3-Omni."""
@@ -45,8 +45,13 @@
+from tokenspeed.runtime.multimodal.encoder_cudagraph import (
+    EncoderForwardStepRunner,
+    VisionEncoderCudaGraphAdapter,
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
