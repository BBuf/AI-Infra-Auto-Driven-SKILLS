# SGLang PaddleOCR-VL Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` | [#35318](https://github.com/sgl-project/sglang/pull/35318), [#35458](https://github.com/sgl-project/sglang/pull/35458), [#35920](https://github.com/sgl-project/sglang/pull/35920), [#47196](https://github.com/sgl-project/sglang/pull/47196), [#50803](https://github.com/sgl-project/sglang/pull/50803), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#54831](https://github.com/sgl-project/sglang/pull/54831), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58324](https://github.com/sgl-project/sglang/pull/58324), [#59225](https://github.com/sgl-project/sglang/pull/59225) |
| `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` | [#35318](https://github.com/sgl-project/sglang/pull/35318), [#50803](https://github.com/sgl-project/sglang/pull/50803), [#58324](https://github.com/sgl-project/sglang/pull/58324) |
| `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#50803](https://github.com/sgl-project/sglang/pull/50803) |
| `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#50803](https://github.com/sgl-project/sglang/pull/50803) |
| `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` | [#50106](https://github.com/sgl-project/sglang/pull/50106), [#50803](https://github.com/sgl-project/sglang/pull/50803) |
| `python/sglang/srt/models/paddleocr_vl.py` | [#12953](https://github.com/sgl-project/sglang/pull/12953), [#15434](https://github.com/sgl-project/sglang/pull/15434), [#20282](https://github.com/sgl-project/sglang/pull/20282), [#24013](https://github.com/sgl-project/sglang/pull/24013), [#34304](https://github.com/sgl-project/sglang/pull/34304), [#35318](https://github.com/sgl-project/sglang/pull/35318), [#37210](https://github.com/sgl-project/sglang/pull/37210), [#40357](https://github.com/sgl-project/sglang/pull/40357), [#44845](https://github.com/sgl-project/sglang/pull/44845), [#47731](https://github.com/sgl-project/sglang/pull/47731), [#48087](https://github.com/sgl-project/sglang/pull/48087), [#48781](https://github.com/sgl-project/sglang/pull/48781), ... (13 total) |
| `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` | [#12953](https://github.com/sgl-project/sglang/pull/12953), [#35318](https://github.com/sgl-project/sglang/pull/35318), [#61137](https://github.com/sgl-project/sglang/pull/61137) |
| `test/registered/unit/models/test_paddleocr_vl_vision.py` | [#35318](https://github.com/sgl-project/sglang/pull/35318), [#38238](https://github.com/sgl-project/sglang/pull/38238), [#53957](https://github.com/sgl-project/sglang/pull/53957), [#53964](https://github.com/sgl-project/sglang/pull/53964) |
| `test/registered/vlm/test_paddleocr_vl_server.py` | [#35318](https://github.com/sgl-project/sglang/pull/35318), [#38238](https://github.com/sgl-project/sglang/pull/38238), [#46481](https://github.com/sgl-project/sglang/pull/46481), [#48053](https://github.com/sgl-project/sglang/pull/48053), [#53957](https://github.com/sgl-project/sglang/pull/53957) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 29
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 29
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-12-09 | [#12953](https://github.com/sgl-project/sglang/pull/12953) | merged | [Model] Add PaddleOCR-VL Model Support | `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` |
| 2026-01-04 | [#15434](https://github.com/sgl-project/sglang/pull/15434) | merged | Convert cu_seqlens to CPU for npu_flash_attention_unpad operator | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-03-15 | [#20282](https://github.com/sgl-project/sglang/pull/20282) | merged | Add Conv2dLayer/Conv3dLayer to fix PyTorch 2.9.1 CuDNN Conv3d bug | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-07-18 | [#24013](https://github.com/sgl-project/sglang/pull/24013) | merged | [VLM] Batch cross-request ViT encoding and reuse attention metadata | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-08-14 | [#34304](https://github.com/sgl-project/sglang/pull/34304) | merged | Remove the torchao integration (--torchao-config) | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-08-19 | [#35318](https://github.com/sgl-project/sglang/pull/35318) | merged | [Perf] PaddleOCR-VL: overlap page preprocessing, pack the ViT, enable prefill CUDA graph | `python/sglang/srt/models/paddleocr_vl.py`, `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`, `test/registered/unit/models/test_paddleocr_vl_vision.py` |
| 2026-08-19 | [#35458](https://github.com/sgl-project/sglang/pull/35458) | merged | [Docs] PaddleOCR-VL: say which stage of the pipeline this serves, show real output | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-08-21 | [#35920](https://github.com/sgl-project/sglang/pull/35920) | merged | [Docs] Add --prerelease=allow to cookbook uv install commands | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-09-07 | [#38238](https://github.com/sgl-project/sglang/pull/38238) | merged | chore: update CI test est_time values | `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py` |
| 2026-09-22 | [#40357](https://github.com/sgl-project/sglang/pull/40357) | merged | [MM] Keep scheduler padding in packed token arrays | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-10-17 | [#44845](https://github.com/sgl-project/sglang/pull/44845) | merged | [Refactor] multimodal: Replace padding strategies with helpers | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-10-26 | [#46481](https://github.com/sgl-project/sglang/pull/46481) | merged | [Chore] ci: Update test est_time values | `test/registered/vlm/test_paddleocr_vl_server.py` |
| 2026-11-01 | [#47196](https://github.com/sgl-project/sglang/pull/47196) | merged | [Feat] unlimited-ocr-v2: Add Unlimited-OCR v2 model support | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`, `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` |
| 2026-11-02 | [#47731](https://github.com/sgl-project/sglang/pull/47731) | merged | [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-11-03 | [#48087](https://github.com/sgl-project/sglang/pull/48087) | merged | [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-11-05 | [#48053](https://github.com/sgl-project/sglang/pull/48053) | merged | [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small | `test/registered/vlm/test_paddleocr_vl_server.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-11-19 | [#50106](https://github.com/sgl-project/sglang/pull/50106) | merged | [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page | `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` |
| 2026-11-23 | [#50803](https://github.com/sgl-project/sglang/pull/50803) | merged | [Refactor] srt: Fix silent failures and prune dead code in the runtime core (1/4) | `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` |
| 2026-11-30 | [#53964](https://github.com/sgl-project/sglang/pull/53964) | merged | [Test] unit: Trim the per-commit CPU unit suite to high-signal tests | `test/registered/unit/models/test_paddleocr_vl_vision.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-12-05 | [#53957](https://github.com/sgl-project/sglang/pull/53957) | merged | [Chore] ci: Update test est_time values | `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py` |
| 2026-12-13 | [#54831](https://github.com/sgl-project/sglang/pull/54831) | merged | [Doc] cookbook: Reorganize sidebar and add interactive model directory | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-12-18 | [#59225](https://github.com/sgl-project/sglang/pull/59225) | merged | [Doc] docs: Polish site-wide layout, accessibility, icons, and configs | `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` |
| 2026-12-19 | [#58324](https://github.com/sgl-project/sglang/pull/58324) | merged | [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos | `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`, `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`, `python/sglang/srt/mem_cache/storage/flexkv/README.md` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/paddleocr_vl.py` |
| 2026-12-25 | [#61137](https://github.com/sgl-project/sglang/pull/61137) | merged | [Perf] multimodal/cache: Pack lossless uint8 single-frame image patches for Qwen-VL | `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` |

## Per-PR Diff Audit Cards

### PR #12953 - [Model] Add PaddleOCR-VL Model Support

- Link: https://github.com/sgl-project/sglang/pull/12953
- Status/date: merged / 2025-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py`; associated commits `9496f12d000b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +806/-6, 875 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` added +727/-0 (727 lines); hunks: -0,0 +1,727; symbols: Projector, __init__, forward, SiglipVisionEmbeddings, touching `Projector, __init__, forward`; `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` added +30/-0 (30 lines); hunks: -0,0 +1,30; symbols: PaddleOCRVLImageProcessor, __init__, touching `PaddleOCRVLImageProcessor, __init__`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` added +727/-0 (727 lines); hunks: -0,0 +1,727; symbols: Projector, __init__, forward, SiglipVisionEmbeddings
  - `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` added +30/-0 (30 lines); hunks: -0,0 +1,30; symbols: PaddleOCRVLImageProcessor, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -0,0 +1,727 @@
+# Reference: ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:latest
+# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- python/sglang/srt/multimodal/processors/paddleocr_vlm.py
@@ -0,0 +1,30 @@
+# Reference: ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:latest
+# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` added +727/-0; `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` added +30/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15434 - Convert cu_seqlens to CPU for npu_flash_attention_unpad operator

- Link: https://github.com/sgl-project/sglang/pull/15434
- Status/date: merged / 2026-01-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `25fa2ac2904f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +36/-13, 169 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +4/-2 (6 lines); hunks: -36,7 +36,7; -442,7 +442,9 @@ def forward(; symbols: Projector, forward, touching `Projector, forward`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +4/-2 (6 lines); hunks: -36,7 +36,7; -442,7 +442,9 @@ def forward(; symbols: Projector, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -36,7 +36,7 @@
-from sglang.srt.utils import add_prefix
+from sglang.srt.utils import add_prefix, is_npu
@@ -442,7 +442,9 @@ def forward(
+        # cu_seqlens must be on cpu because of npu_flash_attention_unpad operator restriction
+        if is_npu() and isinstance(cu_seqlens, torch.Tensor):
+            cu_seqlens = cu_seqlens.to("cpu")
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20282 - Add Conv2dLayer/Conv3dLayer to fix PyTorch 2.9.1 CuDNN Conv3d bug

- Link: https://github.com/sgl-project/sglang/pull/20282
- Status/date: merged / 2026-03-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `1c456a0af540`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +704/-90, 1053 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -26,6 +26,7; -113,7 +114,7 @@ def __init__(self, config):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -26,6 +26,7; -113,7 +114,7 @@ def __init__(self, config):; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -26,6 +26,7 @@
+from sglang.srt.layers.conv import Conv2dLayer
@@ -113,7 +114,7 @@ def __init__(self, config):
-        self.patch_embedding = nn.Conv2d(
+        self.patch_embedding = Conv2dLayer(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24013 - [VLM] Batch cross-request ViT encoding and reuse attention metadata

- Link: https://github.com/sgl-project/sglang/pull/24013
- Status/date: merged / 2026-07-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `9306278fbc98`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 22 files, +686/-213, 1961 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +11/-1 (12 lines); hunks: -25,7 +25,11; -345,6 +349,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +11/-1 (12 lines); hunks: -25,7 +25,11; -345,6 +349,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -25,7 +25,11 @@
-from sglang.srt.layers.attention.vision import VisionAttention
+from sglang.srt.layers.attention.vision import (
+    VisionAttention,
+    VisionAttentionMetadata,
+    prepare_vision_attention_metadata,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +11/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34304 - Remove the torchao integration (--torchao-config)

- Link: https://github.com/sgl-project/sglang/pull/34304
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `5e65dd01a7d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 23 files, +6/-309, 524 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -290,7 +290,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -290,7 +290,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -290,7 +290,7 @@ def __init__(
-        if quant_config and quant_config.get_name() in ["bitsandbytes", "torchao"]:
+        if quant_config and quant_config.get_name() == "bitsandbytes":
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35318 - [Perf] PaddleOCR-VL: overlap page preprocessing, pack the ViT, enable prefill CUDA graph

- Link: https://github.com/sgl-project/sglang/pull/35318
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`, `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`, `python/sglang/srt/models/paddleocr_vl.py`, `python/sglang/srt/multimodal/processors/paddleocr_vlm.py`, `test/registered/unit/models/test_paddleocr_vl_vision.py` and 6 files; associated commits `77fc5c128e17`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1280/-267, 1781 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +229/-265 (494 lines); hunks: -13,14 +13,22; -43,8 +51,80; symbols: build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector, __init__, touching `build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector`; `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` added +295/-0 (295 lines); hunks: -0,0 +1,295; `test/registered/unit/models/test_paddleocr_vl_vision.py` added +268/-0 (268 lines); hunks: -0,0 +1,268; symbols: _VisionConfig, _TextConfig, _grid_offsets, _packed_features, touching `_VisionConfig, _TextConfig, _grid_offsets`; `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0 (15 lines); hunks: -20,6 +20,21; symbols: PaddleOCRVLImageProcessor, __init__, touching `PaddleOCRVLImageProcessor, __init__`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +229/-265 (494 lines); hunks: -13,14 +13,22; -43,8 +51,80; symbols: build_packed_2d_position_ids, merge_patch_neighbourhoods, Projector, __init__
  - `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` added +295/-0 (295 lines); hunks: -0,0 +1,295
  - `test/registered/unit/models/test_paddleocr_vl_vision.py` added +268/-0 (268 lines); hunks: -0,0 +1,268; symbols: _VisionConfig, _TextConfig, _grid_offsets, _packed_features
  - `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0 (15 lines); hunks: -20,6 +20,21; symbols: PaddleOCRVLImageProcessor, __init__
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` added +275/-0 (275 lines); hunks: -0,0 +1,275; symbols: render, parse
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -13,14 +13,22 @@
+"""PaddleOCR-VL: a NaViT-style SigLIP vision encoder on an ERNIE-4.5 backbone.
+The vision tower runs on a *packed* layout: every image of a (possibly
+cross-request) batch is concatenated into one ``[total_patches, dim]`` tensor and
+the per-image boundaries live on the host as ``grid_thws`` plus ``cu_seqlens``.
+Keeping the boundaries host-side is what lets the whole ViT forward run without a
+single device-to-host synchronization, and it lets the shape-independent
diff -- docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx
@@ -0,0 +1,295 @@
+// PaddleOCR-VL cookbook config. Consumed by _deployment.jsx + _playground.jsx.
+//
+// All three releases (0.9B / 1.5 / 1.6) ship an identical `config.json` — same
+// PaddleOCRVLForConditionalGeneration architecture, same SigLIP tower and
+// ERNIE-4.5-0.3B backbone — so one recipe serves every variant and only the HF
+// slug changes.
diff -- test/registered/unit/models/test_paddleocr_vl_vision.py
@@ -0,0 +1,268 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +229/-265; `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +15/-0
  - docs: `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` added +295/-0; `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` added +275/-0
  - tests: `test/registered/unit/models/test_paddleocr_vl_vision.py` added +268/-0; `test/registered/vlm/test_paddleocr_vl_server.py` added +117/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35458 - [Docs] PaddleOCR-VL: say which stage of the pipeline this serves, show real output

- Link: https://github.com/sgl-project/sglang/pull/35458
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `23f2320c95b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +47/-4, 86 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +47/-4 (51 lines); hunks: -57,7 +57,9 @@ import { Playground } from "/src/snippets/_playground.jsx";; -175,6 +177,17 @@ PaddleOCR-VL exposes its capabilities through a small set o....
- Code diff details:
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +47/-4 (51 lines); hunks: -57,7 +57,9 @@ import { Playground } from "/src/snippets/_playground.jsx";; -175,6 +177,17 @@ PaddleOCR-VL exposes its capabilities through a small set o...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -57,7 +57,9 @@ import { Playground } from "/src/snippets/_playground.jsx";
-**PaddleOCR-VL** is Baidu's compact document-parsing vision-language model: a NaViT-style dynamic-resolution SigLIP vision encoder feeding an **ERNIE-4.5-0.3B** language backbone,
+**PaddleOCR-VL** is Baidu's compact document-parsing vision-language model: a NaViT-style dynamic-resolution SigLIP vision encoder feeding an **ERNIE-4.5-0.3B** language backbone,
+SGLang serves **this model**, which is the recognition stage of PaddleOCR's document-parsing pipeline — not the pipeline itself. Layout and region detection, cropping, reading ord
@@ -175,6 +177,17 @@ PaddleOCR-VL exposes its capabilities through a small set of fixed prompts. Send
+Structured tasks answer in the model's own markup, not HTML: `Table Recognition:` returns OTSL-style cell tokens (`<fcel>` per cell, `<nl>` per row), so a caller that wants HTML o
+<Accordion title="Table Recognition Output">
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +47/-4
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35920 - [Docs] Add --prerelease=allow to cookbook uv install commands

- Link: https://github.com/sgl-project/sglang/pull/35920
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `fe8f9d7457c5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +36/-32, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa....
- Code diff details:
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1 (2 lines); hunks: -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLa...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -19,7 +19,7 @@ For all methods and hardware platforms, see the [official SGLang installation gu
-uv pip install sglang
+uv pip install --prerelease=allow sglang
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- Link: https://github.com/sgl-project/sglang/pull/37210
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `28262c20df6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1411 files, +7767/-8177, 38144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +0/-7 (7 lines); hunks: -172,7 +172,6 @@ def forward(; -298,7 +297,6 @@ def forward(; symbols: forward, SiglipVisionEmbeddings, __init__, SigLIPRotaryEmbedding, touching `forward, SiglipVisionEmbeddings, __init__`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +0/-7 (7 lines); hunks: -172,7 +172,6 @@ def forward(; -298,7 +297,6 @@ def forward(; symbols: forward, SiglipVisionEmbeddings, __init__, SigLIPRotaryEmbedding
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -172,7 +172,6 @@ def forward(
@@ -298,7 +297,6 @@ def forward(
@@ -322,7 +320,6 @@ def forward(self, seqlen: int) -> torch.Tensor:
@@ -360,7 +357,6 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
@@ -418,7 +414,6 @@ def forward(
@@ -481,7 +476,6 @@ def forward(
@@ -574,7 +568,6 @@ def forward(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +0/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38238 - chore: update CI test est_time values

- Link: https://github.com/sgl-project/sglang/pull/38238
- Status/date: merged / 2026-09-07
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py`; associated commits `6252993afe07`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1016 files, +1051/-1051, 9214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer, touching `TestPaddleOCRVLServer`.
- Code diff details:
  - `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
  - `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_paddleocr_vl_vision.py
@@ -18,7 +18,7 @@
-register_cpu_ci(est_time=20, suite="base-a-test-cpu")
+register_cpu_ci(est_time=12, suite="base-a-test-cpu")
diff -- test/registered/vlm/test_paddleocr_vl_server.py
@@ -18,7 +18,7 @@
-register_cuda_ci(est_time=240, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=63, stage="base-b", runner_config="1-gpu-large")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1; `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40357 - [MM] Keep scheduler padding in packed token arrays

- Link: https://github.com/sgl-project/sglang/pull/40357
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `b77833c50462`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 64 files, +376/-110, 1458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -584,7 +585,7 @@ def __init__(self, *, config, quant_config=None, prefix: str...; symbols: __init__, pad_input_ids, touching `__init__, pad_input_ids`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -24,6 +24,7; -584,7 +585,7 @@ def __init__(self, *, config, quant_config=None, prefix: str...; symbols: __init__, pad_input_ids
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -24,6 +24,7 @@
+from array import array
@@ -584,7 +585,7 @@ def __init__(self, *, config, quant_config=None, prefix: str = ""):
-    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
+    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44845 - [Refactor] multimodal: Replace padding strategies with helpers

- Link: https://github.com/sgl-project/sglang/pull/44845
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `e01dfd3cbc53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 60 files, +424/-280, 1714 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -43,8 +43,8; -586,8 +586,7 @@ def __init__(self, *, config, quant_config=None, prefix: str...; symbols: __init__, pad_input_ids, get_input_embeddings, touching `__init__, pad_input_ids, get_input_embeddings`.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -43,8 +43,8; -586,8 +586,7 @@ def __init__(self, *, config, quant_config=None, prefix: str...; symbols: __init__, pad_input_ids, get_input_embeddings
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -43,8 +43,8 @@
-    MultiModalityDataPaddingPatternMultimodalTokens,
+    pad_mm_tokens,
@@ -586,8 +586,7 @@ def __init__(self, *, config, quant_config=None, prefix: str = ""):
-        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
-        return pattern.pad_input_tokens(input_ids, mm_inputs)
+        return pad_mm_tokens(input_ids, mm_inputs)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46481 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/46481
- Status/date: merged / 2026-10-26
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/vlm/test_paddleocr_vl_server.py`; associated commits `fb40bdcff3b5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1142 files, +1170/-1170, 10330 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer, touching `TestPaddleOCRVLServer`.
- Code diff details:
  - `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer
- Key code excerpts:

```diff
diff -- test/registered/vlm/test_paddleocr_vl_server.py
@@ -18,7 +18,7 @@
-register_cuda_ci(est_time=63, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=68, stage="base-b", runner_config="1-gpu-large")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/vlm/test_paddleocr_vl_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47196 - [Feat] unlimited-ocr-v2: Add Unlimited-OCR v2 model support

- Link: https://github.com/sgl-project/sglang/pull/47196
- Status/date: merged / 2026-11-01
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `1457851e7ed5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 122 files, +20929/-200, 22966 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6; `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0 (1687 lines); hunks: -0,0 +1,1687; symbols: _uses_static_width, UnlimitedOCRV2Metadata, __init__, UnlimitedOCRV2AttnBackend, touching `_uses_static_width, UnlimitedOCRV2Metadata, __init__`; `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0 (1531 lines); hunks: -0,0 +1,1531; symbols: window_reused, is_image_token, PromptPages, parse_prompt, touching `window_reused, is_image_token, PromptPages`; `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0 (1221 lines); hunks: -0,0 +1,1221; symbols: _is_context_error_message, _is_doc_split_context_error, _PrefetchedStream, __init__, touching `_is_context_error_message, _is_doc_split_context_error, _PrefetchedStream`.
- Code diff details:
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +0/-1 (1 lines); hunks: -1,7 +1,6
  - `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0 (1687 lines); hunks: -0,0 +1,1687; symbols: _uses_static_width, UnlimitedOCRV2Metadata, __init__, UnlimitedOCRV2AttnBackend
  - `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0 (1531 lines); hunks: -0,0 +1,1531; symbols: window_reused, is_image_token, PromptPages, parse_prompt
  - `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0 (1221 lines); hunks: -0,0 +1,1221; symbols: _is_context_error_message, _is_doc_split_context_error, _PrefetchedStream, __init__
  - `python/sglang/srt/models/unlimited_ocr_v2.py` added +651/-0 (651 lines); hunks: -0,0 +1,651; symbols: UnlimitedOCRV2Attention, __init__, forward, UnlimitedOCRV2DecoderLayer
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -1,7 +1,6 @@
-tag: NEW
diff -- python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py
@@ -0,0 +1,1687 @@
+"""Unlimited-OCR v2 DASH block-sparse attention backend.
+Each sparse block maps to one KV page. Prompts require ``<PAGE>`` before every
+``<image>`` so Page2D coordinates match training. Prefix caching is unsupported
+because resumed requests skip page-state initialization.
+"""
+from __future__ import annotations
diff -- python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py
@@ -0,0 +1,1531 @@
+"""Copy-splice KV reuse between Unlimited-OCR document windows.
+A follow-up window copies the previous window's overlap-page KV and OCR text
+instead of recomputing them (approximate; validated by OCR accuracy). One
+``DocReuse`` holds a scheduler's state; each request carries its own on
+``Req.uocr_doc``.
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +0/-1
  - runtime: `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py` added +1687/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py` added +1531/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py` added +1221/-0; `python/sglang/srt/models/unlimited_ocr_v2.py` added +651/-0; `python/sglang/srt/models/unlimited_ocr_v2_support/crop_transfer.py` added +565/-0; `python/sglang/srt/layers/attention/unlimited_dash_ops/page2d_rope.py` added +374/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/unlimited_ocr_v2_backend.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/document_reuse.py`, `python/sglang/srt/models/unlimited_ocr_v2_support/chat.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47731 - [Perf] imports: Keep light modules off HF patches, model configs, and the scheduler

- Link: https://github.com/sgl-project/sglang/pull/47731
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `efdcb420c75e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 597 files, +1964/-2096, 9318 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -46,7 +46,8.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -46,7 +46,8
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -46,7 +46,8 @@
-from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem
+from sglang.srt.managers.schedule_batch import MultimodalInputs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48087 - [Perf] imports: Keep the detokenizer off TokenizerManager and the tokenizer off schedule_batch

- Link: https://github.com/sgl-project/sglang/pull/48087
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `751fa99d7e9e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 134 files, +646/-672, 2382 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -46,8 +46,7.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -46,8 +46,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -46,8 +46,7 @@
-from sglang.srt.managers.req_types import MultimodalDataItem
-from sglang.srt.managers.schedule_batch import MultimodalInputs
+from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48053 - [CI] runners: Move H100 tests with no H100-specific dependency to 1-gpu-small

- Link: https://github.com/sgl-project/sglang/pull/48053
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/vlm/test_paddleocr_vl_server.py`; associated commits `29e9bbfa856f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 368 files, +387/-379, 3363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer, touching `TestPaddleOCRVLServer`.
- Code diff details:
  - `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer
- Key code excerpts:

```diff
diff -- test/registered/vlm/test_paddleocr_vl_server.py
@@ -18,7 +18,7 @@
-register_cuda_ci(est_time=68, stage="base-b", runner_config="1-gpu-large")
+register_cuda_ci(est_time=68, stage="base-b", runner_config="1-gpu-small")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/vlm/test_paddleocr_vl_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -42,6 +42,7; -50,7 +51,7.
- Code diff details:
  - `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -42,6 +42,7; -50,7 +51,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -42,6 +42,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -50,7 +51,7 @@
-from sglang.srt.utils import add_prefix, is_npu
+from sglang.srt.utils import is_npu
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/paddleocr_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50106 - [Feat] cli: Export Cookbook commands for every config-driven LLM/VLM page

- Link: https://github.com/sgl-project/sglang/pull/50106
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json`; associated commits `b1970bc473cf`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 139 files, +1357/-137, 1738 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` added +5/-0 (5 lines); hunks: -0,0 +1,5; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` added +5/-0 (5 lines); hunks: -0,0 +1,5; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` added +5/-0 (5 lines); hunks: -0,0 +1,5.
- Code diff details:
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` added +5/-0 (5 lines); hunks: -0,0 +1,5
- Key code excerpts:

```diff
diff -- python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json
@@ -0,0 +1,5 @@
+[
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h100&variant=v15&quant=bf16&
+  {"hw":"h200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h200&variant=v15&quant=bf16&
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=b200&variant=v15&quant=bf16&
+]
diff -- python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json
@@ -0,0 +1,5 @@
+[
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h100&variant=v16&quant=bf16&
+  {"hw":"h200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h200&variant=v16&quant=bf16&
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=b200&variant=v16&quant=bf16&
+]
diff -- python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json
@@ -0,0 +1,5 @@
+[
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h100&variant=v09&quant=bf16&
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` added +5/-0; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` added +5/-0; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` added +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50803 - [Refactor] srt: Fix silent failures and prune dead code in the runtime core (1/4)

- Link: https://github.com/sgl-project/sglang/pull/50803
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`, `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json`; associated commits `6a4e10a0ee64`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 242 files, +2957/-2312, 9679 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` modified +0/-9 (9 lines); hunks: -115,7 +115,6 @@ export const config = {; -136,7 +135,6 @@ export const config = {; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5.
- Code diff details:
  - `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` modified +0/-9 (9 lines); hunks: -115,7 +115,6 @@ export const config = {; -136,7 +135,6 @@ export const config = {
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
  - `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` modified +3/-3 (6 lines); hunks: -1,5 +1,5
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1 (2 lines); hunks: -100,7 +100,7 @@ All three releases share an identical `config.json` (same `P...
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx
@@ -115,7 +115,6 @@ export const config = {
-        "--num-continuous-decode-steps 2",
@@ -136,7 +135,6 @@ export const config = {
-        "--num-continuous-decode-steps 2",
@@ -157,7 +155,6 @@ export const config = {
-        "--num-continuous-decode-steps 2",
@@ -179,7 +176,6 @@ export const config = {
diff -- python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json
@@ -1,5 +1,5 @@
-  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h100&variant=v15&quant=bf16&
-  {"hw":"h200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h200&variant=v15&quant=bf16&
-  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=b200&variant=v15&quant=bf16&
+  {"hw":"h100","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h100&variant=v15&quant=bf16&
+  {"hw":"h200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=h200&variant=v15&quant=bf16&
+  {"hw":"b200","mode":"balanced","verified":"unverified","gpus":1,"env":{},"url":"https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL#hw=b200&variant=v15&quant=bf16&
diff -- python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json
@@ -1,5 +1,5 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` modified +0/-9; `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1
  - runtime: `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json` modified +3/-3; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json` modified +3/-3; `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.5.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL-1.6.json`, `python/sglang/cli/_commands/PaddlePaddle--PaddleOCR-VL.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53964 - [Test] unit: Trim the per-commit CPU unit suite to high-signal tests

- Link: https://github.com/sgl-project/sglang/pull/53964
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_paddleocr_vl_vision.py`; associated commits `356e47594239`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 982 files, +475/-152267, 165295 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +0/-44 (44 lines); hunks: -204,39 +204,6 @@ def test_position_embedding_cache_matches_uncached_interpol...; -253,16 +220,5 @@ def test_packed_2d_position_ids_match_per_image_reference():; symbols: test_position_embedding_cache_matches_uncached_interpolation, test_position_embedding_cache_evicts_least_frequently_used, test_patch_embedding_takes_the_matmul_path, test_packed_2d_position_ids_match_per_image_reference, touching `test_position_embedding_cache_matches_uncached_interpolation, test_position_embedding_cache_evicts_least_frequently_used, test_patch_embedding_takes_the_matmul_path`.
- Code diff details:
  - `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +0/-44 (44 lines); hunks: -204,39 +204,6 @@ def test_position_embedding_cache_matches_uncached_interpol...; -253,16 +220,5 @@ def test_packed_2d_position_ids_match_per_image_reference():; symbols: test_position_embedding_cache_matches_uncached_interpolation, test_position_embedding_cache_evicts_least_frequently_used, test_patch_embedding_takes_the_matmul_path, test_packed_2d_position_ids_match_per_image_reference
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_paddleocr_vl_vision.py
@@ -204,39 +204,6 @@ def test_position_embedding_cache_matches_uncached_interpolation():
-def test_position_embedding_cache_evicts_least_frequently_used():
-    embeddings = _build_embeddings()
-    embeddings.fetch_position_embedding_lfu_cache(4, 4, max_cache=2)
-    embeddings.fetch_position_embedding_lfu_cache(4, 4, max_cache=2)
-    embeddings.fetch_position_embedding_lfu_cache(6, 6, max_cache=2)
-    embeddings.fetch_position_embedding_lfu_cache(8, 8, max_cache=2)
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +0/-44
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_paddleocr_vl_vision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- Link: https://github.com/sgl-project/sglang/pull/54271
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `ae39f65932c2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 210 files, +1404/-215, 3140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7.
- Code diff details:
  - `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-0 (1 lines); hunks: -1,6 +1,7
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -1,6 +1,7 @@
+modalities: [text]
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53957 - [Chore] ci: Update test est_time values

- Link: https://github.com/sgl-project/sglang/pull/53957
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py`; associated commits `22a8bda2c80b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1259 files, +1284/-1284, 11371 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer, touching `TestPaddleOCRVLServer`.
- Code diff details:
  - `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7
  - `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1 (2 lines); hunks: -18,7 +18,7; symbols: TestPaddleOCRVLServer
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_paddleocr_vl_vision.py
@@ -18,7 +18,7 @@
-register_cpu_ci(est_time=12, suite="base-a-test-cpu")
+register_cpu_ci(est_time=13, suite="base-a-test-cpu")
diff -- test/registered/vlm/test_paddleocr_vl_server.py
@@ -18,7 +18,7 @@
-register_cuda_ci(est_time=68, stage="base-b", runner_config="1-gpu-small")
+register_cuda_ci(est_time=70, stage="base-b", runner_config="1-gpu-small")
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_paddleocr_vl_vision.py` modified +1/-1; `test/registered/vlm/test_paddleocr_vl_server.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_paddleocr_vl_vision.py`, `test/registered/vlm/test_paddleocr_vl_server.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54831 - [Doc] cookbook: Reorganize sidebar and add interactive model directory

- Link: https://github.com/sgl-project/sglang/pull/54831
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `4629df29925d`
- Generated inventory (not a manual audit): GitHub files API, 128 files, +1671/-381, 2898 patch lines available.

- `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +2/-0 (2 lines); hunks: -2,6 +2,8

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -2,6 +2,8 @@
+use_cases: [ocr]
+capabilities: [vlm, mllm, text-recognition, document-parsing]
```

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- Link: https://github.com/sgl-project/sglang/pull/57938
- Status/date: merged / 2026-12-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `3babbdb3af84`
- Generated inventory (not a manual audit): GitHub files API, 198 files, +956/-577, 3352 patch lines available.

- `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +2/-0 (2 lines); hunks: -6,6 +6,8 @@ use_cases: [ocr]

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -6,6 +6,8 @@ use_cases: [ocr]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=vlm">VLM</a><a href="/cookbook/browse/by-m
```

### PR #59225 - [Doc] docs: Polish site-wide layout, accessibility, icons, and configs

- Link: https://github.com/sgl-project/sglang/pull/59225
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`; associated commits `5c9fe937312f`
- Generated inventory (not a manual audit): GitHub files API, 129 files, +2562/-1586, 8848 patch lines available.

- `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1 (2 lines); hunks: -124,7 +124,7 @@ One 1080p page (~2700 image tokens) in, 128 tokens out, pref...

```diff
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -124,7 +124,7 @@ One 1080p page (~2700 image tokens) in, 128 tokens out, prefix cache disabled, m
-      <td style={{padding: "9px 12px"}}>With <code>--trust-remote-code</code> (remote image processor)</td>
+      <td style={{padding: "9px 12px"}}>With <code>{"--trust-remote-code"}</code> (remote image processor)</td>
```

### PR #58324 - [Doc] docker: Point docs at the per-family lmsysorg Docker Hub repos

- Link: https://github.com/sgl-project/sglang/pull/58324
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx`, `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx`; associated commits `7ee124b5277c`
- Generated inventory (not a manual audit): GitHub files API, 57 files, +158/-136, 846 patch lines available.

- `docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx` modified +3/-3 (6 lines); hunks: -82,9 +82,9 @@ export const config = {
- `docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx` modified +1/-1 (2 lines); hunks: -33,7 +33,7 @@ Then run the **Python** output of the command panel below in t...
- `python/sglang/srt/mem_cache/storage/flexkv/README.md` modified +3/-3 (6 lines); hunks: -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.; -32,7 +32,7 @@ docker run -d --name flexkv-sglang \

```diff
diff -- docs/src/snippets/configs/PaddlePaddle/paddleocr-vl.jsx
@@ -82,9 +82,9 @@ export const config = {
-    h100: "lmsysorg/sglang:dev",
-    h200: "lmsysorg/sglang:dev",
-    b200: "lmsysorg/sglang:dev",
+    h100: "lmsysorg/sglang-nightly:dev",
+    h200: "lmsysorg/sglang-nightly:dev",
+    b200: "lmsysorg/sglang-nightly:dev",
diff -- docs/cookbook/autoregressive/Baidu/PaddleOCR-VL.mdx
@@ -33,7 +33,7 @@ Then run the **Python** output of the command panel below in that environment.
-docker pull lmsysorg/sglang:dev
+docker pull lmsysorg/sglang-nightly:dev
diff -- python/sglang/srt/mem_cache/storage/flexkv/README.md
@@ -16,7 +16,7 @@ exercised. Adjust paths / model / GPU as needed.
-* `lmsysorg/sglang:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
+* `lmsysorg/sglang-nightly:dev` (or any sglang container with CUDA 12.x + torch 2.10+).
@@ -32,7 +32,7 @@ docker run -d --name flexkv-sglang \
-  lmsysorg/sglang:dev sleep infinity
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/paddleocr_vl.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `python/sglang/srt/models/paddleocr_vl.py` modified +2/-8 (10 lines); hunks: -49,6 +49,7; -656,14 +657,7 @@ def forward(; symbols: forward, load_weights

```diff
diff -- python/sglang/srt/models/paddleocr_vl.py
@@ -49,6 +49,7 @@
+from sglang.srt.model_loader.auto_loader import LLAMA_STACKED_MAPPING
@@ -656,14 +657,7 @@ def forward(
-        stacked_params_mapping = [
-            # (param_name, weight_name, shard_id)
-            (".qkv_proj", ".q_proj", "q"),
-            (".qkv_proj", ".k_proj", "k"),
```

### PR #61137 - [Perf] multimodal/cache: Pack lossless uint8 single-frame image patches for Qwen-VL

- Link: https://github.com/sgl-project/sglang/pull/61137
- Status/date: merged / 2026-12-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/paddleocr_vlm.py`; associated commits `afcbc97df1a4`
- Generated inventory (not a manual audit): GitHub files API, 15 files, +2415/-74, 2759 patch lines available.

- `python/sglang/srt/multimodal/processors/paddleocr_vlm.py` modified +1/-0 (1 lines); hunks: -19,6 +19,7; symbols: PaddleOCRVLImageProcessor

```diff
diff -- python/sglang/srt/multimodal/processors/paddleocr_vlm.py
@@ -19,6 +19,7 @@
+    supports_packed_image_artifacts = False
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
