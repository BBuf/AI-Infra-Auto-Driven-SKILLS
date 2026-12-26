# vLLM PaddleOCR-VL Model PR Optimization History

## 2026-12-26 · Why PaddleOCR-VL captured 168 tokens for a budget of 160

[PR #77158](https://github.com/vllm-project/vllm/pull/77158) merged on 2026-12-24 at 08:02:33 UTC.
Reviewed all 15 diff lines at `b279cf7c8569d3ac85256a5d38aac2dae352a472`. Only [vllm/model_executor/models/paddleocr_vl.py](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L1263-L1299) changed (+2/−2).

The [graph manager](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/v1/worker/encoder_cudagraph.py#L413-L442) passes a token budget and a limit on images per batch. The old capture code divided 160 output tokens among 14 image slots and rounded each share up to 12. That gave the graph 168 output rows. With a 2×2 spatial merge, the vision encoder had 32 extra input patches to process on every replay of that graph.

| Token budget | Image slots | Patches before | Patches after |
| ---: | ---: | ---: | ---: |
| 64 | 4 | 256 | 256 |
| 65 | 4 | 272 | 260 |
| 160 | 14 | 672 | 640 |

Capture now uses one synthetic grid. [Replay](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L1301-L1320) rebuilds the boundaries from the actual images. For the [three-image fixture](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/tests/v1/cudagraph/test_encoder_cudagraph.py#L2808-L2813), [`cu_seqlens`](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/model_executor/models/paddleocr_vl.py#L828-L836) is `[0, 24, 56, 60, 60]`. Repeating the final offset leaves the fourth slot empty.

**Validation.** The [upstream replay test](https://github.com/vllm-project/vllm/blob/0e94d321cae600b177156c72d74fcf8dc887780a/tests/v1/cudagraph/test_encoder_cudagraph.py#L2941-L2975) compares the graph with eager execution at 64 tokens and four slots, where both versions allocate the same number of patches. Try 65 with the same images to expose the rounding. The CPU check ran the old and new capture methods across 7,696 cases with tensor allocation stubbed out (1–32 slots, budgets from the slot count through 256, merge size 2). The padded offsets matched for all three fixtures. CUDA replay remains untested locally.

In [three paired A10 runs](https://gist.github.com/DuYves886/87d0d60453ecc03203be7f48c994bb42/9af56a47352dcc98955644e67bf76fab0e2e3bd0#file-benchmark-txt) on PaddleOCR-VL-1.8 at concurrency 8, the author reported 5.25% less encoder time per image. P99 time to first token rose 10.70%. Both figures are medians of the within-round percentage changes.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` | [#61302](https://github.com/vllm-project/vllm/pull/61302), [#65894](https://github.com/vllm-project/vllm/pull/65894), [#73811](https://github.com/vllm-project/vllm/pull/73811) |
| `tests/model_executor/test_paddleocr_vl_mrope.py` | [#39888](https://github.com/vllm-project/vllm/pull/39888), [#55485](https://github.com/vllm-project/vllm/pull/55485), [#67297](https://github.com/vllm-project/vllm/pull/67297), [#74223](https://github.com/vllm-project/vllm/pull/74223), [#74447](https://github.com/vllm-project/vllm/pull/74447) |
| `vllm/model_executor/models/paddleocr_vl.py` | [#24794](https://github.com/vllm-project/vllm/pull/24794), [#27583](https://github.com/vllm-project/vllm/pull/27583), [#27758](https://github.com/vllm-project/vllm/pull/27758), [#28395](https://github.com/vllm-project/vllm/pull/28395), [#28399](https://github.com/vllm-project/vllm/pull/28399), [#28442](https://github.com/vllm-project/vllm/pull/28442), [#28711](https://github.com/vllm-project/vllm/pull/28711), [#28842](https://github.com/vllm-project/vllm/pull/28842), [#29262](https://github.com/vllm-project/vllm/pull/29262), [#29471](https://github.com/vllm-project/vllm/pull/29471), [#29873](https://github.com/vllm-project/vllm/pull/29873), [#30035](https://github.com/vllm-project/vllm/pull/30035), ... (61 total) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 66
- Extra PRs preserved from existing docs: 1
- Total PRs in this document: 67
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-11-03 | [#27758](https://github.com/vllm-project/vllm/pull/27758) | merged | [Model] Add PaddleOCR-VL Model Support | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-10 | [#28395](https://github.com/vllm-project/vllm/pull/28395) | merged | [V0 Deprecation] Remove unused `context_len` and `seq_len` from M-RoPE | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#28442](https://github.com/vllm-project/vllm/pull/28442) | merged | [Bugfix] Fix max image size for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#24794](https://github.com/vllm-project/vllm/pull/24794) | merged | [Attention] Refactor CUDA attention backend selection logic | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-11 | [#28399](https://github.com/vllm-project/vllm/pull/28399) | merged | [Model] Pass `mm_features` directly into `get_mrope_input_positions` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-13 | [#27583](https://github.com/vllm-project/vllm/pull/27583) | merged | Rename clashing method names for vLLM model protocol | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-14 | [#28711](https://github.com/vllm-project/vllm/pull/28711) | merged | [Fix] improve aspect ratio in dummy image generation and add common VLM tests for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-18 | [#28842](https://github.com/vllm-project/vllm/pull/28842) | merged | [Models] Replace all `nn.Conv2d` with vLLM's Conv2dLayer | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-24 | [#29262](https://github.com/vllm-project/vllm/pull/29262) | merged | [Core] Deprecate `xformers` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-11-28 | [#29471](https://github.com/vllm-project/vllm/pull/29471) | merged | Remove upstream fa checks | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-04 | [#30035](https://github.com/vllm-project/vllm/pull/30035) | merged | [Chore] Deprecate `merge_by_field_config` arg | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-06 | [#30170](https://github.com/vllm-project/vllm/pull/30170) | merged | [Chore] Deprecate `SupportsMultiModal.merge_by_field_config` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-15 | [#30125](https://github.com/vllm-project/vllm/pull/30125) | merged | [CustomOp][MM] Extract MMEncoderAttention as CustomOp and replace the backend of QwenVisionAttention with it. | `vllm/model_executor/models/paddleocr_vl.py` |
| 2025-12-16 | [#29873](https://github.com/vllm-project/vllm/pull/29873) | merged | [CustomOp] Extract ApplyRotaryEmb as CustomOp and unify the dispatch logic | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-08 | [#31947](https://github.com/vllm-project/vllm/pull/31947) | merged | [Model] Standardize common vision encoders | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-08 | [#31950](https://github.com/vllm-project/vllm/pull/31950) | merged | [MM Encoder]: Make MMEncoderAttention's `scale` takes effect properly | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-09 | [#31916](https://github.com/vllm-project/vllm/pull/31916) | merged | [1/N][Attention] Restructure attention: move files | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-14 | [#32327](https://github.com/vllm-project/vllm/pull/32327) | merged | [1/N] Reorganize multimodal processing code | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-20 | [#32663](https://github.com/vllm-project/vllm/pull/32663) | merged | [4/N] Initialize MM components in context managers (M-P) | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-22 | [#32757](https://github.com/vllm-project/vllm/pull/32757) | merged | [Model] Extend `collect_children` and `no_init_weights` contexts | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-24 | [#31972](https://github.com/vllm-project/vllm/pull/31972) | merged | [Models]: Make Multimodal config implicit in ViT implementation | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-26 | [#33063](https://github.com/vllm-project/vllm/pull/33063) | merged | [Chore] Update type annotation of `input_ids` in model forward | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-01-27 | [#32064](https://github.com/vllm-project/vllm/pull/32064) | merged | [5/N][Attention] Finish eliminating `vllm/attention` folder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-06 | [#33976](https://github.com/vllm-project/vllm/pull/33976) | merged | [PaddleOCR-VL] Add BC for transformers 5.0 config | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-11 | [#34330](https://github.com/vllm-project/vllm/pull/34330) | merged | [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-13 | [#34358](https://github.com/vllm-project/vllm/pull/34358) | merged | [Bugfix] Standardize getting number of image patches/tokens | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-15 | [#32183](https://github.com/vllm-project/vllm/pull/32183) | merged | [MM Encoder] Add Triton ViT attention backend | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-23 | [#35025](https://github.com/vllm-project/vllm/pull/35025) | merged | [Refactor] Simplify dummy data generation | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-02-26 | [#35284](https://github.com/vllm-project/vllm/pull/35284) | merged | [Misc] Standardize handling of `mm_processor_kwargs.size` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-05 | [#34934](https://github.com/vllm-project/vllm/pull/34934) | merged | [Bugfix][CI] fix typos | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-13 | [#36959](https://github.com/vllm-project/vllm/pull/36959) | merged | [Bugfix] fix paddleocr crash on some image shape | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-25 | [#35182](https://github.com/vllm-project/vllm/pull/35182) | merged | [Misc] Reorganize inputs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-26 | [#38232](https://github.com/vllm-project/vllm/pull/38232) | merged | [Fix] Remove unused packing_position_embedding from PaddleOCRVL for better checkpoint compatibility | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-03-31 | [#38629](https://github.com/vllm-project/vllm/pull/38629) | merged | [Fix] handle PaddleOCR-VL image processor max_pixels across Transformers v4/v5 | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-04-16 | [#39888](https://github.com/vllm-project/vllm/pull/39888) | merged | [Model] Use mm_features to compute mrope positions for PaddleOCR-VL | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-05-11 | [#42280](https://github.com/vllm-project/vllm/pull/42280) | merged | [Model] Fix missing `maybe_prefix` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-06-30 | [#47058](https://github.com/vllm-project/vllm/pull/47058) | merged | Remove more unnecessary `load_weights` methods | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-14 | [#52369](https://github.com/vllm-project/vllm/pull/52369) | merged | [Perf] Avoid more GPU CPU syncs in multimodal encoders | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-19 | [#52827](https://github.com/vllm-project/vllm/pull/52827) | merged | [MM] Keep more metadata tensors on CPU | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-20 | [#53106](https://github.com/vllm-project/vllm/pull/53106) | merged | Reduce `AutoWeightsLoader` kwargs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-21 | [#53093](https://github.com/vllm-project/vllm/pull/53093) | merged | [MM] Remove text components from ProcessorInputs | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-08-22 | [#53275](https://github.com/vllm-project/vllm/pull/53275) | merged | [MM] Simplify _apply_hf_processor_main | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-04 | [#54169](https://github.com/vllm-project/vllm/pull/54169) | merged | [Mypy] Fix mypy typing for P models | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-05 | [#55202](https://github.com/vllm-project/vllm/pull/55202) | merged | [Perf] Ensure async h2d copies are pinned in more places | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-16 | [#52136](https://github.com/vllm-project/vllm/pull/52136) | merged | [Docs] Add `pydocstyle` to the `ruff` rules | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-16 | [#53610](https://github.com/vllm-project/vllm/pull/53610) | merged | [MM] Further cleanup _apply_hf_processor_main | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-18 | [#57576](https://github.com/vllm-project/vllm/pull/57576) | merged | [Multimodal] Type dummy options per modality | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-09-24 | [#58550](https://github.com/vllm-project/vllm/pull/58550) | merged | [Chore] Use Transformers v5 names and drop redundant processor `use_fast` | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-10 | [#60120](https://github.com/vllm-project/vllm/pull/60120) | merged | [Refactor] Remove dead code multiple places | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-14 | [#61458](https://github.com/vllm-project/vllm/pull/61458) | merged | [Perf][Model] Batch PaddleOCR-VL vision encoder and projector | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-10-17 | [#61302](https://github.com/vllm-project/vllm/pull/61302) | merged | [Doc] Host model recipes in recipes/ | `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` |
| 2026-10-20 | [#55485](https://github.com/vllm-project/vllm/pull/55485) | merged | [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/warmup/jit_warmup_triton_helper.py`, `vllm/renderers/params.py` |
| 2026-10-20 | [#61838](https://github.com/vllm-project/vllm/pull/61838) | merged | [Perf][Model] Support torch.compile for the PaddleOCR-VL vision encoder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-09 | [#65576](https://github.com/vllm-project/vllm/pull/65576) | merged | [docker] Install AWS EFA in the main image; build DeepEP-EFA separately | `docker/Dockerfile.efa`, `docker/Dockerfile`, `docs/contributing/dockerfile/dockerfile.md` |
| 2026-11-14 | [#67297](https://github.com/vllm-project/vllm/pull/67297) | merged | [Perf] Use `slots=True` on all internal dataclasses | `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/entrypoints/pooling/types.py`, `vllm/multimodal/processing/processor.py` |
| 2026-11-23 | [#69087](https://github.com/vllm-project/vllm/pull/69087) | merged | [Model] Migrate ERNIE 4.5 to Transformers backend | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-26 | [#69975](https://github.com/vllm-project/vllm/pull/69975) | merged | [Refactor] Remove dead code in models | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-11-30 | [#65894](https://github.com/vllm-project/vllm/pull/65894) | merged | [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay | `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` |
| 2026-12-02 | [#70955](https://github.com/vllm-project/vllm/pull/70955) | merged | [Feature][LoRA] Add SupportsLoRA and tower/connector LoRA for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-06 | [#72092](https://github.com/vllm-project/vllm/pull/72092) | merged | [Refactor][Models] Remove dead code from modeling files | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-17 | [#73811](https://github.com/vllm-project/vllm/pull/73811) | merged | [Recipes] Drop --trust-remote-code from PaddleOCR-VL recipes | `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` |
| 2026-12-21 | [#74909](https://github.com/vllm-project/vllm/pull/74909) | merged | [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-21 | [#49062](https://github.com/vllm-project/vllm/pull/49062) | merged | [Bugfix][Model] Remove redundant all_gather_interleave in ViT split_qkv | `vllm/model_executor/models/paddleocr_vl.py` |
| 2026-12-22 | [#74447](https://github.com/vllm-project/vllm/pull/74447) | merged | [Perf][Model] Reuse vision RoPE tables and rotate Q/K in place for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py`, `tests/model_executor/test_paddleocr_vl_mrope.py` |
| 2026-12-23 | [#74223](https://github.com/vllm-project/vllm/pull/74223) | merged | [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py`, `tests/model_executor/test_paddleocr_vl_mrope.py` |
| 2026-12-24 | [#77158](https://github.com/vllm-project/vllm/pull/77158) | merged | [MM][Perf] Capture exact encoder token budgets for PaddleOCR-VL | `vllm/model_executor/models/paddleocr_vl.py` |

## Per-PR Diff Audit Cards

### PR #27758 - [Model] Add PaddleOCR-VL Model Support

- Link: https://github.com/vllm-project/vllm/pull/27758
- Status/date: merged / 2025-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `40b69e33e796`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +1475/-0, 1538 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0 (1407 lines); hunks: -0,0 +1,1407; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision, touching `smart_resize, rotate_half, apply_rotary_emb_torch`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0 (1407 lines); hunks: -0,0 +1,1407; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -0,0 +1,1407 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` added +1407/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28395 - [V0 Deprecation] Remove unused `context_len` and `seq_len` from M-RoPE

- Link: https://github.com/vllm-project/vllm/pull/28395
- Status/date: merged / 2025-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `d0e186c16f0d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +2/-39, 214 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3 (3 lines); hunks: -1179,8 +1179,6 @@ def get_mrope_input_positions(; -1293,7 +1291,6 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions, touching `get_mrope_input_positions`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3 (3 lines); hunks: -1179,8 +1179,6 @@ def get_mrope_input_positions(; -1293,7 +1291,6 @@ def get_mrope_input_positions(; symbols: get_mrope_input_positions
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1179,8 +1179,6 @@ def get_mrope_input_positions(
-        context_len: int = 0,
-        seq_len: int | None = None,
@@ -1293,7 +1291,6 @@ def get_mrope_input_positions(
-        llm_positions = llm_positions[:, context_len:seq_len]
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28442 - [Bugfix] Fix max image size for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/28442
- Status/date: merged / 2025-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `4fd4b743a23c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +21/-15, 54 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15 (36 lines); hunks: -198,23 +198,18 @@ def get_num_image_tokens(; -227,8 +222,19 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder, touching `get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15 (36 lines); hunks: -198,23 +198,18 @@ def get_num_image_tokens(; -227,8 +222,19 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, PaddleOCRVLDummyInputsBuilder
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -198,23 +198,18 @@ def get_num_image_tokens(
-        do_resize = True
-        if do_resize:
-            resized_height, resized_width = smart_resize(
-                height=image_height,
-                width=image_width,
-                factor=patch_size * merge_size,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-15
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24794 - [Attention] Refactor CUDA attention backend selection logic

- Link: https://github.com/vllm-project/vllm/pull/24794
- Status/date: merged / 2025-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b30dfa03c564`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +1333/-997, 4646 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22 (47 lines); hunks: -31,7 +31,7; -574,8 +574,8 @@ def __init__(; symbols: __init__, split_qkv, forward, touching `__init__, split_qkv, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22 (47 lines); hunks: -31,7 +31,7; -574,8 +574,8 @@ def __init__(; symbols: __init__, split_qkv, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -31,7 +31,7 @@
-from vllm.attention.backends.registry import _Backend
+from vllm.attention.backends.registry import AttentionBackendEnum
@@ -574,8 +574,8 @@ def __init__(
-        attn_backend: _Backend = _Backend.TORCH_SDPA,
-        attn_backend_override: _Backend | None = None,
+        attn_backend: AttentionBackendEnum = AttentionBackendEnum.TORCH_SDPA,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +25/-22
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28399 - [Model] Pass `mm_features` directly into `get_mrope_input_positions`

- Link: https://github.com/vllm-project/vllm/pull/28399
- Status/date: merged / 2025-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `afffd3cc8a99`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +225/-272, 961 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17 (29 lines); hunks: -61,6 +61,7; -1175,15 +1176,17 @@ def compute_logits(; symbols: compute_logits, get_mrope_input_positions, touching `compute_logits, get_mrope_input_positions`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17 (29 lines); hunks: -61,6 +61,7; -1175,15 +1176,17 @@ def compute_logits(; symbols: compute_logits, get_mrope_input_positions
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -61,6 +61,7 @@
+    MultiModalFeatureSpec,
@@ -1175,15 +1176,17 @@ def compute_logits(
-        hf_config: PretrainedConfig,
-        image_grid_thw: list[list[int]] | torch.Tensor,
-        video_grid_thw: list[list[int]] | torch.Tensor,
-        second_per_grid_ts: list[float],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-17
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27583 - Rename clashing method names for vLLM model protocol

- Link: https://github.com/vllm-project/vllm/pull/27583
- Status/date: merged / 2025-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `97d1c99302df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +574/-583, 4116 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3 (6 lines); hunks: -1328,10 +1328,10 @@ def forward(; -1391,7 +1391,7 @@ def _process_image_input(; symbols: forward, _process_image_input, get_multimodal_embeddings, embed_multimodal, touching `forward, _process_image_input, get_multimodal_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3 (6 lines); hunks: -1328,10 +1328,10 @@ def forward(; -1391,7 +1391,7 @@ def _process_image_input(; symbols: forward, _process_image_input, get_multimodal_embeddings, embed_multimodal
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1328,10 +1328,10 @@ def forward(
-            vision_embeddings = self.get_multimodal_embeddings(**kwargs)
+            vision_embeddings = self.embed_multimodal(**kwargs)
-            inputs_embeds = self.get_input_embeddings(
+            inputs_embeds = self.embed_input_ids(
@@ -1391,7 +1391,7 @@ def _process_image_input(
-    def get_multimodal_embeddings(self, **kwargs) -> MultiModalEmbeddings:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28711 - [Fix] improve aspect ratio in dummy image generation and add common VLM tests for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/28711
- Status/date: merged / 2025-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `c934caee88f6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +19/-2, 42 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features, touching `get_image_size_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -232,8 +232,7 @@ def get_image_size_with_most_features(self) -> ImageSize:
-        while max_num_tokens % h_patches != 0:
-            h_patches -= 1
+        max_num_tokens -= max_num_tokens % h_patches
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28842 - [Models] Replace all `nn.Conv2d` with vLLM's Conv2dLayer

- Link: https://github.com/vllm-project/vllm/pull/28842
- Status/date: merged / 2025-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `e4bb2684bcea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +83/-45, 532 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -45,6 +45,7; -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1 (3 lines); hunks: -45,6 +45,7; -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -45,6 +45,7 @@
+from vllm.model_executor.layers.conv import Conv2dLayer
@@ -419,7 +420,7 @@ def __init__(self, config: PretrainedConfig):
-        self.patch_embedding = nn.Conv2d(
+        self.patch_embedding = Conv2dLayer(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29262 - [Core] Deprecate `xformers`

- Link: https://github.com/vllm-project/vllm/pull/29262
- Status/date: merged / 2025-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0ff70821c9b0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 31 files, +77/-963, 1801 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13 (13 lines); hunks: -38,7 +38,6; -657,7 +656,6 @@ def forward(; symbols: forward, __init__, touching `forward, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13 (13 lines); hunks: -38,7 +38,6; -657,7 +656,6 @@ def forward(; symbols: forward, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,7 +38,6 @@
-    vit_xformers_attn_wrapper,
@@ -657,7 +656,6 @@ def forward(
-        seqlens: torch.Tensor | None,
@@ -703,10 +701,6 @@ def forward(
-        elif self.attn_backend == AttentionBackendEnum.XFORMERS:
-            if seqlens is None:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29471 - Remove upstream fa checks

- Link: https://github.com/vllm-project/vllm/pull/29471
- Status/date: merged / 2025-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `460d8bbf2d19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +18/-148, 541 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -33,7 +33,6; -582,7 +581,6 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -33,7 +33,6; -582,7 +581,6 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -33,7 +33,6 @@
-    check_upstream_fa_availability,
@@ -582,7 +581,6 @@ def __init__(
-        use_upstream_fa: bool = False,
@@ -612,11 +610,9 @@ def __init__(
-        self.use_upstream_fa = use_upstream_fa
-                self.use_upstream_fa,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30035 - [Chore] Deprecate `merge_by_field_config` arg

- Link: https://github.com/vllm-project/vllm/pull/30035
- Status/date: merged / 2025-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b286a311c2ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +90/-302, 728 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -62,7 +62,7; -307,7 +307,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates, touching `_get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -62,7 +62,7; -307,7 +307,7 @@ def _get_prompt_updates(; symbols: _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -62,7 +62,7 @@
-    MultiModalKwargs,
+    MultiModalKwargsItems,
@@ -307,7 +307,7 @@ def _get_prompt_updates(
-        out_mm_kwargs: MultiModalKwargs,
+        out_mm_kwargs: MultiModalKwargsItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30170 - [Chore] Deprecate `SupportsMultiModal.merge_by_field_config`

- Link: https://github.com/vllm-project/vllm/pull/30170
- Status/date: merged / 2025-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `c46b932df2b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +23/-110, 568 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2 (2 lines); hunks: -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, PaddleOCRVLForConditionalGeneration, touching `load_weights, PaddleOCRVLForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2 (2 lines); hunks: -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, PaddleOCRVLForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1103,8 +1103,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-    merge_by_field_config = True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30125 - [CustomOp][MM] Extract MMEncoderAttention as CustomOp and replace the backend of QwenVisionAttention with it.

- Link: https://github.com/vllm-project/vllm/pull/30125
- Status/date: merged / 2025-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `87b4d1557dc8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +1264/-853, 3625 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75 (105 lines); hunks: -22,7 +22,6; -32,13 +31,10; symbols: __init__, split_qkv, forward, touching `__init__, split_qkv, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75 (105 lines); hunks: -22,7 +22,6; -32,13 +31,10; symbols: __init__, split_qkv, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -22,7 +22,6 @@
-import torch.nn.functional as F
@@ -32,13 +31,10 @@
-from vllm.attention.layer import (
-    maybe_get_vit_flash_attn_backend,
+from vllm.attention.layers.mm_encoder_attention import (
+    MMEncoderAttention,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +30/-75
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29873 - [CustomOp] Extract ApplyRotaryEmb as CustomOp and unify the dispatch logic

- Link: https://github.com/vllm-project/vllm/pull/29873
- Status/date: merged / 2025-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `3bd9c491583d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +553/-280, 1208 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44 (55 lines); hunks: -22,7 +22,7; -47,7 +47,7; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision, touching `smart_resize, rotate_half, apply_rotary_emb_torch`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44 (55 lines); hunks: -22,7 +22,7; -47,7 +47,7; symbols: smart_resize, rotate_half, apply_rotary_emb_torch, apply_rotary_pos_emb_vision
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -22,7 +22,7 @@
-from einops import rearrange, repeat
+from einops import rearrange
@@ -47,7 +47,7 @@
-    dispatch_rotary_emb_function,
+    ApplyRotaryEmb,
@@ -130,47 +130,6 @@ def smart_resize(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-44
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31947 - [Model] Standardize common vision encoders

- Link: https://github.com/vllm-project/vllm/pull/31947
- Status/date: merged / 2026-01-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `5576227bc132`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +254/-174, 1287 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42 (44 lines); hunks: -38,10 +38,8; -77,6 +75,7; symbols: forward, SiglipMLP, __init__, SiglipEncoderLayer, touching `forward, SiglipMLP, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42 (44 lines); hunks: -38,10 +38,8; -77,6 +75,7; symbols: forward, SiglipMLP, __init__, SiglipEncoderLayer
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,10 +38,8 @@
-from vllm.model_executor.layers.activation import get_act_fn
-    ColumnParallelLinear,
@@ -77,6 +75,7 @@
+from .siglip import SiglipMLP
@@ -657,46 +656,6 @@ def forward(self, seqlen: int) -> torch.Tensor:
-class SiglipMLP(nn.Module):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-42
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31950 - [MM Encoder]: Make MMEncoderAttention's `scale` takes effect properly

- Link: https://github.com/vllm-project/vllm/pull/31950
- Status/date: merged / 2026-01-08
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `2972a05473d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +34/-8, 215 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -565,6 +565,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -565,6 +565,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -565,6 +565,7 @@ def __init__(
+            scale=self.hidden_size_per_attention_head**-0.5,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31916 - [1/N][Attention] Restructure attention: move files

- Link: https://github.com/vllm-project/vllm/pull/31916
- Status/date: merged / 2026-01-09
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `2612ba9285d8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 195 files, +425/-395, 3157 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4 (8 lines); hunks: -30,14 +30,13; -72,6 +71,7.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4 (8 lines); hunks: -30,14 +30,13; -72,6 +71,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -30,14 +30,13 @@
-from vllm.attention.backends.registry import AttentionBackendEnum
-from vllm.attention.layers.mm_encoder_attention import (
-    MMEncoderAttention,
-)
+from vllm.model_executor.layers.attention.mm_encoder_attention import (
+    MMEncoderAttention,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32327 - [1/N] Reorganize multimodal processing code

- Link: https://github.com/vllm-project/vllm/pull/32327
- Status/date: merged / 2026-01-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `9ea07b41da16`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 76 files, +717/-670, 2419 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -63,12 +63,12.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -63,12 +63,12
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -63,12 +63,12 @@
+    BaseDummyInputsBuilder,
-from vllm.multimodal.profiling import BaseDummyInputsBuilder
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32663 - [4/N] Initialize MM components in context managers (M-P)

- Link: https://github.com/vllm-project/vllm/pull/32663
- Status/date: merged / 2026-01-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `fda3f03eb28c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 24 files, +289/-352, 1037 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36 (59 lines); hunks: -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, Suppor...; -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__, get_mrope_input_positions, touching `PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36 (59 lines); hunks: -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, Suppor...; -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: PaddleOCRVLForConditionalGeneration, get_placeholder_str, __init__, get_mrope_input_positions
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -999,6 +999,13 @@ class PaddleOCRVLForConditionalGeneration(nn.Module, SupportsMultiModal, Support
+    @classmethod
+    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
+        if modality.startswith("image"):
+            return "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"
+        raise ValueError("Only image modality is supported")
@@ -1008,22 +1015,24 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +23/-36
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32757 - [Model] Extend `collect_children` and `no_init_weights` contexts

- Link: https://github.com/vllm-project/vllm/pull/32757
- Status/date: merged / 2026-01-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `2b8a38b6d6be`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 20 files, +442/-255, 1162 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1025,12 +1025,12 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            self.language_model = language_model = Ernie4_5ForCausalLM(
+            self.language_model = Ernie4_5ForCausalLM(
-            for layer in language_model.model.layers:
+            for layer in self.language_model.model.layers:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31972 - [Models]: Make Multimodal config implicit in ViT implementation

- Link: https://github.com/vllm-project/vllm/pull/31972
- Status/date: merged / 2026-01-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `9ad7f89f55b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +118/-470, 2781 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19 (20 lines); hunks: -30,7 +30,7; -532,7 +532,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19 (20 lines); hunks: -30,7 +30,7; -532,7 +532,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -30,7 +30,7 @@
-from vllm.config import MultiModalConfig, VllmConfig
+from vllm.config import VllmConfig
@@ -532,7 +532,6 @@ def __init__(
-        multimodal_config: MultiModalConfig | None = None,
@@ -565,7 +564,6 @@ def __init__(
-            multimodal_config=multimodal_config,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-19
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33063 - [Chore] Update type annotation of `input_ids` in model forward

- Link: https://github.com/vllm-project/vllm/pull/33063
- Status/date: merged / 2026-01-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `dcd80206b7a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 164 files, +243/-241, 2158 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -1159,7 +1159,7 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, forward, touching `_parse_and_validate_image_input, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -1159,7 +1159,7 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1159,7 +1159,7 @@ def _parse_and_validate_image_input(
-        input_ids: torch.Tensor,
+        input_ids: torch.Tensor | None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32064 - [5/N][Attention] Finish eliminating `vllm/attention` folder

- Link: https://github.com/vllm-project/vllm/pull/32064
- Status/date: merged / 2026-01-27
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `a608b4c6c2b9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 151 files, +585/-527, 2850 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -34,7 +34,7
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -34,7 +34,7 @@
-from vllm.model_executor.layers.attention.mm_encoder_attention import (
+from vllm.model_executor.layers.attention import (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33976 - [PaddleOCR-VL] Add BC for transformers 5.0 config

- Link: https://github.com/vllm-project/vllm/pull/33976
- Status/date: merged / 2026-02-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `233b26ab354d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-0, 14 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0 (7 lines); hunks: -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__, touching `get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0 (7 lines); hunks: -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str...; symbols: get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -994,6 +994,13 @@ def get_placeholder_str(cls, modality: str, i: int) -> str | None:
+        if hasattr(config, "text_config"):
+            text_config = config.text_config.to_dict()
+            unsafe_keys = ["model_type", "architectures", "tie_word_embeddings"]
+            for key in unsafe_keys:
+                text_config.pop(key, None)
+            config.update(text_config)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34330 - [Multimodal] Expose `mm_processor_kwargs` for `DummyInputsBuilder`

- Link: https://github.com/vllm-project/vllm/pull/34330
- Status/date: merged / 2026-02-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0ab06100f469`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 72 files, +131/-27, 784 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -204,6 +204,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0 (1 lines); hunks: -204,6 +204,7 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -204,6 +204,7 @@ def get_dummy_mm_data(
+        mm_processor_kwargs: Mapping[str, object] | None = None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34358 - [Bugfix] Standardize getting number of image patches/tokens

- Link: https://github.com/vllm-project/vllm/pull/34358
- Status/date: merged / 2026-02-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `372b2e762aee`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +320/-332, 1617 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8 (20 lines); hunks: -23,7 +23,7; -147,21 +147,23 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_replacement, touching `get_num_image_tokens, get_image_size_with_most_features, get_replacement`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8 (20 lines); hunks: -23,7 +23,7; -147,21 +147,23 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, get_image_size_with_most_features, get_replacement
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,7 @@
-from transformers import BatchFeature, PretrainedConfig
+from transformers import BaseImageProcessor, BatchFeature, PretrainedConfig
@@ -147,21 +147,23 @@ def get_num_image_tokens(
-        image_processor,
+        image_processor: BaseImageProcessor,
+        mm_kwargs: Mapping[str, object],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32183 - [MM Encoder] Add Triton ViT attention backend

- Link: https://github.com/vllm-project/vllm/pull/32183
- Status/date: merged / 2026-02-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `71cd89264f6c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +178/-51, 400 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8 (10 lines); hunks: -730,14 +730,7 @@ def __init__(; -805,6 +798,7 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8 (10 lines); hunks: -730,14 +730,7 @@ def __init__(; -805,6 +798,7 @@ def forward(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -730,14 +730,7 @@ def __init__(
-        if self.attn_backend not in {
-            AttentionBackendEnum.FLASH_ATTN,
-            AttentionBackendEnum.TORCH_SDPA,
-            AttentionBackendEnum.ROCM_AITER_FA,
-        }:
-            raise RuntimeError(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35025 - [Refactor] Simplify dummy data generation

- Link: https://github.com/vllm-project/vllm/pull/35025
- Status/date: merged / 2026-02-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `987506bca63d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 78 files, +282/-367, 1791 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -206,13 +206,12 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -206,13 +206,12 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -206,13 +206,12 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions] | None = None,
-        mm_processor_kwargs: Mapping[str, object] | None = None,
+        mm_options: Mapping[str, BaseDummyOptions],
-        image_overrides = mm_options.get("image") if mm_options else None
+        image_overrides = mm_options.get("image")
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35284 - [Misc] Standardize handling of `mm_processor_kwargs.size`

- Link: https://github.com/vllm-project/vllm/pull/35284
- Status/date: merged / 2026-02-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `845ee348ef82`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +135/-28, 323 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3 (21 lines); hunks: -155,15 +155,30 @@ def get_num_image_tokens(; symbols: get_num_image_tokens, touching `get_num_image_tokens`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3 (21 lines); hunks: -155,15 +155,30 @@ def get_num_image_tokens(; symbols: get_num_image_tokens
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -155,15 +155,30 @@ def get_num_image_tokens(
+        if self.ctx.model_config.trust_remote_code:
+            # Defined in HF Hub repo
+            min_pixels_key = "min_pixels"
+            max_pixels_key = "max_pixels"
+        else:
+            # Defined in Transformers library (requires v5.0 or above)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34934 - [Bugfix][CI] fix typos

- Link: https://github.com/vllm-project/vllm/pull/34934
- Status/date: merged / 2026-03-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `6a895197fafa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 98 files, +227/-366, 1849 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -486,7 +486,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -486,7 +486,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -486,7 +486,7 @@ def forward(
-                squence_len,
+                sequence_len,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36959 - [Bugfix] fix paddleocr crash on some image shape

- Link: https://github.com/vllm-project/vllm/pull/36959
- Status/date: merged / 2026-03-13
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `4508532fbd29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-1, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1 (7 lines); hunks: -25,6 +25,7; -249,8 +250,12 @@ def _call_hf_processor(; symbols: _call_hf_processor, touching `_call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1 (7 lines); hunks: -25,6 +25,7; -249,8 +250,12 @@ def _call_hf_processor(; symbols: _call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -25,6 +25,7 @@
+from transformers.image_utils import ChannelDimension
@@ -249,8 +250,12 @@ def _call_hf_processor(
+            final_mm_kwargs = dict(mm_kwargs or {})
+            final_mm_kwargs.setdefault("images_kwargs", {})
+            # vLLM use PIL.Image, always set channel_last
+            final_mm_kwargs["input_data_format"] = ChannelDimension.LAST
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35182 - [Misc] Reorganize inputs

- Link: https://github.com/vllm-project/vllm/pull/35182
- Status/date: merged / 2026-03-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `ba2f0acc2d69`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 142 files, +1212/-1342, 6002 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -35,6 +35,7; -53,7 +54,6.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -35,6 +35,7; -53,7 +54,6
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -35,6 +35,7 @@
+from vllm.inputs import MultiModalDataDict
@@ -53,7 +54,6 @@
-    MultiModalDataDict,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38232 - [Fix] Remove unused packing_position_embedding from PaddleOCRVL for better checkpoint compatibility

- Link: https://github.com/vllm-project/vllm/pull/38232
- Status/date: merged / 2026-03-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0f5b5260401e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +18/-19, 58 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19 (37 lines); hunks: -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):; -501,24 +500,22 @@ def forward(; symbols: __init__, forward, load_weights, touching `__init__, forward, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19 (37 lines); hunks: -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):; -501,24 +500,22 @@ def forward(; symbols: __init__, forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -409,7 +409,6 @@ def __init__(self, config: PretrainedConfig):
-        self.packing_position_embedding = nn.Embedding(32768, self.embed_dim)
@@ -501,24 +500,22 @@ def forward(
-            if interpolate_pos_encoding and image_grid_thw is not None:
-                start = 0
-                tmp_embeddings = list()
-                for image_grid in image_grid_thw:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +18/-19
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38629 - [Fix] handle PaddleOCR-VL image processor max_pixels across Transformers v4/v5

- Link: https://github.com/vllm-project/vllm/pull/38629
- Status/date: merged / 2026-03-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b6e636c12c28`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +7/-1, 15 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1 (8 lines); hunks: -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features, touching `get_image_size_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1 (8 lines); hunks: -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:; symbols: get_image_size_with_most_features
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -200,7 +200,13 @@ def get_image_size_with_most_features(self) -> ImageSize:
-        max_num_tokens = image_processor.max_pixels // (factor**2)
+        if self.ctx.model_config.trust_remote_code:
+            # Defined in HF Hub repo
+            max_pixels = image_processor.max_pixels
+        else:
+            # Defined in Transformers library (requires v5.0 or above)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39888 - [Model] Use mm_features to compute mrope positions for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/39888
- Status/date: merged / 2026-04-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`; associated commits `4269b794091c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +266/-94, 397 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model, touching `_force_cpu_default_device, DummyVisionConfig, DummyConfig`; `vllm/model_executor/models/paddleocr_vl.py` modified +56/-94 (150 lines); hunks: -15,7 +15,7; -1056,121 +1056,83 @@ def compute_logits(; symbols: compute_logits, iter_mm_grid_thw, get_mrope_input_positions, _parse_and_validate_image_input, touching `compute_logits, iter_mm_grid_thw, get_mrope_input_positions`.
- Code diff details:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, make_model
  - `vllm/model_executor/models/paddleocr_vl.py` modified +56/-94 (150 lines); hunks: -15,7 +15,7; -1056,121 +1056,83 @@ def compute_logits(; symbols: compute_logits, iter_mm_grid_thw, get_mrope_input_positions, _parse_and_validate_image_input
- Key code excerpts:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -0,0 +1,210 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from dataclasses import dataclass, field
+import pytest
+import torch
+from vllm.model_executor.models.paddleocr_vl import (
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -15,7 +15,7 @@
-from collections.abc import Iterable, Mapping, Sequence
+from collections.abc import Iterable, Iterator, Mapping, Sequence
@@ -1056,121 +1056,83 @@ def compute_logits(
+    def iter_mm_grid_thw(
+        self, mm_features: list[MultiModalFeatureSpec]
+    ) -> Iterator[tuple[int, int, int, int, float]]:
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` added +210/-0
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +56/-94
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_paddleocr_vl_mrope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42280 - [Model] Fix missing `maybe_prefix`

- Link: https://github.com/vllm-project/vllm/pull/42280
- Status/date: merged / 2026-05-11
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `9efdddca283c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 25 files, +49/-29, 302 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -895,7 +895,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -895,7 +895,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -895,7 +895,7 @@ def __init__(
-            prefix=f"{prefix}.vision_model",
+            prefix=maybe_prefix(prefix, "vision_model"),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- Link: https://github.com/vllm-project/vllm/pull/43167
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `62215e72c6ff`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 56 files, +88/-731, 1251 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15 (15 lines); hunks: -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -944,21 +944,6 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if self.quant_config is not None and (
-                scale_name := self.quant_config.get_cache_scale(name)
-            ):
-                param = params_dict[scale_name]
-                weight_loader = getattr(
-                    param,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-15
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47058 - Remove more unnecessary `load_weights` methods

- Link: https://github.com/vllm-project/vllm/pull/47058
- Status/date: merged / 2026-06-30
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `1ab952293587`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +1028/-3778, 6594 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54 (75 lines); hunks: -48,10 +48,6; -81,7 +77,6; symbols: forward, SiglipVisionModel, __init__, load_weights, touching `forward, SiglipVisionModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54 (75 lines); hunks: -48,10 +48,6; -81,7 +77,6; symbols: forward, SiglipVisionModel, __init__, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -48,10 +48,6 @@
-from vllm.model_executor.model_loader.weight_utils import (
-    default_weight_loader,
-    maybe_remap_kv_scale_name,
-)
@@ -81,7 +77,6 @@
-    is_pp_missing_parameter,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +21/-54
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52369 - [Perf] Avoid more GPU CPU syncs in multimodal encoders

- Link: https://github.com/vllm-project/vllm/pull/52369
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `3e3ceb1961d4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +81/-72, 338 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5 (16 lines); hunks: -68,6 +68,7; -800,16 +801,18 @@ def forward(; symbols: forward, encode_image, touching `forward, encode_image`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5 (16 lines); hunks: -68,6 +68,7; -800,16 +801,18 @@ def forward(; symbols: forward, encode_image
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -68,6 +68,7 @@
+from vllm.utils.torch_utils import async_tensor_h2d
@@ -800,16 +801,18 @@ def forward(
-        max_grid_size = pids.max() + 1
+        # The ids are built from the grids above, so `h`/`w` bound them
+        # and the table size is known on the host.
+        max_grid_size = max(max(h, w) for _, h, w in flatten_image_grid_thw)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52827 - [MM] Keep more metadata tensors on CPU

- Link: https://github.com/vllm-project/vllm/pull/52827
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `deeeae75d0e4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 38 files, +148/-83, 592 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, _get_prompt_updates, touching `_get_mm_fields_config, _get_prompt_updates`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def _get_mm_fields_config(; symbols: _get_mm_fields_config, _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -279,7 +279,7 @@ def _get_mm_fields_config(
-            image_grid_thw=MultiModalFieldConfig.batched("image"),
+            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53106 - Reduce `AutoWeightsLoader` kwargs

- Link: https://github.com/vllm-project/vllm/pull/53106
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `1fe3a1571ac6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 84 files, +578/-569, 2465 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13 (24 lines); hunks: -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):; -934,18 +943,7 @@ def forward(; symbols: SiglipVisionModel, __init__, forward, load_weights, touching `SiglipVisionModel, __init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13 (24 lines); hunks: -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):; -934,18 +943,7 @@ def forward(; symbols: SiglipVisionModel, __init__, forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -887,7 +887,16 @@ class SiglipVisionModel(nn.Module):
-        }
+        },
+        # The SigLIP attention pooling head and packing pos embedding are
+        # present in the checkpoint but absent from this vision tower.
+        orig_to_new_substr={
+            "head.attention": None,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +11/-13
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53093 - [MM] Remove text components from ProcessorInputs

- Link: https://github.com/vllm-project/vllm/pull/53093
- Status/date: merged / 2026-08-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b00f475f09b7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 92 files, +220/-806, 2780 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -249,7 +249,6 @@ def _call_hf_processor(; -259,7 +258,7 @@ def _call_hf_processor(; symbols: _call_hf_processor, touching `_call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2 (3 lines); hunks: -249,7 +249,6 @@ def _call_hf_processor(; -259,7 +258,7 @@ def _call_hf_processor(; symbols: _call_hf_processor
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -249,7 +249,6 @@ def _call_hf_processor(
-        tok_kwargs: Mapping[str, object],
@@ -259,7 +258,7 @@ def _call_hf_processor(
-                dict(**mm_kwargs, **tok_kwargs),
+                mm_kwargs,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53275 - [MM] Simplify _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53275
- Status/date: merged / 2026-08-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0b19ebcacd0e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 90 files, +1810/-1668, 5614 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24 (53 lines); hunks: -244,32 +244,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main, touching `get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24 (53 lines); hunks: -244,32 +244,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _call_hf_processor, _apply_hf_processor_main
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -244,32 +244,37 @@ def get_dummy_mm_data(
-    def _call_hf_processor(
+    def _apply_hf_processor_main(
-        prompt: str,
-        mm_data: Mapping[str, object],
-        mm_kwargs: Mapping[str, object],
+        mm_items: MultiModalDataItems,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +29/-24
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54169 - [Mypy] Fix mypy typing for P models

- Link: https://github.com/vllm-project/vllm/pull/54169
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `784cac7c424d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +126/-45, 509 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14 (34 lines); hunks: -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):; -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(; symbols: __init__, fetch_position_embedding_lfu_cache, forward, touching `__init__, fetch_position_embedding_lfu_cache, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14 (34 lines); hunks: -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):; -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(; symbols: __init__, fetch_position_embedding_lfu_cache, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -412,8 +412,8 @@ def __init__(self, config: PretrainedConfig):
-        self.cache_position_embedding = dict()
-        self.cache_position_count = dict()
+        self.cache_position_embedding: dict[tuple[int, int], torch.Tensor] = {}
+        self.cache_position_count: dict[tuple[int, int], int] = {}
@@ -469,7 +469,7 @@ def fetch_position_embedding_lfu_cache(
-                key=self.cache_position_count.get,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-14
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55202 - [Perf] Ensure async h2d copies are pinned in more places

- Link: https://github.com/vllm-project/vllm/pull/55202
- Status/date: merged / 2026-09-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `8277c42e4c74`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +206/-73, 694 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5 (17 lines); hunks: -68,7 +68,7; -1136,10 +1136,17 @@ def encode_image(; symbols: encode_image, touching `encode_image`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5 (17 lines); hunks: -68,7 +68,7; -1136,10 +1136,17 @@ def encode_image(; symbols: encode_image
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -68,7 +68,7 @@
-from vllm.utils.torch_utils import async_tensor_h2d
+from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
@@ -1136,10 +1136,17 @@ def encode_image(
-        # Both are built on the host; stage them over non-blocking.
-        siglip_position_ids = torch.concat(siglip_position_ids, dim=0).to(
-            pixel_values.device, non_blocking=True
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +12/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52136 - [Docs] Add `pydocstyle` to the `ruff` rules

- Link: https://github.com/vllm-project/vllm/pull/52136
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `8c1557a79c53`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2002 files, +15050/-14295, 84301 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -99,7 +99,6 @@ def smart_resize(; -1015,14 +1014,14 @@ def compute_logits(; symbols: smart_resize, compute_logits, iter_mm_grid_thw, touching `smart_resize, compute_logits, iter_mm_grid_thw`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3 (5 lines); hunks: -99,7 +99,6 @@ def smart_resize(; -1015,14 +1014,14 @@ def compute_logits(; symbols: smart_resize, compute_logits, iter_mm_grid_thw
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -99,7 +99,6 @@ def smart_resize(
@@ -1015,14 +1014,14 @@ def compute_logits(
-        """
-        Iterate over multimodal features and yield grid information.
+        """Iterate over multimodal features and yield grid information.
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +2/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53610 - [MM] Further cleanup _apply_hf_processor_main

- Link: https://github.com/vllm-project/vllm/pull/53610
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0b9e018fb941`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 74 files, +1056/-1331, 4358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19 (39 lines); hunks: -243,36 +243,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main, _get_hf_mm_text, touching `get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19 (39 lines); hunks: -243,36 +243,37 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, PaddleOCRVLMultiModalProcessor, _apply_hf_processor_main, _get_hf_mm_text
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -243,36 +243,37 @@ def get_dummy_mm_data(
-    def _apply_hf_processor_main(
+    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
+        return self.dummy_inputs.get_dummy_text(mm_counts)
+    def _call_hf_processor(
-        mm_items: MultiModalDataItems,
-        hf_processor_mm_kwargs: Mapping[str, object],
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-19
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57576 - [Multimodal] Type dummy options per modality

- Link: https://github.com/vllm-project/vllm/pull/57576
- Status/date: merged / 2026-09-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `8a5cf5438728`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 93 files, +461/-720, 3441 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7 (11 lines); hunks: -32,7 +32,7; -223,19 +223,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, touching `get_dummy_mm_data`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7 (11 lines); hunks: -32,7 +32,7; -223,19 +223,16 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -32,7 +32,7 @@
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import MultiModalDummyOptions
@@ -223,19 +223,16 @@ def get_dummy_mm_data(
-        mm_options: Mapping[str, BaseDummyOptions],
+        mm_options: MultiModalDummyOptions,
-        num_images = mm_counts.get("image", 0)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +4/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #58550 - [Chore] Use Transformers v5 names and drop redundant processor `use_fast`

- Link: https://github.com/vllm-project/vllm/pull/58550
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `d881812500b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 218 files, +869/-813, 6698 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7 (14 lines); hunks: -23,7 +23,7; -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):; symbols: get_replacement, Projector, __init__, PaddleOCRImagePixelInputs, touching `get_replacement, Projector, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7 (14 lines); hunks: -23,7 +23,7; -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):; symbols: get_replacement, Projector, __init__, PaddleOCRImagePixelInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,7 @@
-from transformers import BaseImageProcessor, BatchFeature, PretrainedConfig
+from transformers import BaseImageProcessor, BatchFeature, PreTrainedConfig
@@ -318,8 +318,8 @@ def get_replacement(item_idx: int, image_processor):
-        text_config: PretrainedConfig,
-        vision_config: PretrainedConfig,
+        text_config: PreTrainedConfig,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +7/-7
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #60120 - [Refactor] Remove dead code multiple places

- Link: https://github.com/vllm-project/vllm/pull/60120
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `3709632ff294`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +0/-203, 312 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21 (21 lines); hunks: -455,27 +455,6 @@ def interpolate_pos_encoding(; symbols: interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward, touching `interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21 (21 lines); hunks: -455,27 +455,6 @@ def interpolate_pos_encoding(; symbols: interpolate_pos_encoding, fetch_position_embedding_lfu_cache, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -455,27 +455,6 @@ def interpolate_pos_encoding(
-    def fetch_position_embedding_lfu_cache(
-        self, embeddings: torch.Tensor, h: int, w: int, max_cache: int = 20
-    ):
-        grid = (h, w)
-        if grid in self.cache_position_embedding:
-            self.cache_position_count[grid] += 1
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-21
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61458 - [Perf][Model] Batch PaddleOCR-VL vision encoder and projector

- Link: https://github.com/vllm-project/vllm/pull/61458
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `3a5a6b11a3d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +48/-64, 185 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64 (112 lines); hunks: -258,28 +258,18 @@ def _call_hf_processor(; -347,12 +337,12 @@ def forward(; symbols: _call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config, forward, touching `_call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64 (112 lines); hunks: -258,28 +258,18 @@ def _call_hf_processor(; -347,12 +337,12 @@ def forward(; symbols: _call_hf_processor, _postprocess_hf_mm_data, _get_mm_fields_config, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -258,28 +258,18 @@ def _call_hf_processor(
-    def _postprocess_hf_mm_data(
-        self,
-        hf_data: Mapping[str, object],
-        hf_kwargs: Mapping[str, object],
-        processed_data: BatchFeature,
-    ) -> BatchFeature:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +48/-64
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #61302 - [Doc] Host model recipes in recipes/

- Link: https://github.com/vllm-project/vllm/pull/61302
- Status/date: merged / 2026-10-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`; associated commits `b51564864122`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 193 files, +44859/-6, 45089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0 (204 lines); hunks: -0,0 +1,204; `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0 (190 lines); hunks: -0,0 +1,190; `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0 (187 lines); hunks: -0,0 +1,187.
- Code diff details:
  - `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0 (204 lines); hunks: -0,0 +1,204
  - `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0 (190 lines); hunks: -0,0 +1,190
  - `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0 (187 lines); hunks: -0,0 +1,187
- Key code excerpts:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml
@@ -0,0 +1,204 @@
+meta:
+  title: "PaddleOCR-VL-1.5"
+  slug: "paddleocr-vl-1.5"
+  provider: "PaddlePaddle"
+  description: "PaddleOCR-VL-1.5 (0.9B) — next-gen compact VLM for document parsing; adds text spotting, seal recognition, and Tibetan/Bengali"
+  date_added: 2026-05-11
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -0,0 +1,190 @@
+meta:
+  title: "PaddleOCR-VL"
+  slug: "paddleocr-vl"
+  provider: "PaddlePaddle"
+  description: "PaddleOCR-VL (0.9B) — compact vision-language model for document parsing, OCR, tables, formulas, charts"
+  date_added: 2025-11-04
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml
@@ -0,0 +1,187 @@
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` added +204/-0; `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` added +190/-0; `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` added +187/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55485 - [MyPy][4/N] Fix mypy errors in medium-hard tests/ dirs

- Link: https://github.com/vllm-project/vllm/pull/55485
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_paddleocr_vl_mrope.py`; associated commits `cc8a41f32842`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1135/-674, 5375 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1 (4 lines); hunks: -42,7 +42,9 @@ class DummyConfig:; symbols: DummyConfig, make_model, touching `DummyConfig, make_model`; `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup, touching `get_warmup_keys, TritonKernelDispatcher, __call__`; `vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization, touching `_validate_tokens, apply_post_tokenization`; `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config, touching `EMABackpressureDetector, default_config`.
- Code diff details:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1 (4 lines); hunks: -42,7 +42,9 @@ class DummyConfig:; symbols: DummyConfig, make_model
  - `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0 (8 lines); hunks: -672,10 +672,18 @@ def get_warmup_keys(; symbols: get_warmup_keys, TritonKernelDispatcher, __call__, register_warmup
  - `vllm/renderers/params.py` modified +17/-3 (20 lines); hunks: -1,7 +1,7; -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None,...; symbols: _validate_tokens, apply_post_tokenization
  - `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3 (4 lines); hunks: -238,9 +238,7 @@ class EMABackpressureDetector(BackpressureDetector):; symbols: EMABackpressureDetector, default_config
  - `vllm/v1/metrics/ray_wrappers.py` modified +2/-1 (3 lines); hunks: -2,6 +2,7; -58,7 +59,7 @@ def _build_tags(self, *labels, **labelskwargs) -> dict[str, str]:; symbols: _build_tags, labels
- Key code excerpts:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -42,7 +42,9 @@ class DummyConfig:
-    model = object.__new__(PaddleOCRVLForConditionalGeneration)
+    model = object.__new__(
+        PaddleOCRVLForConditionalGeneration  # type: ignore[type-abstract]  # protocol attrs unset
+    )
diff -- vllm/model_executor/warmup/jit_warmup_triton_helper.py
@@ -672,10 +672,18 @@ def get_warmup_keys(
+    __name__: str
+    def get_warmup_keys(
+        self, *, vllm_config: Any | None = None, **kwargs: Any
+    ) -> list[TritonCompileKey]: ...
+    def compile(self, compile_key: TritonCompileKey) -> None: ...
diff -- vllm/renderers/params.py
@@ -1,7 +1,7 @@
-from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast
+from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload
@@ -554,6 +554,20 @@ def _validate_tokens(self, tokenizer: TokenizerLike | None, tokens: _S) -> _S:
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +3/-1
  - runtime: `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +8/-0; `vllm/renderers/params.py` modified +17/-3; `vllm/v1/kv_offload/tiering/backpressure.py` modified +1/-3; `vllm/v1/metrics/ray_wrappers.py` modified +2/-1; `vllm/assets/audio.py` modified +1/-1; `vllm/engine/protocol.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_paddleocr_vl_mrope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61838 - [Perf][Model] Support torch.compile for the PaddleOCR-VL vision encoder

- Link: https://github.com/vllm-project/vllm/pull/61838
- Status/date: merged / 2026-10-20
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `0ca531ba64c6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +49/-0, 70 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0 (13 lines); hunks: -31,6 +31,10; -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:; symbols: forward, SiglipEncoderLayer, __init__, touching `forward, SiglipEncoderLayer, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0 (13 lines); hunks: -31,6 +31,10; -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:; symbols: forward, SiglipEncoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -31,6 +31,10 @@
+from vllm.compilation.decorators import (
+    should_torch_compile_mm_encoder,
+    support_torch_compile,
+)
@@ -649,6 +653,15 @@ def forward(self, seqlen: int) -> torch.Tensor:
+@support_torch_compile(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +13/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65576 - [docker] Install AWS EFA in the main image; build DeepEP-EFA separately

- Link: https://github.com/vllm-project/vllm/pull/65576
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`, `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`; associated commits `1bd28e713bb9`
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

### PR #67297 - [Perf] Use `slots=True` on all internal dataclasses

- Link: https://github.com/vllm-project/vllm/pull/67297
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_paddleocr_vl_mrope.py`; associated commits `ce72586f8ade`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 526 files, +995/-966, 8539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2 (4 lines); hunks: -26,13 +26,13 @@ def _force_cpu_default_device():; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig, touching `_force_cpu_default_device, DummyVisionConfig, DummyConfig`; `vllm/entrypoints/pooling/types.py` modified +8/-8 (16 lines); hunks: -78,20 +78,20; -130,7 +130,7 @@ class PoolingServeContext(Generic[PoolingRequestT]):; symbols: ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext, OfflineInputsContext, touching `ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext`; `vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails, touching `__call__, PromptIndex, end`; `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6 (12 lines); hunks: -48,15 +48,15; -73,14 +73,14 @@ class VideoInput:; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput, touching `ImageInput, VideoInput, AudioInput`.
- Code diff details:
  - `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2 (4 lines); hunks: -26,13 +26,13 @@ def _force_cpu_default_device():; symbols: _force_cpu_default_device, DummyVisionConfig, DummyConfig
  - `vllm/entrypoints/pooling/types.py` modified +8/-8 (16 lines); hunks: -78,20 +78,20; -130,7 +130,7 @@ class PoolingServeContext(Generic[PoolingRequestT]):; symbols: ChunkedEmbeddingMetadata, LateChunkingSlot, PoolingServeContext, OfflineInputsContext
  - `vllm/multimodal/processing/processor.py` modified +7/-7 (14 lines); hunks: -89,7 +89,7 @@ def __call__(; -172,7 +172,7 @@ def end() -> PromptIndex:; symbols: __call__, PromptIndex, end, PromptUpdateDetails
  - `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6 (12 lines); hunks: -48,15 +48,15; -73,14 +73,14 @@ class VideoInput:; symbols: ImageInput, VideoInput, AudioInput, VideoAudioInput
  - `vllm/model_executor/kernels/mhc/tilelang_kernels.py` modified +5/-5 (10 lines); hunks: -1142,7 +1142,7 @@ def hc_head_fuse_tilelang(; -1289,7 +1289,7 @@ def __call__(; symbols: hc_head_fuse_tilelang, HcPrenormGemmTileLangKernel, CompileKey, __call__
- Key code excerpts:

```diff
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -26,13 +26,13 @@ def _force_cpu_default_device():
-@dataclass
+@dataclass(slots=True)
-@dataclass
+@dataclass(slots=True)
diff -- vllm/entrypoints/pooling/types.py
@@ -78,20 +78,20 @@
-@dataclass(kw_only=True)
+@dataclass(kw_only=True, slots=True)
-@dataclass
+@dataclass(slots=True)
-@dataclass(kw_only=True)
+@dataclass(kw_only=True, slots=True)
diff -- vllm/multimodal/processing/processor.py
@@ -89,7 +89,7 @@ def __call__(
-@dataclass
+@dataclass(slots=True)
```

- Extracted files (not manually reviewed):
  - tests: `tests/model_executor/test_paddleocr_vl_mrope.py` modified +2/-2
  - runtime: `vllm/entrypoints/pooling/types.py` modified +8/-8; `vllm/multimodal/processing/processor.py` modified +7/-7; `vllm/transformers_utils/processors/mimo_v2_omni.py` modified +6/-6; `vllm/model_executor/kernels/mhc/tilelang_kernels.py` modified +5/-5; `vllm/model_executor/warmup/jit_warmup_triton_helper.py` modified +5/-5; `vllm/models/deepseek_v4/nvidia/ops/sparse_attn_compress_cutedsl.py` modified +5/-5
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_paddleocr_vl_mrope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69087 - [Model] Migrate ERNIE 4.5 to Transformers backend

- Link: https://github.com/vllm-project/vllm/pull/69087
- Status/date: merged / 2026-11-23
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `d9bfe86b9fe1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +32/-76, 198 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16 (36 lines); hunks: -23,7 +23,14; -75,13 +82,12; symbols: get_placeholder_str, __init__, touching `get_placeholder_str, __init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16 (36 lines); hunks: -23,7 +23,14; -75,13 +82,12; symbols: get_placeholder_str, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -23,7 +23,14 @@
-from transformers import BaseImageProcessor, BatchFeature, PreTrainedConfig
+from transformers import (
+    AutoModel,
+    BaseImageProcessor,
+    BatchFeature,
+    PaddleOCRTextConfig,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +20/-16
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69975 - [Refactor] Remove dead code in models

- Link: https://github.com/vllm-project/vllm/pull/69975
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `848b88cdebd0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 18 files, +1/-432, 642 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -410,7 +410,6 @@ def __init__(self, config: PreTrainedConfig):
-        self.cache_position_embedding: dict[tuple[int, int], torch.Tensor] = {}
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #65894 - [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay

- Link: https://github.com/vllm-project/vllm/pull/65894
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`; associated commits `18936e9e24c7`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +17/-52, 128 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51 (67 lines); hunks: -4,7 +4,7 @@ meta:; -28,10 +28,14 @@ model:.
- Code diff details:
  - `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51 (67 lines); hunks: -4,7 +4,7 @@ meta:; -28,10 +28,14 @@ model:
- Key code excerpts:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -4,7 +4,7 @@ meta:
-  date_updated: 2026-04-17
+  date_updated: 2026-11-05
@@ -28,10 +28,14 @@ model:
+    optional: true
+    brand: NVIDIA
-    command: 'uv pip install -U "paddleocr[doc-parser]"'
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +16/-51
- Risk and verification: The matched documentation or recipe is in `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #70955 - [Feature][LoRA] Add SupportsLoRA and tower/connector LoRA for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/70955
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `f1e141970167`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +104/-46, 232 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45 (148 lines); hunks: -52,6 +52,7; -63,6 +64,7; symbols: __init__, forward, PaddleOCRImagePixelInputs, touching `__init__, forward, PaddleOCRImagePixelInputs`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45 (148 lines); hunks: -52,6 +52,7; -63,6 +64,7; symbols: __init__, forward, PaddleOCRImagePixelInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -52,6 +52,7 @@
+    ColumnParallelLinear,
@@ -63,6 +64,7 @@
+    MultiModalKwargsItem,
@@ -82,7 +84,13 @@
-from .interfaces import MultiModalEmbeddings, SupportsMRoPE, SupportsMultiModal
+from .interfaces import (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +103/-45
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72092 - [Refactor][Models] Remove dead code from modeling files

- Link: https://github.com/vllm-project/vllm/pull/72092
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b0372ea0b95e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 130 files, +54/-799, 2348 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1 (1 lines); hunks: -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -424,7 +424,6 @@ def __init__(self, config: PreTrainedConfig):
-        self.cache_position_count: dict[tuple[int, int], int] = {}
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/paddleocr_vl.py` modified +0/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/paddleocr_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #73811 - [Recipes] Drop --trust-remote-code from PaddleOCR-VL recipes

- Link: https://github.com/vllm-project/vllm/pull/73811
- Status/date: merged / 2026-12-17
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml`, `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml`; associated commits `20c2094c5ae9`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +0/-6, 48 patch lines available.

- `recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml` modified +0/-3 (3 lines); hunks: -18,7 +18,6 @@ model:; -116,7 +115,6 @@ guide: |
- `recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml` modified +0/-2 (2 lines); hunks: -19,7 +19,6 @@ model:; -106,7 +105,6 @@ guide: |
- `recipes/models/PaddlePaddle/PaddleOCR-VL.yaml` modified +0/-1 (1 lines); hunks: -17,7 +17,6 @@ model:

```diff
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.5.yaml
@@ -18,7 +18,6 @@ model:
-    - "--trust-remote-code"
@@ -116,7 +115,6 @@ guide: |
-    --trust-remote-code \
@@ -128,7 +126,6 @@ guide: |
-    --trust-remote-code \
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL-1.6.yaml
@@ -19,7 +19,6 @@ model:
-    - "--trust-remote-code"
@@ -106,7 +105,6 @@ guide: |
-    --trust-remote-code \
diff -- recipes/models/PaddlePaddle/PaddleOCR-VL.yaml
@@ -17,7 +17,6 @@ model:
-    - "--trust-remote-code"
```

### PR #74909 - [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder

- Link: https://github.com/vllm-project/vllm/pull/74909
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `a77e54fa180c`
- Generated inventory (not a manual audit): GitHub files API, 47 files, +636/-1054, 3062 patch lines available.

- `vllm/model_executor/models/paddleocr_vl.py` modified +8/-19 (27 lines); hunks: -38,10 +38,6; -51,6 +47,7; symbols: forward, SiglipEncoderLayer, __init__

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,10 +38,6 @@
-from vllm.compilation.decorators import (
-    should_torch_compile_mm_encoder,
-    support_torch_compile,
-)
@@ -51,6 +47,7 @@
+from vllm.model_executor.layers.layernorm import LayerNorm
```

### PR #49062 - [Bugfix][Model] Remove redundant all_gather_interleave in ViT split_qkv

- Link: https://github.com/vllm-project/vllm/pull/49062
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `4ac5868dad51`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +0/-59, 94 patch lines available.

- `vllm/model_executor/models/paddleocr_vl.py` modified +0/-29 (29 lines); hunks: -516,25 +516,6 @@ def forward(; -586,19 +567,9 @@ def __init__(; symbols: forward, all_gather_interleave, SiglipAttention, __init__

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -516,25 +516,6 @@ def forward(
-def all_gather_interleave(local_tensor: torch.Tensor, hidden_size: int, tp_size: int):
-    """All-gather the input tensor interleavely across model parallel group."""
-    import torch.distributed as dist
-    gathered_tensors = [torch.zeros_like(local_tensor) for _ in range(tp_size)]
-    dist.all_gather(
-        gathered_tensors, local_tensor, group=parallel_state.get_tp_group().device_group
```

### PR #74447 - [Perf][Model] Reuse vision RoPE tables and rotate Q/K in place for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/74447
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`; associated commits `3ab0e95d0e9c`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +78/-14, 182 patch lines available.

- `vllm/model_executor/models/paddleocr_vl.py` modified +45/-14 (59 lines); hunks: -38,6 +38,7; -76,6 +77,7; symbols: __init__, split_qkv, forward
- `tests/model_executor/test_paddleocr_vl_mrope.py` modified +33/-0 (33 lines); hunks: -4,16 +4,19; -210,3 +213,33 @@ def test_get_mrope_input_positions_image_at_start():; symbols: test_get_mrope_input_positions_image_at_start, test_paddleocr_vision_rope

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -38,6 +38,7 @@
+from vllm import _custom_ops as ops
@@ -76,6 +77,7 @@
+from vllm.platforms import current_platform
@@ -566,17 +568,7 @@ def __init__(
-        seq_len, bs, _ = qkv.shape
-        q, k, v = qkv.chunk(3, dim=2)
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -4,16 +4,19 @@
+from transformers import SiglipVisionConfig
+    SiglipEncoder,
+from vllm.platforms import current_platform
@@ -210,3 +213,33 @@ def test_get_mrope_input_positions_image_at_start():
+@torch.no_grad()
+def test_paddleocr_vision_rope(default_vllm_config, dist_init):
```

### PR #74223 - [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/74223
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_paddleocr_vl_mrope.py`, `vllm/model_executor/models/paddleocr_vl.py`; associated commits `e39b6b518780`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +684/-189, 1052 patch lines available.

- `vllm/model_executor/models/paddleocr_vl.py` modified +350/-183 (533 lines); hunks: -15,9 +15,9; -33,9 +33,6; symbols: smart_resize, forward, forward_packed, PaddleOCRImagePixelInputs
- `tests/model_executor/test_paddleocr_vl_mrope.py` modified +15/-6 (21 lines); hunks: -8,7 +8,7; -221,7 +221,8 @@ def test_paddleocr_vision_rope(default_vllm_config, dist_init):; symbols: test_paddleocr_vision_rope, run_encoder

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -15,9 +15,9 @@
-from collections.abc import Iterable, Iterator, Mapping, Sequence
+from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal
@@ -33,9 +33,6 @@
-from transformers.modeling_outputs import (
diff -- tests/model_executor/test_paddleocr_vl_mrope.py
@@ -8,7 +8,7 @@
-    SiglipEncoder,
+    SiglipVisionTransformer,
@@ -221,7 +221,8 @@ def test_paddleocr_vision_rope(default_vllm_config, dist_init):
-        encoder = SiglipEncoder(config)
+        vision = SiglipVisionTransformer(config)
+        encoder = vision.encoder
```

### PR #77158 - [MM][Perf] Capture exact encoder token budgets for PaddleOCR-VL

- Link: https://github.com/vllm-project/vllm/pull/77158
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/paddleocr_vl.py`; associated commits `b279cf7c8569`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +2/-2, 11 patch lines available.

- `vllm/model_executor/models/paddleocr_vl.py` modified +2/-2 (4 lines); hunks: -1275,8 +1275,8 @@ def prepare_encoder_cudagraph_capture_inputs(; symbols: prepare_encoder_cudagraph_capture_inputs

```diff
diff -- vllm/model_executor/models/paddleocr_vl.py
@@ -1275,8 +1275,8 @@ def prepare_encoder_cudagraph_capture_inputs(
-        per_item_output = (token_budget + max_batch_size - 1) // max_batch_size
-        grid_config = [(1, m, per_item_output * m) for _ in range(max_batch_size)]
+        # Capture the exact token budget; cu_seqlens is padded separately.
+        grid_config = [(1, m, token_budget * m)]
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
