# vLLM Nemotron Super Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `examples/pooling/embed/template/nemotron_embed_vl.jinja` | [#35297](https://github.com/vllm-project/vllm/pull/35297) |
| `examples/pooling/score/template/nemotron-rerank.jinja` | no retained PR matched this path |
| `examples/pooling/score/template/nemotron-vl-rerank.jinja` | [#35735](https://github.com/vllm-project/vllm/pull/35735) |
| `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` | [#68901](https://github.com/vllm-project/vllm/pull/68901) |
| `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml` | [#68901](https://github.com/vllm-project/vllm/pull/68901) |
| `recipes/models/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16.yaml` | no retained PR matched this path |
| `recipes/models/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16.yaml` | no retained PR matched this path |
| `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.yaml` | no retained PR matched this path |
| `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml` | [#62451](https://github.com/vllm-project/vllm/pull/62451) |
| `recipes/models/nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16.yaml` | no retained PR matched this path |
| `recipes/models/nvidia/NVIDIA-Nemotron-Nano-9B-v2.yaml` | no retained PR matched this path |
| `recipes/models/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml` | [#36803](https://github.com/vllm-project/vllm/pull/36803) |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml` | [#61955](https://github.com/vllm-project/vllm/pull/61955) |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8-ReplaySSM-align-MI355.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml` | [#36803](https://github.com/vllm-project/vllm/pull/36803) |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml` | [#61955](https://github.com/vllm-project/vllm/pull/61955) |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4-MI355.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4-ReplaySSM-align.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4-dgx-spark.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4-per-token.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml` | [#36803](https://github.com/vllm-project/vllm/pull/36803) |
| `tests/evals/gsm8k/configs/humming/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4-humming.yaml` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/models-h200-nemotron-3-super.txt` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/models-mi355-nemotron-3-super.txt` | no retained PR matched this path |
| `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml` | [#34725](https://github.com/vllm-project/vllm/pull/34725) |
| `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml` | [#34725](https://github.com/vllm-project/vllm/pull/34725) |
| `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-vllm-cutlass.yaml` | no retained PR matched this path |
| `tests/model_executor/test_nemotron_h_quantization.py` | [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `tests/models/language/generation/test_nemotron_dllm.py` | [#58387](https://github.com/vllm-project/vllm/pull/58387), [#68376](https://github.com/vllm-project/vllm/pull/68376), [#69143](https://github.com/vllm-project/vllm/pull/69143) |
| `tests/models/language/pooling_mteb_test/test_nemotron.py` | no retained PR matched this path |
| `tests/models/multimodal/generation/test_nemotron_parse.py` | [#30864](https://github.com/vllm-project/vllm/pull/30864), [#37407](https://github.com/vllm-project/vllm/pull/37407), [#42498](https://github.com/vllm-project/vllm/pull/42498), [#53020](https://github.com/vllm-project/vllm/pull/53020), [#59805](https://github.com/vllm-project/vllm/pull/59805), [#60272](https://github.com/vllm-project/vllm/pull/60272), [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `tests/models/multimodal/generation/test_nemotron_parse_35.py` | [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py` | [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` | [#35735](https://github.com/vllm-project/vllm/pull/35735), [#37613](https://github.com/vllm-project/vllm/pull/37613), [#57928](https://github.com/vllm-project/vllm/pull/57928), [#65875](https://github.com/vllm-project/vllm/pull/65875) |
| `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` | [#64282](https://github.com/vllm-project/vllm/pull/64282), [#64944](https://github.com/vllm-project/vllm/pull/64944) |
| `tests/models/multimodal/processing/test_nemotron_parse.py` | [#60500](https://github.com/vllm-project/vllm/pull/60500) |
| `tests/models/multimodal/processing/test_nemotron_parse_35.py` | [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `tests/models/multimodal/processing/test_nemotron_vl.py` | [#20349](https://github.com/vllm-project/vllm/pull/20349), [#22739](https://github.com/vllm-project/vllm/pull/22739), [#73407](https://github.com/vllm-project/vllm/pull/73407) |
| `tests/models/multimodal/test_nano_nemotron_vl.py` | [#41205](https://github.com/vllm-project/vllm/pull/41205), [#42244](https://github.com/vllm-project/vllm/pull/42244), [#50221](https://github.com/vllm-project/vllm/pull/50221), [#56398](https://github.com/vllm-project/vllm/pull/56398), [#56401](https://github.com/vllm-project/vllm/pull/56401), [#57924](https://github.com/vllm-project/vllm/pull/57924), [#61401](https://github.com/vllm-project/vllm/pull/61401), [#63218](https://github.com/vllm-project/vllm/pull/63218), [#65941](https://github.com/vllm-project/vllm/pull/65941), [#68776](https://github.com/vllm-project/vllm/pull/68776), [#68808](https://github.com/vllm-project/vllm/pull/68808), [#71870](https://github.com/vllm-project/vllm/pull/71870), ... (13 total) |
| `tests/models/test_nemotron_decision.py` | [#69723](https://github.com/vllm-project/vllm/pull/69723) |
| `tests/parser/engine/test_nemotron_v3.py` | [#45755](https://github.com/vllm-project/vllm/pull/45755) |
| `tests/reasoning/test_nemotron_v3_reasoning_parser.py` | [#36393](https://github.com/vllm-project/vllm/pull/36393), [#36635](https://github.com/vllm-project/vllm/pull/36635), [#39091](https://github.com/vllm-project/vllm/pull/39091), [#45755](https://github.com/vllm-project/vllm/pull/45755) |
| `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py` | [#68376](https://github.com/vllm-project/vllm/pull/68376) |
| `vllm/model_executor/models/nano_nemotron_vl.py` | [#23644](https://github.com/vllm-project/vllm/pull/23644), [#25708](https://github.com/vllm-project/vllm/pull/25708), [#26186](https://github.com/vllm-project/vllm/pull/26186), [#26269](https://github.com/vllm-project/vllm/pull/26269), [#27107](https://github.com/vllm-project/vllm/pull/27107), [#30864](https://github.com/vllm-project/vllm/pull/30864), [#32121](https://github.com/vllm-project/vllm/pull/32121), [#32682](https://github.com/vllm-project/vllm/pull/32682), [#35100](https://github.com/vllm-project/vllm/pull/35100), [#35539](https://github.com/vllm-project/vllm/pull/35539), [#35657](https://github.com/vllm-project/vllm/pull/35657), [#36808](https://github.com/vllm-project/vllm/pull/36808), ... (34 total) |
| `vllm/model_executor/models/nemotron.py` | [#6611](https://github.com/vllm-project/vllm/pull/6611), [#7611](https://github.com/vllm-project/vllm/pull/7611), [#46495](https://github.com/vllm-project/vllm/pull/46495) |
| `vllm/model_executor/models/nemotron3_5_transcribe.py` | [#64282](https://github.com/vllm-project/vllm/pull/64282), [#65520](https://github.com/vllm-project/vllm/pull/65520), [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` | [#64282](https://github.com/vllm-project/vllm/pull/64282), [#64944](https://github.com/vllm-project/vllm/pull/64944) |
| `vllm/model_executor/models/nemotron_decision.py` | [#69723](https://github.com/vllm-project/vllm/pull/69723) |
| `vllm/model_executor/models/nemotron_dllm.py` | [#58387](https://github.com/vllm-project/vllm/pull/58387), [#68376](https://github.com/vllm-project/vllm/pull/68376), [#68694](https://github.com/vllm-project/vllm/pull/68694) |
| `vllm/model_executor/models/nemotron_nas.py` | [#15008](https://github.com/vllm-project/vllm/pull/15008), [#18427](https://github.com/vllm-project/vllm/pull/18427), [#30795](https://github.com/vllm-project/vllm/pull/30795), [#69726](https://github.com/vllm-project/vllm/pull/69726) |
| `vllm/model_executor/models/nemotron_packed_layout.py` | [#69723](https://github.com/vllm-project/vllm/pull/69723) |
| `vllm/model_executor/models/nemotron_parse.py` | [#30864](https://github.com/vllm-project/vllm/pull/30864), [#33189](https://github.com/vllm-project/vllm/pull/33189), [#37407](https://github.com/vllm-project/vllm/pull/37407), [#37456](https://github.com/vllm-project/vllm/pull/37456), [#42641](https://github.com/vllm-project/vllm/pull/42641), [#53020](https://github.com/vllm-project/vllm/pull/53020), [#59805](https://github.com/vllm-project/vllm/pull/59805), [#60272](https://github.com/vllm-project/vllm/pull/60272), [#60500](https://github.com/vllm-project/vllm/pull/60500), [#74975](https://github.com/vllm-project/vllm/pull/74975) |
| `vllm/model_executor/models/nemotron_parse3_5.py` | [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `vllm/model_executor/models/nemotron_parse3_5_mtp.py` | [#61651](https://github.com/vllm-project/vllm/pull/61651) |
| `vllm/model_executor/models/nemotron_vl.py` | [#20349](https://github.com/vllm-project/vllm/pull/20349), [#22023](https://github.com/vllm-project/vllm/pull/22023), [#22739](https://github.com/vllm-project/vllm/pull/22739), [#35297](https://github.com/vllm-project/vllm/pull/35297), [#35735](https://github.com/vllm-project/vllm/pull/35735), [#36192](https://github.com/vllm-project/vllm/pull/36192), [#43581](https://github.com/vllm-project/vllm/pull/43581), [#57928](https://github.com/vllm-project/vllm/pull/57928), [#72039](https://github.com/vllm-project/vllm/pull/72039) |
| `vllm/models/nemotron_h/__init__.py` | [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `vllm/models/nemotron_h/common/__init__.py` | [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `vllm/models/nemotron_h/common/model.py` | [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `vllm/models/nemotron_h/common/mtp.py` | [#72757](https://github.com/vllm-project/vllm/pull/72757) |
| `vllm/parser/nemotron_v3.py` | [#45755](https://github.com/vllm-project/vllm/pull/45755) |
| `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py` | [#45755](https://github.com/vllm-project/vllm/pull/45755) |
| `vllm/transformers_utils/configs/nemotron3_5_transcribe.py` | [#64282](https://github.com/vllm-project/vllm/pull/64282) |
| `vllm/transformers_utils/processors/nano_nemotron_vl.py` | [#36808](https://github.com/vllm-project/vllm/pull/36808), [#37903](https://github.com/vllm-project/vllm/pull/37903), [#38538](https://github.com/vllm-project/vllm/pull/38538), [#38655](https://github.com/vllm-project/vllm/pull/38655), [#40283](https://github.com/vllm-project/vllm/pull/40283), [#57924](https://github.com/vllm-project/vllm/pull/57924), [#65941](https://github.com/vllm-project/vllm/pull/65941), [#68776](https://github.com/vllm-project/vllm/pull/68776), [#68808](https://github.com/vllm-project/vllm/pull/68808) |
| `vllm/transformers_utils/processors/nemotron_vl.py` | [#57928](https://github.com/vllm-project/vllm/pull/57928), [#73407](https://github.com/vllm-project/vllm/pull/73407) |

## PR Coverage Summary

- Git timeline checked through [0e94d321cae6](https://github.com/vllm-project/vllm/commit/0e94d321cae600b177156c72d74fcf8dc887780a) on 2026-12-26
- Git-traced PRs: 85
- Extra PRs preserved from existing docs: 35
- Total PRs in this document: 120
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2024-07-26 | [#6611](https://github.com/vllm-project/vllm/pull/6611) | merged | [Model] Support Nemotron models (Nemotron-3, Nemotron-4, Minitron) | `vllm/model_executor/models/nemotron.py`, `vllm/transformers_utils/configs/nemotron.py` |
| 2024-08-16 | [#7611](https://github.com/vllm-project/vllm/pull/7611) | merged | [Model] Align nemotron config with final HF state and fix lm-eval-small | `vllm/transformers_utils/configs/nemotron.py`, `vllm/model_executor/models/nemotron.py` |
| 2025-03-31 | [#15008](https://github.com/vllm-project/vllm/pull/15008) | merged | [Model] Update support for NemotronNAS models | `vllm/model_executor/models/nemotron_nas.py` |
| 2025-05-26 | [#18427](https://github.com/vllm-project/vllm/pull/18427) | merged | [Model] Add support for YARN in NemotronNAS models | `vllm/model_executor/models/nemotron_nas.py` |
| 2025-06-05 | [#18863](https://github.com/vllm-project/vllm/pull/18863) | merged | [Model] NemotronH support | `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py` |
| 2025-06-06 | [#19249](https://github.com/vllm-project/vllm/pull/19249) | merged | [Model] Optimize nemotron_h implementation | `vllm/model_executor/models/nemotron_h.py` |
| 2025-07-17 | [#20349](https://github.com/vllm-project/vllm/pull/20349) | merged | [VLM] Add Nemotron-Nano-VL-8B-V1 support | `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/transformers_utils/configs/nemotron.py` |
| 2025-08-11 | [#22349](https://github.com/vllm-project/vllm/pull/22349) | merged | [Model] NemotronH Support | `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py` |
| 2025-08-13 | [#22739](https://github.com/vllm-project/vllm/pull/22739) | merged | [Bugfix] Fix Nemotron VL image processing | `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py` |
| 2025-08-19 | [#22023](https://github.com/vllm-project/vllm/pull/22023) | merged | Migrate InternVLImagePixelInputs (in nemotron_vl.py) to TensorSchema | `vllm/model_executor/models/nemotron_vl.py` |
| 2025-09-10 | [#23644](https://github.com/vllm-project/vllm/pull/23644) | merged | Support for NemotronH Nano VLM | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2025-09-25 | [#25708](https://github.com/vllm-project/vllm/pull/25708) | merged | [Model] rename NemotronH_Nano_VL -> NemotronH_Nano_VL_V2 | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2025-09-26 | [#22980](https://github.com/vllm-project/vllm/pull/22980) | merged | EVS Support (Video tokens pruning) | `vllm/multimodal/evs.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py` |
| 2025-10-04 | [#26186](https://github.com/vllm-project/vllm/pull/26186) | merged | Fix issue of using only the part of video frame [Nemotron Nano] | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2025-10-06 | [#26269](https://github.com/vllm-project/vllm/pull/26269) | merged | [Model] EVS support for nano_nemotron_vl | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2025-10-20 | [#27107](https://github.com/vllm-project/vllm/pull/27107) | merged | Nemotron Nano V2 VL + EVS Video Support | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2025-10-23 | [#25863](https://github.com/vllm-project/vllm/pull/25863) | merged | [Model] Add MoE support for NemotronH | `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py` |
| 2025-11-04 | [#27968](https://github.com/vllm-project/vllm/pull/27968) | merged | [Model][Bugfix] fix pipeline parallelism support for NemotronH | `vllm/model_executor/models/nemotron_h.py` |
| 2025-12-17 | [#30795](https://github.com/vllm-project/vllm/pull/30795) | merged | Fix nemotron_nas intermediate_size computation | `vllm/model_executor/models/nemotron_nas.py` |
| 2025-12-31 | [#31539](https://github.com/vllm-project/vllm/pull/31539) | merged | Add get_expert_mapping to NemotronHModel (for LoRA support) | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-05 | [#30864](https://github.com/vllm-project/vllm/pull/30864) | merged | [Model] Nemotron Parse 1.1 Support | `vllm/model_executor/models/nemotron_parse.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-01-06 | [#31807](https://github.com/vllm-project/vllm/pull/31807) | merged | [NemotronH] Use ReplicatedLinear for fc1_latent_proj | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-07 | [#31898](https://github.com/vllm-project/vllm/pull/31898) | merged | Enable quantized attention in NemotronH models | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-19 | [#30802](https://github.com/vllm-project/vllm/pull/30802) | merged | Add support for LoRA adapters in Nemotron-H models | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-19 | [#32121](https://github.com/vllm-project/vllm/pull/32121) | merged | support dynamic resolution image encoding for Nemotron Nano VL | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-01-21 | [#32682](https://github.com/vllm-project/vllm/pull/32682) | merged | [Bugfix] Fix Nemotron-Nano-v2-vlm static resolution | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-01-27 | [#32265](https://github.com/vllm-project/vllm/pull/32265) | merged | [LoRA][Spec Decode] Support LoRA for Nemotron-H MTP models | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-27 | [#32549](https://github.com/vllm-project/vllm/pull/32549) | merged | Support heterogeneous NemotronHPuzzle model | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-29 | [#32669](https://github.com/vllm-project/vllm/pull/32669) | merged | Bugfix: Pass router logits dtype in nemotron shared experts | `vllm/model_executor/models/nemotron_h.py` |
| 2026-01-29 | [#33189](https://github.com/vllm-project/vllm/pull/33189) | merged | [Misc][Build] Lazy load cv2 in nemotron_parse.py | `vllm/model_executor/models/nemotron_parse.py` |
| 2026-02-02 | [#32790](https://github.com/vllm-project/vllm/pull/32790) | merged | [MoE] Enable Shared/Routed Overlap For Latent MoE (Nemotron-H) | `vllm/model_executor/models/nemotron_h.py` |
| 2026-02-12 | [#33506](https://github.com/vllm-project/vllm/pull/33506) | merged | [Kernel] Support Flashinfer trtllm fused MoE non gated FP8 & NVFP4 | `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py`, `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py` |
| 2026-02-16 | [#34582](https://github.com/vllm-project/vllm/pull/34582) | merged | [NemotronH] Do not force router to run in fp32 | `vllm/model_executor/models/nemotron_h.py` |
| 2026-02-18 | [#34725](https://github.com/vllm-project/vllm/pull/34725) | merged | [Bugfix] Fix NVFP4 TRTLLM MoE non-gated support; add gsm8k for Nemotron-3-Nano FP8+NVFP4 | `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml`, `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` |
| 2026-02-19 | [#34808](https://github.com/vllm-project/vllm/pull/34808) | merged | Revert "[NemotronH] Do not force router to run in fp32 (#34582)" | `vllm/model_executor/models/nemotron_h.py` |
| 2026-02-24 | [#33726](https://github.com/vllm-project/vllm/pull/33726) | merged | [Model][Spec Decode] Nemotron-H MTP and Mamba Speculative Decoding Support | `vllm/model_executor/models/nemotron_h_mtp.py`, `vllm/transformers_utils/configs/nemotron_h.py`, `vllm/model_executor/models/nemotron_h.py` |
| 2026-02-26 | [#35297](https://github.com/vllm-project/vllm/pull/35297) | merged | [Model] Add nvidia/llama-nemotron-embed-vl-1b-v2 multimodal embedding model | `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/embed/template/nemotron_embed_vl.jinja` |
| 2026-02-26 | [#35396](https://github.com/vllm-project/vllm/pull/35396) | merged | Nemotron: use per-layer config in NemotronHMLPDecoderLayer for heterogeneous models | `vllm/model_executor/models/nemotron_h.py` |
| 2026-02-27 | [#35100](https://github.com/vllm-project/vllm/pull/35100) | merged | Support parakeet as audio encoder for nemotron-nano-vl | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-03-03 | [#35735](https://github.com/vllm-project/vllm/pull/35735) | merged | [Model] Add support for nvidia/llama-nemotron-rerank-vl-1b-v2 | `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/score/template/nemotron-vl-rerank.jinja` |
| 2026-03-04 | [#35539](https://github.com/vllm-project/vllm/pull/35539) | merged | Support Audio Extraction from MP4 Video for Nemotron Nano VL | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-03-06 | [#36192](https://github.com/vllm-project/vllm/pull/36192) | merged | [Security] Respect user trust_remote_code setting in NemotronVL and KimiK25 | `vllm/model_executor/models/nemotron_vl.py` |
| 2026-03-08 | [#35657](https://github.com/vllm-project/vllm/pull/35657) | merged | [Model] Nano Nemotron VL - fast media preprocessing | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-03-09 | [#36393](https://github.com/vllm-project/vllm/pull/36393) | merged | add nemotron v3 reasoning parser | `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/reasoning/__init__.py` |
| 2026-03-11 | [#36635](https://github.com/vllm-project/vllm/pull/36635) | merged | [NemotronH] Small fix reasoning parser | `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py` |
| 2026-03-18 | [#37456](https://github.com/vllm-project/vllm/pull/37456) | merged | [Model] Remove unnecessary processor definition for Nemotron Parse | `vllm/transformers_utils/processors/nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-03-19 | [#36808](https://github.com/vllm-project/vllm/pull/36808) | merged | Support temporal compression for Nemotron-3-VL videos | `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-03-19 | [#37407](https://github.com/vllm-project/vllm/pull/37407) | merged | [Bugfix] Fix Nemotron Parse loading | `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-03-20 | [#37613](https://github.com/vllm-project/vllm/pull/37613) | merged | [ROCm][CI] Fix accuracy for llama-nemotron-vl pooling tests | `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` |
| 2026-03-22 | [#37803](https://github.com/vllm-project/vllm/pull/37803) | merged | Enable `NemotronHPuzzle` + `NemotronHMTP` | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-03-24 | [#36803](https://github.com/vllm-project/vllm/pull/36803) | merged | [Test] E2E Nemotron-3-Super tests | `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml` |
| 2026-03-24 | [#37903](https://github.com/vllm-project/vllm/pull/37903) | merged | nano_nemotron_vl: suppress readonly torch.from_numpy() warning in image and video resize paths | `vllm/transformers_utils/processors/nano_nemotron_vl.py` |
| 2026-03-26 | [#38018](https://github.com/vllm-project/vllm/pull/38018) | merged | [Model] Use helper function to run MM processors with token inputs (where applicable) | `vllm/transformers_utils/processors/pixtral.py`, `vllm/transformers_utils/processors/voxtral.py`, `vllm/multimodal/processing/processor.py` |
| 2026-03-30 | [#38567](https://github.com/vllm-project/vllm/pull/38567) | merged | Restore non-hf processor path for Nano-Nemotron-VL (bypass `call_hf_processor_mm_only`) - fixes #38018 | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-04-03 | [#38655](https://github.com/vllm-project/vllm/pull/38655) | merged | Fix Nano Nemotron VL regressions | `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py` |
| 2026-04-05 | [#39029](https://github.com/vllm-project/vllm/pull/39029) | merged | nano_nemotron_vl: fix tensor device mismatch exception when video profiling | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-04-07 | [#38727](https://github.com/vllm-project/vllm/pull/38727) | merged | nano-nemotron-vl: get_mm_max_tokens_per_item for audio, video, image == seq_len | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-04-09 | [#38538](https://github.com/vllm-project/vllm/pull/38538) | merged | nemotron-nano-vl: Allow `use_audio_in_video` to be passed at `vllm serve` time | `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py` |
| 2026-04-10 | [#37580](https://github.com/vllm-project/vllm/pull/37580) | merged | Nemotron Nano VL: Streamline pixel shuffle | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-04-15 | [#39901](https://github.com/vllm-project/vllm/pull/39901) | merged | FIX: support language_model.backbone naming in NemotronH Nano VL quantization config | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-04-19 | [#40283](https://github.com/vllm-project/vllm/pull/40283) | merged | Optimize nemotron VL image/video preprocessing | `vllm/transformers_utils/processors/nano_nemotron_vl.py` |
| 2026-04-24 | [#40724](https://github.com/vllm-project/vllm/pull/40724) | merged | Fix Nano Nemotron VL static image inputs | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-05-04 | [#41205](https://github.com/vllm-project/vllm/pull/41205) | merged | Fix Nano Nemotron text-only weight loading | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-05-11 | [#42244](https://github.com/vllm-project/vllm/pull/42244) | merged | Avoid silent weights corruption when loading Nemotron Nano VL with reusable-buffer loaders like runai distributed streaming | `vllm/model_executor/models/nano_nemotron_vl.py`, `tests/models/multimodal/test_nano_nemotron_vl.py` |
| 2026-05-13 | [#42498](https://github.com/vllm-project/vllm/pull/42498) | merged | [CI] Re-enable Nemotron Parse parity test and switch testing to nemotron-parse v1.2 | `tests/models/multimodal/generation/test_nemotron_parse.py` |
| 2026-05-14 | [#42641](https://github.com/vllm-project/vllm/pull/42641) | merged | [Bugfix] Fix LM detection for Nemotron Parse | `vllm/model_executor/models/nemotron_parse.py` |
| 2026-05-18 | [#41233](https://github.com/vllm-project/vllm/pull/41233) | merged | [Bugfix][Hybrid][NemotronH] Fix mamba_cache_mode=all + speculative decoding crash | `vllm/model_executor/layers/mamba/mamba_mixer2.py`, `vllm/model_executor/models/config.py`, `tests/v1/attention/test_mamba_update_block_table.py` |
| 2026-05-20 | [#43130](https://github.com/vllm-project/vllm/pull/43130) | merged | [Spec Decode] Support non-MTP speculation for NemotronH | `vllm/model_executor/models/nemotron_h.py` |
| 2026-05-26 | [#42124](https://github.com/vllm-project/vllm/pull/42124) | merged | Add LM head quantization support for ModelOpt | `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py` |
| 2026-05-28 | [#43581](https://github.com/vllm-project/vllm/pull/43581) | merged | [Model][Bugfix] Rename weight_mapper to hf_to_vllm_mapper in LlamaNemotronVL pooling models | `vllm/model_executor/models/nemotron_vl.py` |
| 2026-06-05 | [#43167](https://github.com/vllm-project/vllm/pull/43167) | merged | Remove KV cache scale boilerplate from model weight loading methods | `tests/model_executor/test_eagle_quantization.py`, `vllm/model_executor/models/gpt_oss.py`, `vllm/model_executor/layers/quantization/kv_cache.py` |
| 2026-06-08 | [#41184](https://github.com/vllm-project/vllm/pull/41184) | merged | [MoE Refactor] FusedMoE/MoERunner inversion refactor | `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/layers/fused_moe/routed_experts.py`, `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` |
| 2026-06-10 | [#39091](https://github.com/vllm-project/vllm/pull/39091) | merged | [Bugfix][Reasoning] Nemotron V3: surface reasoning as content when thinking is unterminated | `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/parser/abstract_parser.py` |
| 2026-06-11 | [#45128](https://github.com/vllm-project/vllm/pull/45128) | merged | [Model] Remove InternLMForCausalLM registry alias | `tests/models/registry.py`, `vllm/model_executor/models/registry.py`, `docs/models/supported_models.md` |
| 2026-06-16 | [#45755](https://github.com/vllm-project/vllm/pull/45755) | merged | [Frontend] [Parser] Migrate Nemotron V3 to streaming parser engine | `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py`, `tests/parser/engine/test_nemotron_v3.py` |
| 2026-06-18 | [#42727](https://github.com/vllm-project/vllm/pull/42727) | merged | fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config | `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py` |
| 2026-06-24 | [#46495](https://github.com/vllm-project/vllm/pull/46495) | merged | [Bugfix] Fix NemotronLayerNorm1P hardcoded cuda device type | `vllm/model_executor/models/nemotron.py` |
| 2026-07-07 | [#47440](https://github.com/vllm-project/vllm/pull/47440) | merged | fix: ensure no double load of lm head in nemotron mtp | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-07-25 | [#49781](https://github.com/vllm-project/vllm/pull/49781) | merged | [Docs] Fix confusing docstring indentation in nemotron_h.py | `vllm/model_executor/models/nemotron_h.py` |
| 2026-08-13 | [#50221](https://github.com/vllm-project/vllm/pull/50221) | merged | fix(security): enforce audio decode duration limit in NanoNemotronVL | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-08-24 | [#53121](https://github.com/vllm-project/vllm/pull/53121) | merged | Add MTP support for Nemotron VL models | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-08-31 | [#53790](https://github.com/vllm-project/vllm/pull/53790) | merged | [Bugfix] NemotronHMTP: add hf_to_vllm_mapper so quant exclusions reach the MTP draft | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-09-10 | [#54574](https://github.com/vllm-project/vllm/pull/54574) | merged | [Feature][Spec Decode] MTP with separate (possibly quantized) lm head for nemotron | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-09-12 | [#56398](https://github.com/vllm-project/vllm/pull/56398) | merged | [Nano-Nemotron] Fix Nano-Nemotron precomputed multimodal embeddings | `vllm/model_executor/models/nano_nemotron_vl.py`, `tests/models/multimodal/test_nano_nemotron_vl.py` |
| 2026-09-12 | [#56401](https://github.com/vllm-project/vllm/pull/56401) | merged | [Bugfix] Initialize data parser in Nano-Nemotron audio test | `tests/models/multimodal/test_nano_nemotron_vl.py` |
| 2026-09-15 | [#52301](https://github.com/vllm-project/vllm/pull/52301) | merged | [Perf][Nemotron] Skip redundant latent-MoE all-reduce at TP>1 (~13% decode win) | `vllm/model_executor/models/nemotron_h.py` |
| 2026-09-16 | [#56231](https://github.com/vllm-project/vllm/pull/56231) | merged | [LoRA][Nemotron] Add LoRA support for Nemotron VL models (for the language model only) | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-09-29 | [#57928](https://github.com/vllm-project/vllm/pull/57928) | merged | [MM] Enable device normalization for Llama Nemotron VL Embed/Rerank | `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/transformers_utils/processors/nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py` |
| 2026-10-01 | [#53020](https://github.com/vllm-project/vllm/pull/53020) | merged | [Bugfix] Tie lm_head.weight for Nemotron Parse when checkpoint omits it | `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-10-02 | [#59805](https://github.com/vllm-project/vllm/pull/59805) | merged | Revert "[Bugfix] Tie lm_head.weight for Nemotron Parse when checkpoint omits it" (#53020) | `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-10-08 | [#60272](https://github.com/vllm-project/vllm/pull/60272) | merged | [Bugfix] Reland #53020: tie lm_head.weight for Nemotron Parse when checkpoint omits it | `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-10-13 | [#61401](https://github.com/vllm-project/vllm/pull/61401) | merged | [Bugfix] Load and apply Nemotron Super final vision LayerNorm | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-10-14 | [#60500](https://github.com/vllm-project/vllm/pull/60500) | merged | [Perf][Nemotron-Parse] Do image rescale/normalize on the device | `tests/models/multimodal/processing/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py` |
| 2026-10-16 | [#61955](https://github.com/vllm-project/vllm/pull/61955) | merged | [CI][AMD] Move 17 test groups from MI300 to MI355 and test large DeepSeek/Nemotron evals on AITER | `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml`, `.buildkite/test_areas/models_multimodal.yaml` |
| 2026-10-21 | [#61651](https://github.com/vllm-project/vllm/pull/61651) | merged | [Model] Add Nemotron Parse 3.5 serving and MTP support | `vllm/model_executor/models/nemotron_parse3_5.py`, `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py`, `tests/models/multimodal/generation/test_nemotron_parse_35.py` |
| 2026-10-22 | [#62451](https://github.com/vllm-project/vllm/pull/62451) | merged | [Doc][Recipe] Use renamed Mamba prefix flag in Nemotron-3.5-Super-VL FP8 | `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml` |
| 2026-10-28 | [#64282](https://github.com/vllm-project/vllm/pull/64282) | merged | [Model] Add Nemotron-3.5-Transcribe | `vllm/model_executor/models/nemotron3_5_transcribe_audio.py`, `vllm/model_executor/models/nemotron3_5_transcribe.py`, `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` |
| 2026-10-29 | [#63218](https://github.com/vllm-project/vllm/pull/63218) | merged | [Bugfix] Default Nemotron Omni mamba_ssm_cache_dtype to float32 | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/config.py` |
| 2026-10-29 | [#64506](https://github.com/vllm-project/vllm/pull/64506) | merged | [Bugfix][Model] Nemotron 3.5 Super VL: support the native transformers config | `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-10-29 | [#57924](https://github.com/vllm-project/vllm/pull/57924) | merged | [MM] Move Nemotron VL image normalization to device | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-11-02 | [#64944](https://github.com/vllm-project/vllm/pull/64944) | merged | [Model] Nemotron-3.5-Transcribe: pack the audio tower's valid frames for MMEncoderAttention | `vllm/model_executor/models/nemotron3_5_transcribe_audio.py`, `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` |
| 2026-11-05 | [#65875](https://github.com/vllm-project/vllm/pull/65875) | merged | [Bugfix][CI] Fix duplicate max_num_seqs in Llama Nemotron VL pooling test | `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` |
| 2026-11-17 | [#65941](https://github.com/vllm-project/vllm/pull/65941) | merged | [MM] Nemotron VL: resize images and video frames on the GPU with CV-CUDA | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-11-17 | [#58387](https://github.com/vllm-project/vllm/pull/58387) | merged | [Model] Add NemotronLabsDiffusion support with tri-mode inference | `vllm/model_executor/models/nemotron_dllm.py`, `tests/models/language/generation/test_nemotron_dllm.py` |
| 2026-11-18 | [#68153](https://github.com/vllm-project/vllm/pull/68153) | merged | [Spec Decode] Pass multimodal embeddings to NemotronH MTP | `vllm/model_executor/models/nemotron_h_mtp.py` |
| 2026-11-18 | [#68376](https://github.com/vllm-project/vllm/pull/68376) | merged | [Bugfix] Fix GPU sync check failures in NemotronLabsDiffusion | `vllm/model_executor/models/nemotron_dllm.py`, `tests/models/language/generation/test_nemotron_dllm.py`, `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py` |
| 2026-11-19 | [#68694](https://github.com/vllm-project/vllm/pull/68694) | merged | [ROCm][Bugfix] Avoid torch 2.13 Inductor gather bug in Nemotron diffusion sampler | `vllm/model_executor/models/nemotron_dllm.py` |
| 2026-11-24 | [#68808](https://github.com/vllm-project/vllm/pull/68808) | merged | [Rust Frontend] Serve Nemotron VL and Omni multimodal inputs | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py` |
| 2026-11-24 | [#68901](https://github.com/vllm-project/vllm/pull/68901) | merged | [Recipes][XPU] Add validated 8192-token context defaults for some Qwen, Nemotron-3-Nano, and GPT-OSS models on Arc Pro B60/B70 | `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml`, `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` |
| 2026-11-25 | [#68776](https://github.com/vllm-project/vllm/pull/68776) | merged | [Bugfix][Multimodal] Nemotron 3.5 Super VL: size video frames from the image processor config | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-11-25 | [#69726](https://github.com/vllm-project/vllm/pull/69726) | merged | [Model] Decouple `nemotron_nas` from llama | `vllm/model_executor/models/nemotron_nas.py` |
| 2026-11-28 | [#69143](https://github.com/vllm-project/vllm/pull/69143) | merged | [Bugfix] Defer Nemotron diffusion prompt logprobs until first token output | `tests/models/language/generation/test_nemotron_dllm.py`, `vllm/model_executor/models/config.py` |
| 2026-12-05 | [#65520](https://github.com/vllm-project/vllm/pull/65520) | merged | [Model] Nemotron-3.5-Transcribe: support ReplaySSM | `vllm/model_executor/models/nemotron3_5_transcribe.py` |
| 2026-12-07 | [#72008](https://github.com/vllm-project/vllm/pull/72008) | merged | [Bugfix] Nemotron VL: build the vision final LayerNorm when the config enables it | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-12-09 | [#69723](https://github.com/vllm-project/vllm/pull/69723) | merged | [Model] Add NemotronForDecision: bidirectional decision reads, one per question or packed | `tests/models/test_nemotron_decision.py`, `vllm/model_executor/models/nemotron_decision.py`, `vllm/model_executor/models/nemotron_packed_layout.py` |
| 2026-12-10 | [#72039](https://github.com/vllm-project/vllm/pull/72039) | merged | [Multimodal][CUDA Graph] Add encoder CUDA graph support for Llama-3.1-Nemotron-Nano-VL | `vllm/model_executor/models/nemotron_vl.py` |
| 2026-12-10 | [#72757](https://github.com/vllm-project/vllm/pull/72757) | merged | [Model Refactoring] Move Nemotron-H to vllm/models/nemotron_h/ | `vllm/models/nemotron_h/common/mtp.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/models/nemotron_h/__init__.py` |
| 2026-12-11 | [#71870](https://github.com/vllm-project/vllm/pull/71870) | merged | [Model] Nemotron VL: load quantized vision tower and projector | `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py` |
| 2026-12-11 | [#73407](https://github.com/vllm-project/vllm/pull/73407) | merged | [Bugfix][MM] Match HF image tiling for Eagle2.5-VL and Llama-Nemotron-Nano-VL | `vllm/transformers_utils/processors/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py` |
| 2026-12-22 | [#74975](https://github.com/vllm-project/vllm/pull/74975) | merged | [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse | `vllm/model_executor/models/nemotron_parse.py` |

## Per-PR Diff Audit Cards

### PR #6611 - [Model] Support Nemotron models (Nemotron-3, Nemotron-4, Minitron)

- Link: https://github.com/vllm-project/vllm/pull/6611
- Status/date: merged / 2024-07-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/6611 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron.py`, `vllm/transformers_utils/configs/nemotron.py`; associated commits `07278c37ddd8`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +776/-1, 847 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Support Nemotron models (Nemotron-3, Nemotron-4, Minitron)"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron.py`, `vllm/transformers_utils/configs/nemotron.py`; technical summary: Covers "[Model] Support Nemotron models (Nemotron-3, Nemotron-4, Minitron)"; the main implementation surface is `vllm/model_executor/models/nemotron.py`, `vllm/transformers_utils/configs/nemotron.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron.py` added +531/-0 (531 lines); hunks: -0,0 +1,531; symbols: _cast_if_autocast_enabled, NemotronLayerNorm1P, __init__, forward, touching `_cast_if_autocast_enabled, NemotronLayerNorm1P, __init__`; `vllm/transformers_utils/configs/nemotron.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: NemotronConfig, to, __init__, _rope_scaling_validation, touching `NemotronConfig, to, __init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron.py` added +531/-0 (531 lines); hunks: -0,0 +1,531; symbols: _cast_if_autocast_enabled, NemotronLayerNorm1P, __init__, forward
  - `vllm/transformers_utils/configs/nemotron.py` added +209/-0 (209 lines); hunks: -0,0 +1,209; symbols: NemotronConfig, to, __init__, _rope_scaling_validation
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron.py
@@ -0,0 +1,531 @@
+# coding=utf-8
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
diff -- vllm/transformers_utils/configs/nemotron.py
@@ -0,0 +1,209 @@
+# coding=utf-8
+# Copyright 2024 HuggingFace Inc. team. All rights reserved.
+# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron.py` added +531/-0; `vllm/transformers_utils/configs/nemotron.py` added +209/-0
- Risk and verification: Runtime changes concentrate in `.buildkite/lm-eval-harness/configs/Minitron-4B-Base.yaml`, `.buildkite/lm-eval-harness/configs/models-small.txt`, `vllm/model_executor/layers/activation.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #7611 - [Model] Align nemotron config with final HF state and fix lm-eval-small

- Link: https://github.com/vllm-project/vllm/pull/7611
- Status/date: merged / 2024-08-16
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/7611 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the reque...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron.py`, `vllm/transformers_utils/configs/nemotron.py`; associated commits `44f26a946645`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +29/-35, 181 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Align nemotron config with final HF state and fix lm-eval-small"; model line: Nemotron Super; category: bug fix; main diff: `vllm/transformers_utils/configs/nemotron.py`, `vllm/model_executor/models/nemotron.py`; technical summary: Covers "[Model] Align nemotron config with final HF state and fix lm-eval-small"; the main implementation surface is `vllm/transformers_utils/configs/nemotron.py`, `vllm/model_executor/models/nemotron.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/configs/nemotron.py` modified +18/-24 (42 lines); hunks: -35,20 +35,20 @@ class NemotronConfig(PretrainedConfig):; -63,38 +63,33 @@ class NemotronConfig(PretrainedConfig):; symbols: NemotronConfig, __init__, touching `NemotronConfig, __init__`; `vllm/model_executor/models/nemotron.py` modified +3/-3 (6 lines); hunks: -53,7 +53,7; -161,7 +161,7 @@ def __init__(; symbols: _cast_if_autocast_enabled, __init__, touching `_cast_if_autocast_enabled, __init__`.
- Code diff details:
  - `vllm/transformers_utils/configs/nemotron.py` modified +18/-24 (42 lines); hunks: -35,20 +35,20 @@ class NemotronConfig(PretrainedConfig):; -63,38 +63,33 @@ class NemotronConfig(PretrainedConfig):; symbols: NemotronConfig, __init__
  - `vllm/model_executor/models/nemotron.py` modified +3/-3 (6 lines); hunks: -53,7 +53,7; -161,7 +161,7 @@ def __init__(; symbols: _cast_if_autocast_enabled, __init__
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/configs/nemotron.py
@@ -35,20 +35,20 @@ class NemotronConfig(PretrainedConfig):
-        vocab_size (`int`, *optional*, defaults to 32000):
+        vocab_size (`int`, *optional*, defaults to 256000):
-        hidden_size (`int`, *optional*, defaults to 4096):
+        hidden_size (`int`, *optional*, defaults to 6144):
-        intermediate_size (`int`, *optional*, defaults to 11008):
+        intermediate_size (`int`, *optional*, defaults to 24576):
diff -- vllm/model_executor/models/nemotron.py
@@ -53,7 +53,7 @@
-# - Adds a rotary_percent to RoPE
+# - Adds a partial_rotary_factor to RoPE
@@ -161,7 +161,7 @@ def __init__(
-        self.rotary_percent = config.rope_percent
+        self.partial_rotary_factor = config.partial_rotary_factor
@@ -187,7 +187,7 @@ def __init__(
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/configs/nemotron.py` modified +18/-24; `vllm/model_executor/models/nemotron.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `.buildkite/lm-eval-harness/configs/Minitron-4B-Base-FP8.yaml`, `.buildkite/lm-eval-harness/configs/models-small.txt`, `vllm/model_executor/layers/rotary_embedding.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15008 - [Model] Update support for NemotronNAS models

- Link: https://github.com/vllm-project/vllm/pull/15008
- Status/date: merged / 2025-03-31
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/15008 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_nas.py`; associated commits `3aa2b6a63714`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +524/-133, 764 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Update support for NemotronNAS models"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_nas.py`; technical summary: Covers "[Model] Update support for NemotronNAS models"; the main implementation surface is `vllm/model_executor/models/nemotron_nas.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_nas.py` added +454/-0 (454 lines); hunks: -0,0 +1,454; symbols: _ffn_mult_to_intermediate_size, _find_multiple, DeciLMDecoderLayer, __init__, touching `_ffn_mult_to_intermediate_size, _find_multiple, DeciLMDecoderLayer`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_nas.py` added +454/-0 (454 lines); hunks: -0,0 +1,454; symbols: _ffn_mult_to_intermediate_size, _find_multiple, DeciLMDecoderLayer, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_nas.py
@@ -0,0 +1,454 @@
+# SPDX-License-Identifier: Apache-2.0
+# Adapted from
+# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
+# Copyright 2023 The vLLM team.
+# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
+#
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_nas.py` added +454/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #18427 - [Model] Add support for YARN in NemotronNAS models

- Link: https://github.com/vllm-project/vllm/pull/18427
- Status/date: merged / 2025-05-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/18427 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_nas.py`; associated commits `6d68030f1cac`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +67/-16, 129 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Add support for YARN in NemotronNAS models"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_nas.py`; technical summary: Covers "[Model] Add support for YARN in NemotronNAS models"; the main implementation surface is `vllm/model_executor/models/nemotron_nas.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_nas.py` modified +46/-2 (48 lines); hunks: -23,18 +23,20; -62,6 +64,48 @@ def _find_multiple(n: int, k: int) -> int:; symbols: _find_multiple, DeciLMAttention, __init__, _init_rotary_emb, touching `_find_multiple, DeciLMAttention, __init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_nas.py` modified +46/-2 (48 lines); hunks: -23,18 +23,20; -62,6 +64,48 @@ def _find_multiple(n: int, k: int) -> int:; symbols: _find_multiple, DeciLMAttention, __init__, _init_rotary_emb
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_nas.py
@@ -23,18 +23,20 @@
-from typing import Optional, Union
+from typing import Any, Optional, Union
+from vllm.attention import AttentionType
+from vllm.model_executor.layers.rotary_embedding import get_rope
@@ -62,6 +64,48 @@ def _find_multiple(n: int, k: int) -> int:
+class DeciLMAttention(LlamaAttention):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_nas.py` modified +46/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/llama.py`, `vllm/model_executor/models/nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18863 - [Model] NemotronH support

- Link: https://github.com/vllm-project/vllm/pull/18863
- Status/date: merged / 2025-06-05
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/18863 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; associated commits `cb6d572e85a3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +829/-0, 866 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] NemotronH support"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; technical summary: Covers "[Model] NemotronH support"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` added +565/-0 (565 lines); hunks: -0,0 +1,565; symbols: NemotronHMLP, __init__, forward, NemotronHMLPDecoderLayer, touching `NemotronHMLP, __init__, forward`; `vllm/transformers_utils/configs/nemotron_h.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: NemotronHConfig, to, __init__, layers_block_type, touching `NemotronHConfig, to, __init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` added +565/-0 (565 lines); hunks: -0,0 +1,565; symbols: NemotronHMLP, __init__, forward, NemotronHMLPDecoderLayer
  - `vllm/transformers_utils/configs/nemotron_h.py` added +258/-0 (258 lines); hunks: -0,0 +1,258; symbols: NemotronHConfig, to, __init__, layers_block_type
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -0,0 +1,565 @@
+# SPDX-License-Identifier: Apache-2.0
+# Adapted from https://github.com/vllm-project/vllm/blob/94d8ec8d2bcb4ec55e33022b313c7e978edf05e1/vllm/model_executor/models/bamba.py
+# Copyright 2024 HuggingFace Inc. team. All rights reserved.
+# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
diff -- vllm/transformers_utils/configs/nemotron_h.py
@@ -0,0 +1,258 @@
+# SPDX-License-Identifier: Apache-2.0
+# Copyright 2024 HuggingFace Inc. team. All rights reserved.
+# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` added +565/-0; `vllm/transformers_utils/configs/nemotron_h.py` added +258/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19249 - [Model] Optimize nemotron_h implementation

- Link: https://github.com/vllm-project/vllm/pull/19249
- Status/date: merged / 2025-06-06
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/19249 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `7661e92ef85e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +16/-8, 88 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Optimize nemotron_h implementation"; model line: Nemotron Super; category: performance/backend optimization; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[Model] Optimize nemotron_h implementation"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +16/-8 (24 lines); hunks: -1,4 +1,5; -29,7 +30,7; symbols: __init__, NemotronHForCausalLM, touching `__init__, NemotronHForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +16/-8 (24 lines); hunks: -1,4 +1,5; -29,7 +30,7; symbols: __init__, NemotronHForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -1,4 +1,5 @@
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
@@ -29,7 +30,7 @@
-from vllm.model_executor.layers.linear import (MergedColumnParallelLinear,
+from vllm.model_executor.layers.linear import (ColumnParallelLinear,
@@ -63,19 +64,22 @@ def __init__(
+        prefix: str = "",
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +16/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20349 - [VLM] Add Nemotron-Nano-VL-8B-V1 support

- Link: https://github.com/vllm-project/vllm/pull/20349
- Status/date: merged / 2025-07-17
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/20349 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`, `vllm/transformers_utils/configs/nemotron.py`; associated commits `4ef00b5caca4`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +701/-3, 837 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM] Add Nemotron-Nano-VL-8B-V1 support"; model line: Nemotron Super; category: docs/tests/CI; main diff: `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/transformers_utils/configs/nemotron.py`; technical summary: Covers "[VLM] Add Nemotron-Nano-VL-8B-V1 support"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/transformers_utils/configs/nemotron.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: NemotronVLProcessor, __init__, image_token_id, _preprocess_image, touching `NemotronVLProcessor, __init__, image_token_id`; `tests/models/multimodal/processing/test_nemotron_vl.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: _get_expected_num_patches, _run_check, test_processor_override, touching `_get_expected_num_patches, _run_check, test_processor_override`; `vllm/transformers_utils/configs/nemotron.py` modified +1/-1 (2 lines); hunks: -202,4 +202,4 @@ def _rope_scaling_validation(self):; symbols: _rope_scaling_validation, touching `_rope_scaling_validation`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` added +505/-0 (505 lines); hunks: -0,0 +1,505; symbols: NemotronVLProcessor, __init__, image_token_id, _preprocess_image
  - `tests/models/multimodal/processing/test_nemotron_vl.py` added +134/-0 (134 lines); hunks: -0,0 +1,134; symbols: _get_expected_num_patches, _run_check, test_processor_override
  - `vllm/transformers_utils/configs/nemotron.py` modified +1/-1 (2 lines); hunks: -202,4 +202,4 @@ def _rope_scaling_validation(self):; symbols: _rope_scaling_validation
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -0,0 +1,505 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# adapted from https://huggingface.co/OpenGVLab/InternVL2-4B/blob/main/modeling_internvl_chat.py
+# --------------------------------------------------------
+# InternVL
+# Copyright (c) 2023 OpenGVLab
diff -- tests/models/multimodal/processing/test_nemotron_vl.py
@@ -0,0 +1,134 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for Nemotron-Nano-VL's multimodal preprocessing kwargs."""
+from collections.abc import Mapping
+from typing import Optional
+import pytest
diff -- vllm/transformers_utils/configs/nemotron.py
@@ -202,4 +202,4 @@ def _rope_scaling_validation(self):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` added +505/-0; `vllm/transformers_utils/configs/nemotron.py` modified +1/-1
  - tests: `tests/models/multimodal/processing/test_nemotron_vl.py` added +134/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_common.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22349 - [Model] NemotronH Support

- Link: https://github.com/vllm-project/vllm/pull/22349
- Status/date: merged / 2025-08-11
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/22349 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; associated commits `14a5d903ab82`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +23/-7, 91 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] NemotronH Support"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; technical summary: Covers "[Model] NemotronH Support"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +21/-5 (26 lines); hunks: -64,20 +64,32 @@ class NemotronHMLP(nn.Module):; -110,6 +122,7 @@ def __init__(; symbols: NemotronHMLP, __init__, touching `NemotronHMLP, __init__`; `vllm/transformers_utils/configs/nemotron_h.py` modified +2/-2 (4 lines); hunks: -151,7 +151,7 @@ def __init__(; -194,7 +194,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +21/-5 (26 lines); hunks: -64,20 +64,32 @@ class NemotronHMLP(nn.Module):; -110,6 +122,7 @@ def __init__(; symbols: NemotronHMLP, __init__
  - `vllm/transformers_utils/configs/nemotron_h.py` modified +2/-2 (4 lines); hunks: -151,7 +151,7 @@ def __init__(; -194,7 +194,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -64,20 +64,32 @@ class NemotronHMLP(nn.Module):
+        layer_idx: int,
+        hybrid_override_pattern = config.hybrid_override_pattern
+        mlp_index = hybrid_override_pattern[:layer_idx + 1].count("-") - 1
+        if isinstance(config.intermediate_size, list):
+            if len(config.intermediate_size) == 1:
+                intermediate_size = config.intermediate_size[0]
diff -- vllm/transformers_utils/configs/nemotron_h.py
@@ -151,7 +151,7 @@ def __init__(
-        attention_head_dim=128,
+        head_dim=128,
@@ -194,7 +194,7 @@ def __init__(
-        self.attention_head_dim = attention_head_dim
+        self.head_dim = head_dim
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +21/-5; `vllm/transformers_utils/configs/nemotron_h.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22739 - [Bugfix] Fix Nemotron VL image processing

- Link: https://github.com/vllm-project/vllm/pull/22739
- Status/date: merged / 2025-08-13
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/22739 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`; associated commits `a01e0018b50f`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +190/-4, 234 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix Nemotron VL image processing"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`; technical summary: Covers "[Bugfix] Fix Nemotron VL image processing"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`, `tests/models/multimodal/processing/test_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` modified +186/-0 (186 lines); hunks: -13,6 +13,7; -27,6 +28,7; symbols: build_transform, find_closest_aspect_ratio, calculate_nemotron_vl_targets, dynamic_preprocess_nemotron_vl, touching `build_transform, find_closest_aspect_ratio, calculate_nemotron_vl_targets`; `tests/models/multimodal/processing/test_nemotron_vl.py` modified +4/-4 (8 lines); hunks: -23,15 +23,15 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches, touching `_get_expected_num_patches`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +186/-0 (186 lines); hunks: -13,6 +13,7; -27,6 +28,7; symbols: build_transform, find_closest_aspect_ratio, calculate_nemotron_vl_targets, dynamic_preprocess_nemotron_vl
  - `tests/models/multimodal/processing/test_nemotron_vl.py` modified +4/-4 (8 lines); hunks: -23,15 +23,15 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -13,6 +13,7 @@
+import torchvision.transforms as T
@@ -27,6 +28,7 @@
+from vllm.multimodal.image import convert_image_mode
@@ -44,6 +46,146 @@
+def build_transform(input_size: int):
+    return T.Compose([
diff -- tests/models/multimodal/processing/test_nemotron_vl.py
@@ -23,15 +23,15 @@ def _get_expected_num_patches(
-    from vllm.model_executor.models.internvl import (
-        calculate_internvl_targets, get_internvl_target_ratios)
+    from vllm.model_executor.models.nemotron_vl import (
+        calculate_nemotron_vl_targets, get_nemotron_vl_target_ratios)
-    blocks, _, _ = calculate_internvl_targets(
+    blocks, _, _ = calculate_nemotron_vl_targets(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +186/-0
  - tests: `tests/models/multimodal/processing/test_nemotron_vl.py` modified +4/-4
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/processing/test_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22023 - Migrate InternVLImagePixelInputs (in nemotron_vl.py) to TensorSchema

- Link: https://github.com/vllm-project/vllm/pull/22023
- Status/date: merged / 2025-08-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/22023 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_vl.py`; associated commits `e75f34226161`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +5/-23, 43 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Migrate InternVLImagePixelInputs (in nemotron_vl.py) to TensorSchema"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_vl.py`; technical summary: Covers "Migrate InternVLImagePixelInputs (in nemotron_vl.py) to TensorSchema"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` modified +5/-23 (28 lines); hunks: -458,27 +458,6 @@ def extract_feature(self, pixel_values: torch.Tensor) -> to...; -516,9 +495,12 @@ def _parse_and_validate_image_input(; symbols: extract_feature, _validate_pixel_values, _validate_shape, _parse_and_validate_image_input, touching `extract_feature, _validate_pixel_values, _validate_shape`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +5/-23 (28 lines); hunks: -458,27 +458,6 @@ def extract_feature(self, pixel_values: torch.Tensor) -> to...; -516,9 +495,12 @@ def _parse_and_validate_image_input(; symbols: extract_feature, _validate_pixel_values, _validate_shape, _parse_and_validate_image_input
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -458,27 +458,6 @@ def extract_feature(self, pixel_values: torch.Tensor) -> torch.Tensor:
-    def _validate_pixel_values(self, data: torch.Tensor) -> torch.Tensor:
-        #use force_image_size to get image_size
-        h = w = self.config.force_image_size
-        expected_dims = (3, h, w)
-        def _validate_shape(d: torch.Tensor):
-            actual_dims = tuple(d.shape)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +5/-23
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23644 - Support for NemotronH Nano VLM

- Link: https://github.com/vllm-project/vllm/pull/23644
- Status/date: merged / 2025-09-10
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/23644 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `72d30108a0fe`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +1400/-1, 1423 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support for NemotronH Nano VLM"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Support for NemotronH Nano VLM"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` added +1395/-0 (1395 lines); hunks: -0,0 +1,1395; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImageEmbeddinInputs, NanoNemotronVLVideoPixelInputs, NanoNemotronVLVideoEmbeddingInputs, touching `NanoNemotronVLImagePixelInputs, NanoNemotronVLImageEmbeddinInputs, NanoNemotronVLVideoPixelInputs`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` added +1395/-0 (1395 lines); hunks: -0,0 +1,1395; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImageEmbeddinInputs, NanoNemotronVLVideoPixelInputs, NanoNemotronVLVideoEmbeddingInputs
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -0,0 +1,1395 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# --------------------------------------------------------
+# Adapted from
+# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/internvl.py
+# under Apache-2.0 License
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` added +1395/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25708 - [Model] rename NemotronH_Nano_VL -> NemotronH_Nano_VL_V2

- Link: https://github.com/vllm-project/vllm/pull/25708
- Status/date: merged / 2025-09-25
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/25708 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `57329a8c013c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +6/-6, 47 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] rename NemotronH_Nano_VL -> NemotronH_Nano_VL_V2"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "[Model] rename NemotronH_Nano_VL -> NemotronH_Nano_VL_V2"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +4/-4 (8 lines); hunks: -869,8 +869,8 @@ def get_dummy_mm_data(; -1249,7 +1249,7 @@ def print_architecture(self,; symbols: get_dummy_mm_data, NemotronH_Nano_VL, NemotronH_Nano_VL_V2, get_placeholder_str, touching `get_dummy_mm_data, NemotronH_Nano_VL, NemotronH_Nano_VL_V2`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +4/-4 (8 lines); hunks: -869,8 +869,8 @@ def get_dummy_mm_data(; -1249,7 +1249,7 @@ def print_architecture(self,; symbols: get_dummy_mm_data, NemotronH_Nano_VL, NemotronH_Nano_VL_V2, get_placeholder_str
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -869,8 +869,8 @@ def get_dummy_mm_data(
-class NemotronH_Nano_VL(nn.Module, HasInnerState, IsHybrid,
-                        SupportsMultiModal):
+class NemotronH_Nano_VL_V2(nn.Module, HasInnerState, IsHybrid,
+                           SupportsMultiModal):
@@ -1249,7 +1249,7 @@ def print_architecture(self,
-            print("NemotronH_Nano_VL Model Architecture")
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +4/-4
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22980 - EVS Support (Video tokens pruning)

- Link: https://github.com/vllm-project/vllm/pull/22980
- Status/date: merged / 2025-09-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/22980 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +783/-39, 1076 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "EVS Support (Video tokens pruning)"; model line: Nemotron Super; category: docs/tests/CI; main diff: `vllm/multimodal/evs.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`; technical summary: Covers "EVS Support (Video tokens pruning)"; the main implementation surface is `vllm/multimodal/evs.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `tests/models/multimodal/generation/test_qwen2_5_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/multimodal/evs.py` added +273/-0 (273 lines); hunks: -0,0 +1,273; symbols: compute_retained_tokens_count, compute_retention_mask, compute_mrope_for_media, recompute_mrope_positions, touching `compute_retained_tokens_count, compute_retention_mask, compute_mrope_for_media`; `vllm/model_executor/models/qwen2_5_vl.py` modified +226/-12 (238 lines); hunks: -25,9 +25,9; -58,15 +58,22; symbols: Qwen2_5_VLImagePixelInputs, Qwen2_5_VLImageEmbeddingInputs, Qwen2_5_VLVideoPixelInputs, Qwen2_5_VLVideoEmbeddingInputs, touching `Qwen2_5_VLImagePixelInputs, Qwen2_5_VLImageEmbeddingInputs, Qwen2_5_VLVideoPixelInputs`; `tests/models/multimodal/generation/test_qwen2_5_vl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: qwen2_5_vl_chat_template, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos, touching `qwen2_5_vl_chat_template, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos`; `vllm/model_executor/models/interfaces.py` modified +55/-0 (55 lines); hunks: -115,6 +115,42 @@ def get_input_embeddings(; -142,6 +178,25 @@ def supports_multimodal_encoder_tp_data(; symbols: get_input_embeddings, SupportsMultiModalPruning, recompute_mrope_positions, supports_multimodal, touching `get_input_embeddings, SupportsMultiModalPruning, recompute_mrope_positions`.
- Code diff details:
  - `vllm/multimodal/evs.py` added +273/-0 (273 lines); hunks: -0,0 +1,273; symbols: compute_retained_tokens_count, compute_retention_mask, compute_mrope_for_media, recompute_mrope_positions
  - `vllm/model_executor/models/qwen2_5_vl.py` modified +226/-12 (238 lines); hunks: -25,9 +25,9; -58,15 +58,22; symbols: Qwen2_5_VLImagePixelInputs, Qwen2_5_VLImageEmbeddingInputs, Qwen2_5_VLVideoPixelInputs, Qwen2_5_VLVideoEmbeddingInputs
  - `tests/models/multimodal/generation/test_qwen2_5_vl.py` added +132/-0 (132 lines); hunks: -0,0 +1,132; symbols: qwen2_5_vl_chat_template, test_qwen2_5_vl_evs_functionality, test_qwen2_5_vl_evs_batched_videos
  - `vllm/model_executor/models/interfaces.py` modified +55/-0 (55 lines); hunks: -115,6 +115,42 @@ def get_input_embeddings(; -142,6 +178,25 @@ def supports_multimodal_encoder_tp_data(; symbols: get_input_embeddings, SupportsMultiModalPruning, recompute_mrope_positions, supports_multimodal
  - `vllm/config/multimodal.py` modified +9/-0 (9 lines); hunks: -78,6 +78,11 @@ class MultiModalConfig:; -118,3 +123,7 @@ def merge_mm_processor_kwargs(; symbols: MultiModalConfig, compute_hash, merge_mm_processor_kwargs, is_multimodal_pruning_enabled
- Key code excerpts:

```diff
diff -- vllm/multimodal/evs.py
@@ -0,0 +1,273 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+#
+# NVIDIA CORPORATION and its licensors retain all intellectual property
+# and proprietary rights in and to this software, related documentation
diff -- vllm/model_executor/models/qwen2_5_vl.py
@@ -25,9 +25,9 @@
-from collections.abc import Iterable, Mapping
+from collections.abc import Iterable, Mapping, Sequence
-from typing import Annotated, Callable, Literal, Optional, Union
+from typing import Annotated, Any, Callable, Literal, Optional, Union
@@ -58,15 +58,22 @@
-from vllm.multimodal.inputs import MultiModalFieldConfig
diff -- tests/models/multimodal/generation/test_qwen2_5_vl.py
@@ -0,0 +1,132 @@
```

- Reviewed files:
  - runtime: `vllm/multimodal/evs.py` added +273/-0; `vllm/model_executor/models/qwen2_5_vl.py` modified +226/-12; `vllm/model_executor/models/interfaces.py` modified +55/-0; `vllm/config/multimodal.py` modified +9/-0; `vllm/v1/worker/gpu_model_runner.py` modified +67/-16; `vllm/config/model.py` modified +16/-11
  - tests: `tests/models/multimodal/generation/test_qwen2_5_vl.py` added +132/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_qwen2_5_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26186 - Fix issue of using only the part of video frame [Nemotron Nano]

- Link: https://github.com/vllm-project/vllm/pull/26186
- Status/date: merged / 2025-10-04
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/26186 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `5a05f2660370`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix issue of using only the part of video frame [Nemotron Nano]"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Fix issue of using only the part of video frame [Nemotron Nano]"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +1/-1 (2 lines); hunks: -208,7 +208,7 @@ def video_to_pixel_values(; symbols: video_to_pixel_values, touching `video_to_pixel_values`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +1/-1 (2 lines); hunks: -208,7 +208,7 @@ def video_to_pixel_values(; symbols: video_to_pixel_values
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -208,7 +208,7 @@ def video_to_pixel_values(
-        frames_tensors.append(pil_frame[0])
+        frames_tensors.append(pil_frame[-1])
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26269 - [Model] EVS support for nano_nemotron_vl

- Link: https://github.com/vllm-project/vllm/pull/26269
- Status/date: merged / 2025-10-06
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/26269 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `b8f603cebe39`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +224/-31, 447 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] EVS support for nano_nemotron_vl"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "[Model] EVS support for nano_nemotron_vl"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +207/-19 (226 lines); hunks: -30,6 +30,7; -44,6 +45,10; symbols: __init__, supports_video, _preprocess_video, get_image_repl, touching `__init__, supports_video, _preprocess_video`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +207/-19 (226 lines); hunks: -30,6 +30,7; -44,6 +45,10; symbols: __init__, supports_video, _preprocess_video, get_image_repl
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -30,6 +30,7 @@
+    SupportsMultiModalPruning,
@@ -44,6 +45,10 @@
+from vllm.multimodal.evs import (
+    compute_retained_tokens_count,
+    compute_retention_mask,
+)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +207/-19
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/qwen2_5_vl.py`, `vllm/multimodal/evs.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27107 - Nemotron Nano V2 VL + EVS Video Support

- Link: https://github.com/vllm-project/vllm/pull/27107
- Status/date: merged / 2025-10-20
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/27107 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `e93ff6c8b92b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +316/-105, 771 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Nemotron Nano V2 VL + EVS Video Support"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Nemotron Nano V2 VL + EVS Video Support"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +266/-49 (315 lines); hunks: -14,14 +14,15; -53,12 +54,14; symbols: NanoNemotronVLVideoPixelInputs, NanoNemotronVLVideoEmbeddingInputs, video_to_pixel_values, input_conditioner, touching `NanoNemotronVLVideoPixelInputs, NanoNemotronVLVideoEmbeddingInputs, video_to_pixel_values`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +266/-49 (315 lines); hunks: -14,14 +14,15; -53,12 +54,14; symbols: NanoNemotronVLVideoPixelInputs, NanoNemotronVLVideoEmbeddingInputs, video_to_pixel_values, input_conditioner
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -14,14 +14,15 @@
+import regex as re
-from vllm.config.multimodal import BaseDummyOptions
+from vllm.config.multimodal import BaseDummyOptions, VideoDummyOptions
@@ -53,12 +54,14 @@
+    VideoItem,
+    MultiModalDataParser,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +266/-49
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/radio.py`, `vllm/multimodal/profiling.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25863 - [Model] Add MoE support for NemotronH

- Link: https://github.com/vllm-project/vllm/pull/25863
- Status/date: merged / 2025-10-23
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/25863 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; associated commits `61089465a610`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +413/-39, 765 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Add MoE support for NemotronH"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`; technical summary: Covers "[Model] Add MoE support for NemotronH"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`, `vllm/transformers_utils/configs/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +329/-27 (356 lines); hunks: -18,21 +18,27; -54,16 +60,19; symbols: NemotronHMLP, __init__, forward, NemotronHMoE, touching `NemotronHMLP, __init__, forward`; `vllm/transformers_utils/configs/nemotron_h.py` modified +20/-0 (20 lines); hunks: -185,6 +185,15 @@ def __init__(; -241,6 +250,15 @@ def __init__(; symbols: __init__, layers_block_type, touching `__init__, layers_block_type`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +329/-27 (356 lines); hunks: -18,21 +18,27; -54,16 +60,19; symbols: NemotronHMLP, __init__, forward, NemotronHMoE
  - `vllm/transformers_utils/configs/nemotron_h.py` modified +20/-0 (20 lines); hunks: -185,6 +185,15 @@ def __init__(; -241,6 +250,15 @@ def __init__(; symbols: __init__, layers_block_type
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -18,21 +18,27 @@
-from collections.abc import Iterable
+import typing
+from collections.abc import Callable, Iterable
-from vllm.distributed import get_tensor_model_parallel_world_size
+from vllm.config.parallel import ParallelConfig
+from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
diff -- vllm/transformers_utils/configs/nemotron_h.py
@@ -185,6 +185,15 @@ def __init__(
+        n_routed_experts=8,
+        n_shared_experts=1,
+        moe_intermediate_size=7688,
+        moe_shared_expert_intermediate_size=7688,
+        num_experts_per_tok=2,
+        routed_scaling_factor=1.0,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +329/-27; `vllm/transformers_utils/configs/nemotron_h.py` modified +20/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/layers/fused_moe/config.py`, `vllm/model_executor/layers/fused_moe/fused_moe.py`, `vllm/model_executor/layers/fused_moe/layer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27968 - [Model][Bugfix] fix pipeline parallelism support for NemotronH

- Link: https://github.com/vllm-project/vllm/pull/27968
- Status/date: merged / 2025-11-04
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/27968 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `77f8001f5330`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +13/-5, 67 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model][Bugfix] fix pipeline parallelism support for NemotronH"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[Model][Bugfix] fix pipeline parallelism support for NemotronH"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +13/-5 (18 lines); hunks: -20,6 +20,7; -549,7 +550,7 @@ def get_layer(prefix: str):; symbols: get_layer, forward, load_weights, touching `get_layer, forward, load_weights`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +13/-5 (18 lines); hunks: -20,6 +20,7; -549,7 +550,7 @@ def get_layer(prefix: str):; symbols: get_layer, forward, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -20,6 +20,7 @@
+from itertools import islice
@@ -549,7 +550,7 @@ def get_layer(prefix: str):
-        self.make_empty_intmd_tensors = make_empty_intermediate_tensors_factory(
+        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
@@ -564,7 +565,7 @@ def forward(
-    ) -> torch.Tensor:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +13/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30795 - Fix nemotron_nas intermediate_size computation

- Link: https://github.com/vllm-project/vllm/pull/30795
- Status/date: merged / 2025-12-17
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/30795 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_nas.py`; associated commits `f5db6385a19b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +7/-4, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix nemotron_nas intermediate_size computation"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_nas.py`; technical summary: Covers "Fix nemotron_nas intermediate_size computation"; the main implementation surface is `vllm/model_executor/models/nemotron_nas.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_nas.py` modified +7/-4 (11 lines); hunks: -169,10 +169,13 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_nas.py` modified +7/-4 (11 lines); hunks: -169,10 +169,13 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_nas.py
@@ -169,10 +169,13 @@ def __init__(
-            ffn_mult = block_config.ffn.ffn_mult
-            intermediate_size = _ffn_mult_to_intermediate_size(
-                ffn_mult, config.hidden_size
-            )
+            if hasattr(block_config.ffn, "ffn_mult"):
+                ffn_mult = block_config.ffn.ffn_mult
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_nas.py` modified +7/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31539 - Add get_expert_mapping to NemotronHModel (for LoRA support)

- Link: https://github.com/vllm-project/vllm/pull/31539
- Status/date: merged / 2025-12-31
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/31539 Get "https://api.github.com/repos/vllm-project/vllm/pulls/31539": EOF`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `108a2728f74d`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +14/-10, 38 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add get_expert_mapping to NemotronHModel (for LoRA support)"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Add get_expert_mapping to NemotronHModel (for LoRA support)"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +14/-10 (24 lines); hunks: -632,14 +632,7 @@ def forward(; -653,8 +646,19 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: forward, load_weights, get_expert_mapping, touching `forward, load_weights, get_expert_mapping`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +14/-10 (24 lines); hunks: -632,14 +632,7 @@ def forward(; -653,8 +646,19 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: forward, load_weights, get_expert_mapping
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -632,14 +632,7 @@ def forward(
-    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        stacked_params_mapping = [
-            # (param_name, shard_name, shard_id)
-            ("qkv_proj", "q_proj", "q"),
-            ("qkv_proj", "k_proj", "k"),
-            ("qkv_proj", "v_proj", "v"),
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +14/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30864 - [Model] Nemotron Parse 1.1 Support

- Link: https://github.com/vllm-project/vllm/pull/30864
- Status/date: merged / 2026-01-05
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/30864 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `ee212918250a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 13 files, +1117/-31, 1329 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Nemotron Parse 1.1 Support"; model line: Nemotron Super; category: docs/tests/CI; main diff: `vllm/model_executor/models/nemotron_parse.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "[Model] Nemotron Parse 1.1 Support"; the main implementation surface is `vllm/model_executor/models/nemotron_parse.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_parse.py` added +958/-0 (958 lines); hunks: -0,0 +1,958; symbols: BartScaledWordEmbedding, __init__, forward, BartParallelLMHead, touching `BartScaledWordEmbedding, __init__, forward`; `tests/models/multimodal/generation/test_nemotron_parse.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: run_test, test_models, touching `run_test, test_models`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +2/-7 (9 lines); hunks: -1220,7 +1220,7 @@ def extract_feature(self, pixel_values):; -1695,12 +1695,7 @@ def get_vit_model_from_radio_config(self, hf_config):; symbols: extract_feature, get_vit_model_from_radio_config, touching `extract_feature, get_vit_model_from_radio_config`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_parse.py` added +958/-0 (958 lines); hunks: -0,0 +1,958; symbols: BartScaledWordEmbedding, __init__, forward, BartParallelLMHead
  - `tests/models/multimodal/generation/test_nemotron_parse.py` added +89/-0 (89 lines); hunks: -0,0 +1,89; symbols: run_test, test_models
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +2/-7 (9 lines); hunks: -1220,7 +1220,7 @@ def extract_feature(self, pixel_values):; -1695,12 +1695,7 @@ def get_vit_model_from_radio_config(self, hf_config):; symbols: extract_feature, get_vit_model_from_radio_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -0,0 +1,958 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+#
+# Adapted from https://github.com/amalad/vllm/blob/nemotron_parse/vllm/model_executor/models/nemotron_parse.py
+# that's based on https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1/blob/main/hf_nemotron_parse_modeling.py
+#
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -0,0 +1,89 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Sequence
+import pytest
+from transformers import AutoModel
+from tests.models.utils import check_logprobs_close
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1220,7 +1220,7 @@ def extract_feature(self, pixel_values):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_parse.py` added +958/-0; `vllm/model_executor/models/nano_nemotron_vl.py` modified +2/-7
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` added +89/-0
- Risk and verification: The diff ships test coverage in `tests/conftest.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `tests/models/multimodal/pooling/test_radio.py`, `tests/models/multimodal/processing/test_common.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #31807 - [NemotronH] Use ReplicatedLinear for fc1_latent_proj

- Link: https://github.com/vllm-project/vllm/pull/31807
- Status/date: merged / 2026-01-06
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/31807 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `28c94770adfc`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-5, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NemotronH] Use ReplicatedLinear for fc1_latent_proj"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[NemotronH] Use ReplicatedLinear for fc1_latent_proj"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +1/-5 (6 lines); hunks: -210,16 +210,12 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-5 (6 lines); hunks: -210,16 +210,12 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -210,16 +210,12 @@ def __init__(
-            # TODO: check if using ReplicatedLinear is better than
-            # ColumnParallelLinear + all_gather
-            self.fc1_latent_proj = ColumnParallelLinear(
+            self.fc1_latent_proj = ReplicatedLinear(
-                # We need to gather the output to prepare input for moe
-                gather_output=True,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +1/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31898 - Enable quantized attention in NemotronH models

- Link: https://github.com/vllm-project/vllm/pull/31898
- Status/date: merged / 2026-01-07
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/31898 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `bf184a66218b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +4/-0, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Enable quantized attention in NemotronH models"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Enable quantized attention in NemotronH models"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +1/-0 (1 lines); hunks: -483,6 +483,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-0 (1 lines); hunks: -483,6 +483,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -483,6 +483,7 @@ def __init__(
+            quant_config=quant_config,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/model_loader/weight_utils.py`, `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30802 - Add support for LoRA adapters in Nemotron-H models

- Link: https://github.com/vllm-project/vllm/pull/30802
- Status/date: merged / 2026-01-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/30802 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `aa7f37ccfa16`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 10 files, +497/-27, 717 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add support for LoRA adapters in Nemotron-H models"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Add support for LoRA adapters in Nemotron-H models"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +3/-0 (3 lines); hunks: -747,6 +747,9 @@ class NemotronHForCausalLM(; symbols: NemotronHForCausalLM, touching `NemotronHForCausalLM`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +3/-0 (3 lines); hunks: -747,6 +747,9 @@ class NemotronHForCausalLM(; symbols: NemotronHForCausalLM
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -747,6 +747,9 @@ class NemotronHForCausalLM(
+    # Relevant only if self.has_moe is True
+    is_non_gated_moe: bool = True
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +3/-0
- Risk and verification: The diff ships test coverage in `tests/lora/test_layers.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #32121 - support dynamic resolution image encoding for Nemotron Nano VL

- Link: https://github.com/vllm-project/vllm/pull/32121
- Status/date: merged / 2026-01-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32121 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `cd3ac5b79703`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +755/-164, 1299 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "support dynamic resolution image encoding for Nemotron Nano VL"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "support dynamic resolution image encoding for Nemotron Nano VL"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +544/-141 (685 lines); hunks: -8,11 +8,15; -23,6 +27,7; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, NanoNemotronVLImageEmbeddingInputs, calculate_timestamps, touching `NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, NanoNemotronVLImageEmbeddingInputs`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +544/-141 (685 lines); hunks: -8,11 +8,15; -23,6 +27,7; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, NanoNemotronVLImageEmbeddingInputs, calculate_timestamps
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -8,11 +8,15 @@
+import math
+from dataclasses import dataclass
+from functools import cached_property
+import einops
@@ -23,6 +27,7 @@
+from vllm.logger import init_logger
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +544/-141
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/intern_vit.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/radio.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32682 - [Bugfix] Fix Nemotron-Nano-v2-vlm static resolution

- Link: https://github.com/vllm-project/vllm/pull/32682
- Status/date: merged / 2026-01-21
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32682 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `27ca95b3c9e6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix Nemotron-Nano-v2-vlm static resolution"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "[Bugfix] Fix Nemotron-Nano-v2-vlm static resolution"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -1678,7 +1678,9 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, _process_image_input_dynamic, touching `_parse_and_validate_image_input, _process_image_input_dynamic`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -1678,7 +1678,9 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, _process_image_input_dynamic
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1678,7 +1678,9 @@ def _parse_and_validate_image_input(
-            return NanoNemotronVLImagePixelInputs(**kwargs)
+            return NanoNemotronVLImagePixelInputs(
+                num_patches=kwargs.pop("image_num_patches"), **kwargs
+            )
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32265 - [LoRA][Spec Decode] Support LoRA for Nemotron-H MTP models

- Link: https://github.com/vllm-project/vllm/pull/32265
- Status/date: merged / 2026-01-27
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32265 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `f3a5ee705fa9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +31/-0, 106 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[LoRA][Spec Decode] Support LoRA for Nemotron-H MTP models"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[LoRA][Spec Decode] Support LoRA for Nemotron-H MTP models"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +3/-0 (3 lines); hunks: -771,6 +771,9 @@ class NemotronHForCausalLM(; symbols: NemotronHForCausalLM, get_mamba_state_dtype_from_config, touching `NemotronHForCausalLM, get_mamba_state_dtype_from_config`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +3/-0 (3 lines); hunks: -771,6 +771,9 @@ class NemotronHForCausalLM(; symbols: NemotronHForCausalLM, get_mamba_state_dtype_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -771,6 +771,9 @@ class NemotronHForCausalLM(
+    # Skip MTP (Multi-Token Prediction) layers during LoRA loading
+    lora_skip_prefixes = ["mtp."]
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/lora/lora_model.py`, `vllm/lora/worker_manager.py`, `vllm/model_executor/models/interfaces.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32549 - Support heterogeneous NemotronHPuzzle model

- Link: https://github.com/vllm-project/vllm/pull/32549
- Status/date: merged / 2026-01-27
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32549 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `83fb2d09e8f6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +75/-5, 162 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support heterogeneous NemotronHPuzzle model"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Support heterogeneous NemotronHPuzzle model"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +43/-3 (46 lines); hunks: -354,8 +354,12 @@ def __init__(; -479,6 +483,9 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +43/-3 (46 lines); hunks: -354,8 +354,12 @@ def __init__(; -479,6 +483,9 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -354,8 +354,12 @@ def __init__(
+        # Get per-layer config for heterogeneous models if exsist
+        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
+        layer_config = get_layer_config(layer_idx) if get_layer_config else config
-            config,
+            layer_config,
@@ -479,6 +483,9 @@ def __init__(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +43/-3
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #32669 - Bugfix: Pass router logits dtype in nemotron shared experts

- Link: https://github.com/vllm-project/vllm/pull/32669
- Status/date: merged / 2026-01-29
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32669 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `e01ff5c070f4`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-1, 22 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Bugfix: Pass router logits dtype in nemotron shared experts"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Bugfix: Pass router logits dtype in nemotron shared experts"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +3/-1 (4 lines); hunks: -145,11 +145,12 @@ def __init__(; -209,6 +210,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +3/-1 (4 lines); hunks: -145,11 +145,12 @@ def __init__(; -209,6 +210,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -145,11 +145,12 @@ def __init__(
+        router_logits_dtype = torch.float32
-            params_dtype=torch.float32,
+            params_dtype=router_logits_dtype,
@@ -209,6 +210,7 @@ def __init__(
+            router_logits_dtype=router_logits_dtype,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33189 - [Misc][Build] Lazy load cv2 in nemotron_parse.py

- Link: https://github.com/vllm-project/vllm/pull/33189
- Status/date: merged / 2026-01-29
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/33189 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_parse.py`; associated commits `9e138cb01d65`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-1, 26 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Misc][Build] Lazy load cv2 in nemotron_parse.py"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_parse.py`; technical summary: Covers "[Misc][Build] Lazy load cv2 in nemotron_parse.py"; the main implementation surface is `vllm/model_executor/models/nemotron_parse.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_parse.py` modified +4/-1 (5 lines); hunks: -11,7 +11,6; -416,6 +415,8 @@ def _create_transforms(self):; symbols: _create_transforms, _resize_with_aspect_ratio, touching `_create_transforms, _resize_with_aspect_ratio`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_parse.py` modified +4/-1 (5 lines); hunks: -11,7 +11,6; -416,6 +415,8 @@ def _create_transforms(self):; symbols: _create_transforms, _resize_with_aspect_ratio
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -11,7 +11,6 @@
-import cv2
@@ -416,6 +415,8 @@ def _create_transforms(self):
+        import cv2
@@ -457,6 +458,8 @@ def _resize_with_aspect_ratio(self, image: np.ndarray) -> np.ndarray:
+        import cv2
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_parse.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32790 - [MoE] Enable Shared/Routed Overlap For Latent MoE (Nemotron-H)

- Link: https://github.com/vllm-project/vllm/pull/32790
- Status/date: merged / 2026-02-02
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/32790 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `0aca8b8c628e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +303/-58, 499 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MoE] Enable Shared/Routed Overlap For Latent MoE (Nemotron-H)"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[MoE] Enable Shared/Routed Overlap For Latent MoE (Nemotron-H)"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +30/-42 (72 lines); hunks: -188,10 +188,29 @@ def __init__(; -211,30 +230,9 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +30/-42 (72 lines); hunks: -188,10 +188,29 @@ def __init__(; -211,30 +230,9 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -188,10 +188,29 @@ def __init__(
+        if self.use_latent_moe:
+            self.fc1_latent_proj = ReplicatedLinear(
+                input_size=config.hidden_size,
+                output_size=self.moe_hidden_size,
+                bias=config.mlp_bias,
+                quant_config=quant_config,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +30/-42
- Risk and verification: The diff ships test coverage in `tests/kernels/moe/test_shared_fused_moe_routed_transform.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33506 - [Kernel] Support Flashinfer trtllm fused MoE non gated FP8 & NVFP4

- Link: https://github.com/vllm-project/vllm/pull/33506
- Status/date: merged / 2026-02-12
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/33506 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +197/-45, 562 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Kernel] Support Flashinfer trtllm fused MoE non gated FP8 & NVFP4"; model line: Nemotron Super; category: performance/backend optimization; main diff: `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py`, `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py`; technical summary: Covers "[Kernel] Support Flashinfer trtllm fused MoE non gated FP8 & NVFP4"; the main implementation surface is `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py`, `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py` modified +88/-5 (93 lines); hunks: -6,6 +6,7; -18,14 +19,28 @@ class FlashinferMoeBackend(Enum):; symbols: FlashinferMoeBackend, activation_to_flashinfer_int, swap_w13_to_w31, rotate_weights_for_fi_trtllm_fp8_per_tensor_moe, touching `FlashinferMoeBackend, activation_to_flashinfer_int, swap_w13_to_w31`; `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +51/-19 (70 lines); hunks: -15,6 +15,10; -50,8 +54,8 @@ def _supports_current_device() -> bool:; symbols: _supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme, _supports_activation, touching `_supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme`; `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py` modified +8/-6 (14 lines); hunks: -35,8 +35,8 @@ def _supports_current_device() -> bool:; -52,8 +52,7 @@ def _supports_quant_scheme(; symbols: _supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme, _supports_activation, touching `_supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme`; `vllm/model_executor/layers/quantization/modelopt.py` modified +4/-3 (7 lines); hunks: -937,10 +937,11 @@ def apply_monolithic(; symbols: apply_monolithic, touching `apply_monolithic`.
- Code diff details:
  - `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py` modified +88/-5 (93 lines); hunks: -6,6 +6,7; -18,14 +19,28 @@ class FlashinferMoeBackend(Enum):; symbols: FlashinferMoeBackend, activation_to_flashinfer_int, swap_w13_to_w31, rotate_weights_for_fi_trtllm_fp8_per_tensor_moe
  - `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +51/-19 (70 lines); hunks: -15,6 +15,10; -50,8 +54,8 @@ def _supports_current_device() -> bool:; symbols: _supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme, _supports_activation
  - `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py` modified +8/-6 (14 lines); hunks: -35,8 +35,8 @@ def _supports_current_device() -> bool:; -52,8 +52,7 @@ def _supports_quant_scheme(; symbols: _supports_current_device, _supports_no_act_and_mul, _supports_quant_scheme, _supports_activation
  - `vllm/model_executor/layers/quantization/modelopt.py` modified +4/-3 (7 lines); hunks: -937,10 +937,11 @@ def apply_monolithic(; symbols: apply_monolithic
  - `tests/kernels/moe/test_flashinfer.py` modified +46/-12 (58 lines); hunks: -71,7 +71,8 @@ def quant_fp8_per_tensor_batches(a):; -81,6 +82,20 @@ def quant_fp8_per_tensor_batches(a):; symbols: quant_fp8_per_tensor_batches, check_accuracy, TestData, make_moe_tensors_8bit
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/quantization/utils/flashinfer_utils.py
@@ -6,6 +6,7 @@
+from vllm.model_executor.layers.fused_moe.activation import MoEActivation
@@ -18,14 +19,28 @@ class FlashinferMoeBackend(Enum):
+def activation_to_flashinfer_int(activation: MoEActivation) -> int:
+    from flashinfer.fused_moe.core import ActivationType
+    # silu and gelu are mapped to their gated versions SwiGLU and GeGLU respectively
+    ACTIVATION_TO_FI_ACTIVATION = {
diff -- vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py
@@ -15,6 +15,10 @@
+from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
+    activation_to_flashinfer_int,
+    align_fp4_moe_weights_for_fi,
+)
@@ -50,8 +54,8 @@ def _supports_current_device() -> bool:
-    """Does not support non-gated MoE (i.e. Nemotron-Nano)."""
diff -- vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py
@@ -35,8 +35,8 @@ def _supports_current_device() -> bool:
```

- Reviewed files:
  - runtime: `vllm/model_executor/layers/quantization/utils/flashinfer_utils.py` modified +88/-5; `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +51/-19; `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py` modified +8/-6; `vllm/model_executor/layers/quantization/modelopt.py` modified +4/-3
  - tests: `tests/kernels/moe/test_flashinfer.py` modified +46/-12
- Risk and verification: The diff ships test coverage in `tests/kernels/moe/test_flashinfer.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34582 - [NemotronH] Do not force router to run in fp32

- Link: https://github.com/vllm-project/vllm/pull/34582
- Status/date: merged / 2026-02-16
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/34582 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `3b30e6150777`, `3eff45d793da`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +5/-4, 41 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NemotronH] Do not force router to run in fp32"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[NemotronH] Do not force router to run in fp32"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +1/-4 (5 lines); hunks: -148,12 +148,10 @@ def __init__(; -232,7 +230,6 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-4 (5 lines); hunks: -148,12 +148,10 @@ def __init__(; -232,7 +230,6 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -148,12 +148,10 @@ def __init__(
-        router_logits_dtype = torch.float32
-            params_dtype=router_logits_dtype,
@@ -232,7 +230,6 @@ def __init__(
-            router_logits_dtype=router_logits_dtype,
@@ -244,7 +241,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        router_logits, _ = self.gate(hidden_states.to(dtype=torch.float32))
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/layers/fused_moe/flashinfer_trtllm_moe.py`, `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34725 - [Bugfix] Fix NVFP4 TRTLLM MoE non-gated support; add gsm8k for Nemotron-3-Nano FP8+NVFP4

- Link: https://github.com/vllm-project/vllm/pull/34725
- Status/date: merged / 2026-02-18
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/34725 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml`, `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml`; associated commits `caeb887bf633`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +20/-0, 33 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix NVFP4 TRTLLM MoE non-gated support; add gsm8k for Nemotron-3-Nano FP8+NVFP4"; model line: Nemotron Super; category: bug fix; main diff: `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml`, `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py`; technical summary: Covers "[Bugfix] Fix NVFP4 TRTLLM MoE non-gated support; add gsm8k for Nemotron-3-Nano FP8+NVFP4"; the main implementation surface is `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml`, `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml`, `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml` added +8/-0 (8 lines); hunks: -0,0 +1,8; `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml` added +8/-0 (8 lines); hunks: -0,0 +1,8; `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +2/-0 (2 lines); hunks: -122,6 +122,8 @@ def _make_reason(reason: str) -> str:; symbols: _make_reason, touching `_make_reason`.
- Code diff details:
  - `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +2/-0 (2 lines); hunks: -122,6 +122,8 @@ def _make_reason(reason: str) -> str:; symbols: _make_reason
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml
@@ -0,0 +1,8 @@
+model_name: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8"
+accuracy_threshold: 0.29
+num_questions: 1319
+num_fewshot: 5
+server_args: "--enforce-eager --max-model-len 8192 --tensor-parallel-size 2"
+env:
diff -- tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml
@@ -0,0 +1,8 @@
+model_name: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
+accuracy_threshold: 0.29
+num_questions: 1319
+num_fewshot: 5
+server_args: "--enforce-eager --max-model-len 8192 --tensor-parallel-size 2"
+env:
diff -- vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py
@@ -122,6 +122,8 @@ def _make_reason(reason: str) -> str:
```

- Reviewed files:
  - tests: `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml` added +8/-0; `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml` added +8/-0
  - runtime: `vllm/model_executor/layers/quantization/utils/flashinfer_fp4_moe.py` modified +2/-0
- Risk and verification: The diff ships test coverage in `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-Fp8-ModelOpt-fi-trtllm.yaml`, `tests/evals/gsm8k/configs/moe-refactor/Nemotron-Nano-30B-NvFp4-ModelOpt-fi-cutlass.yaml`, `tests/evals/gsm8k/configs/moe-refactor/config-b200.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34808 - Revert "[NemotronH] Do not force router to run in fp32 (#34582)"

- Link: https://github.com/vllm-project/vllm/pull/34808
- Status/date: merged / 2026-02-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/34808 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `3eff45d793da`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-1, 30 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Revert "[NemotronH] Do not force router to run in fp32 (#34582)""; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Revert "[NemotronH] Do not force router to run in fp32 (#34582)""; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +4/-1 (5 lines); hunks: -148,10 +148,12 @@ def __init__(; -230,6 +232,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +4/-1 (5 lines); hunks: -148,10 +148,12 @@ def __init__(; -230,6 +232,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -148,10 +148,12 @@ def __init__(
+        router_logits_dtype = torch.float32
+            params_dtype=router_logits_dtype,
@@ -230,6 +232,7 @@ def __init__(
+            router_logits_dtype=router_logits_dtype,
@@ -241,7 +244,7 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        router_logits, _ = self.gate(hidden_states)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33726 - [Model][Spec Decode] Nemotron-H MTP and Mamba Speculative Decoding Support

- Link: https://github.com/vllm-project/vllm/pull/33726
- Status/date: merged / 2026-02-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/33726 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`, `vllm/model_executor/models/nemotron_h_mtp.py`, `vllm/transformers_utils/configs/nemotron_h.py`; associated commits `f5972a872fa3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 19 files, +800/-158, 1473 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model][Spec Decode] Nemotron-H MTP and Mamba Speculative Decoding Support"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h_mtp.py`, `vllm/transformers_utils/configs/nemotron_h.py`, `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[Model][Spec Decode] Nemotron-H MTP and Mamba Speculative Decoding Support"; the main implementation surface is `vllm/model_executor/models/nemotron_h_mtp.py`, `vllm/transformers_utils/configs/nemotron_h.py`, `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h_mtp.py` added +503/-0 (503 lines); hunks: -0,0 +1,503; symbols: NemotronHMTPAttentionDecoderLayer, __init__, forward, NemotronHMTPMoEDecoderLayer, touching `NemotronHMTPAttentionDecoderLayer, __init__, forward`; `vllm/transformers_utils/configs/nemotron_h.py` modified +6/-3 (9 lines); hunks: -51,6 +51,8 @@ class NemotronHConfig(PretrainedConfig):; -150,6 +152,7 @@ def __init__(; symbols: NemotronHConfig, __init__, touching `NemotronHConfig, __init__`; `vllm/model_executor/models/nemotron_h.py` modified +8/-0 (8 lines); hunks: -636,6 +636,9 @@ def forward(; -702,6 +705,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: forward, is_spec_layer, _get_max_n_routed_experts, load_weights, touching `forward, is_spec_layer, _get_max_n_routed_experts`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` added +503/-0 (503 lines); hunks: -0,0 +1,503; symbols: NemotronHMTPAttentionDecoderLayer, __init__, forward, NemotronHMTPMoEDecoderLayer
  - `vllm/transformers_utils/configs/nemotron_h.py` modified +6/-3 (9 lines); hunks: -51,6 +51,8 @@ class NemotronHConfig(PretrainedConfig):; -150,6 +152,7 @@ def __init__(; symbols: NemotronHConfig, __init__
  - `vllm/model_executor/models/nemotron_h.py` modified +8/-0 (8 lines); hunks: -636,6 +636,9 @@ def forward(; -702,6 +705,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: forward, is_spec_layer, _get_max_n_routed_experts, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -0,0 +1,503 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""NemotronH-MTP model with attention layers."""
+import typing
+from collections.abc import Callable, Iterable
+import torch
diff -- vllm/transformers_utils/configs/nemotron_h.py
@@ -51,6 +51,8 @@ class NemotronHConfig(PretrainedConfig):
+        mtp_hybrid_override_pattern (`str`, *optional*, defaults to `"*E"`):
+            The pattern of the MTP layers.
@@ -150,6 +152,7 @@ def __init__(
+        mtp_hybrid_override_pattern="*E",
@@ -203,6 +206,7 @@ def __init__(
+        self.mtp_hybrid_override_pattern = mtp_hybrid_override_pattern
diff -- vllm/model_executor/models/nemotron_h.py
@@ -636,6 +636,9 @@ def forward(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` added +503/-0; `vllm/transformers_utils/configs/nemotron_h.py` modified +6/-3; `vllm/model_executor/models/nemotron_h.py` modified +8/-0
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`, `tests/v1/attention/test_mamba_update_block_table.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35297 - [Model] Add nvidia/llama-nemotron-embed-vl-1b-v2 multimodal embedding model

- Link: https://github.com/vllm-project/vllm/pull/35297
- Status/date: merged / 2026-02-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35297 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `examples/pooling/embed/template/nemotron_embed_vl.jinja`, `vllm/model_executor/models/nemotron_vl.py`; associated commits `111d86906999`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +545/-31, 752 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Add nvidia/llama-nemotron-embed-vl-1b-v2 multimodal embedding model"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/embed/template/nemotron_embed_vl.jinja`; technical summary: Covers "[Model] Add nvidia/llama-nemotron-embed-vl-1b-v2 multimodal embedding model"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/embed/template/nemotron_embed_vl.jinja`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` modified +271/-31 (302 lines); hunks: -18,6 +18,7; -30,24 +31,28; symbols: build_transform, image_to_pixel_values_nemotron_vl, NemotronVLProcessor, __init__, touching `build_transform, image_to_pixel_values_nemotron_vl, NemotronVLProcessor`; `examples/pooling/embed/template/nemotron_embed_vl.jinja` added +20/-0 (20 lines); hunks: -0,0 +1,20.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +271/-31 (302 lines); hunks: -18,6 +18,7; -30,24 +31,28; symbols: build_transform, image_to_pixel_values_nemotron_vl, NemotronVLProcessor, __init__
  - `examples/pooling/embed/template/nemotron_embed_vl.jinja` added +20/-0 (20 lines); hunks: -0,0 +1,20
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -18,6 +18,7 @@
+from vllm.model_executor.layers.pooler import DispatchPooler
@@ -30,24 +31,28 @@
+from vllm.model_executor.models.siglip import SiglipVisionModel
+from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
-from .utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix
-IMG_START = "<img>"
diff -- examples/pooling/embed/template/nemotron_embed_vl.jinja
@@ -0,0 +1,20 @@
+{%- if messages | length > 1 -%}
+    {{ raise_exception('Embedding models should only embed one message at a time') }}
+{%- endif -%}
+{% set vars = namespace(prefix='', images=[], texts=[]) %}
+{%- for message in messages -%}
+    {%- if message['role'] == 'query' -%}
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +271/-31
  - docs: `examples/pooling/embed/template/nemotron_embed_vl.jinja` added +20/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/pooling/test_llama_nemotron_vl_embed.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35396 - Nemotron: use per-layer config in NemotronHMLPDecoderLayer for heterogeneous models

- Link: https://github.com/vllm-project/vllm/pull/35396
- Status/date: merged / 2026-02-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35396 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `832a780f3aed`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +5/-0, 12 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Nemotron: use per-layer config in NemotronHMLPDecoderLayer for heterogeneous models"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "Nemotron: use per-layer config in NemotronHMLPDecoderLayer for heterogeneous models"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +5/-0 (5 lines); hunks: -298,6 +298,11 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +5/-0 (5 lines); hunks: -298,6 +298,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -298,6 +298,11 @@ def __init__(
+        # Get per-layer config for heterogeneous models if exist
+        get_layer_config = getattr(config, "get_nemotron_h_config_for_layer", None)
+        layer_config = get_layer_config(layer_idx) if get_layer_config else config
+        config = layer_config
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35100 - Support parakeet as audio encoder for nemotron-nano-vl

- Link: https://github.com/vllm-project/vllm/pull/35100
- Status/date: merged / 2026-02-27
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35100 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `c8aca0c9e1b3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +448/-20, 678 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support parakeet as audio encoder for nemotron-nano-vl"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Support parakeet as audio encoder for nemotron-nano-vl"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +254/-20 (274 lines); hunks: -44,6 +44,7; -55,12 +56,14; symbols: NanoNemotronVLAudioFeatureInputs, __init__, _preprocess_video, _preprocess_audio, touching `NanoNemotronVLAudioFeatureInputs, __init__, _preprocess_video`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +254/-20 (274 lines); hunks: -44,6 +44,7; -55,12 +56,14; symbols: NanoNemotronVLAudioFeatureInputs, __init__, _preprocess_video, _preprocess_audio
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -44,6 +44,7 @@
+from vllm.model_executor.models.parakeet import ParakeetExtractor, ProjectedParakeet
@@ -55,12 +56,14 @@
+    AudioItem,
+    AudioProcessorItems,
@@ -91,9 +94,29 @@
+class NanoNemotronVLAudioFeatureInputs(TensorSchema):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +254/-20
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/parakeet.py`, `vllm/transformers_utils/configs/parakeet.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35735 - [Model] Add support for nvidia/llama-nemotron-rerank-vl-1b-v2

- Link: https://github.com/vllm-project/vllm/pull/35735
- Status/date: merged / 2026-03-03
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35735 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `examples/pooling/score/template/nemotron-vl-rerank.jinja`, `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`; associated commits `c8b678e53e37`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +503/-149, 723 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Add support for nvidia/llama-nemotron-rerank-vl-1b-v2"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/score/template/nemotron-vl-rerank.jinja`; technical summary: Covers "[Model] Add support for nvidia/llama-nemotron-rerank-vl-1b-v2"; the main implementation surface is `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`, `examples/pooling/score/template/nemotron-vl-rerank.jinja`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` added +355/-0 (355 lines); hunks: -0,0 +1,355; symbols: _run_test, test_models_text, test_models_image, _pil_to_data_uri, touching `_run_test, test_models_text, test_models_image`; `vllm/model_executor/models/nemotron_vl.py` modified +57/-0 (57 lines); hunks: -7,6 +7,7; -18,6 +19,7; symbols: load_weights, LlamaNemotronVLForSequenceClassification, __init__, touching `load_weights, LlamaNemotronVLForSequenceClassification, __init__`; `examples/pooling/score/template/nemotron-vl-rerank.jinja` added +15/-0 (15 lines); hunks: -0,0 +1,15.
- Code diff details:
  - `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` added +355/-0 (355 lines); hunks: -0,0 +1,355; symbols: _run_test, test_models_text, test_models_image, _pil_to_data_uri
  - `vllm/model_executor/models/nemotron_vl.py` modified +57/-0 (57 lines); hunks: -7,6 +7,7; -18,6 +19,7; symbols: load_weights, LlamaNemotronVLForSequenceClassification, __init__
  - `examples/pooling/score/template/nemotron-vl-rerank.jinja` added +15/-0 (15 lines); hunks: -0,0 +1,15
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_llama_nemotron_vl.py
@@ -0,0 +1,355 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""
+Tests for the LlamaNemotronVL model family:
+  - nvidia/llama-nemotron-embed-vl-1b-v2  (LlamaNemotronVLForCausalLM / embed)
+  - nvidia/llama-nemotron-rerank-vl-1b-v2
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -7,6 +7,7 @@
+import math
@@ -18,6 +19,7 @@
+from vllm.model_executor.layers.linear import ReplicatedLinear
@@ -42,6 +44,7 @@
+    SupportsCrossEncoding,
@@ -883,3 +886,57 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
diff -- examples/pooling/score/template/nemotron-vl-rerank.jinja
@@ -0,0 +1,15 @@
```

- Reviewed files:
  - tests: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` added +355/-0
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +57/-0
  - docs: `examples/pooling/score/template/nemotron-vl-rerank.jinja` added +15/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `tests/models/multimodal/pooling/test_llama_nemotron_vl_embed.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35539 - Support Audio Extraction from MP4 Video for Nemotron Nano VL

- Link: https://github.com/vllm-project/vllm/pull/35539
- Status/date: merged / 2026-03-04
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35539 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `5d199ac8f25a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +225/-1, 293 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support Audio Extraction from MP4 Video for Nemotron Nano VL"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Support Audio Extraction from MP4 Video for Nemotron Nano VL"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +129/-1 (130 lines); hunks: -59,18 +59,25; -1381,6 +1388,127 @@ class NanoNemotronVLMultiModalProcessor(; symbols: NanoNemotronVLMultiModalProcessor, _extract_audio_from_videos, apply, _get_mm_fields_config, touching `NanoNemotronVLMultiModalProcessor, _extract_audio_from_videos, apply`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +129/-1 (130 lines); hunks: -59,18 +59,25; -1381,6 +1388,127 @@ class NanoNemotronVLMultiModalProcessor(; symbols: NanoNemotronVLMultiModalProcessor, _extract_audio_from_videos, apply, _get_mm_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -59,18 +59,25 @@
+    MultiModalInputs,
+from vllm.multimodal.media.audio import extract_audio_from_video_bytes
+    VideoProcessorItems,
+)
+from vllm.multimodal.processing import (
+    BaseDummyInputsBuilder,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +129/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/config.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/multimodal/media/audio.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36192 - [Security] Respect user trust_remote_code setting in NemotronVL and KimiK25

- Link: https://github.com/vllm-project/vllm/pull/36192
- Status/date: merged / 2026-03-06
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36192 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_vl.py`; associated commits `00bd08edeee5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +7/-2, 30 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Security] Respect user trust_remote_code setting in NemotronVL and KimiK25"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nemotron_vl.py`; technical summary: Covers "[Security] Respect user trust_remote_code setting in NemotronVL and KimiK25"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` modified +5/-1 (6 lines); hunks: -402,6 +402,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -456,7 +457,10 @@ def _init_vision_model(; symbols: __init__, _init_vision_model, _init_mlp1, touching `__init__, _init_vision_model, _init_mlp1`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +5/-1 (6 lines); hunks: -402,6 +402,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; -456,7 +457,10 @@ def _init_vision_model(; symbols: __init__, _init_vision_model, _init_mlp1
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -402,6 +402,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
+        self.model_config = vllm_config.model_config
@@ -456,7 +457,10 @@ def _init_vision_model(
-        return AutoModel.from_config(config.vision_config, trust_remote_code=True)
+        return AutoModel.from_config(
+            config.vision_config,
+            trust_remote_code=self.model_config.trust_remote_code,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/kimi_k25.py`, `vllm/model_executor/models/nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35657 - [Model] Nano Nemotron VL - fast media preprocessing

- Link: https://github.com/vllm-project/vllm/pull/35657
- Status/date: merged / 2026-03-08
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/35657 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `b7332b058c3b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +80/-61, 217 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Nano Nemotron VL - fast media preprocessing"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "[Model] Nano Nemotron VL - fast media preprocessing"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +80/-61 (141 lines); hunks: -17,11 +17,11; -214,7 +214,12 @@ class NanoNemotronVLVideoEmbeddingInputs(TensorSchema):; symbols: NanoNemotronVLVideoEmbeddingInputs, dynamic_preprocess, image_to_pixel_values, video_to_pixel_values, touching `NanoNemotronVLVideoEmbeddingInputs, dynamic_preprocess, image_to_pixel_values`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +80/-61 (141 lines); hunks: -17,11 +17,11; -214,7 +214,12 @@ class NanoNemotronVLVideoEmbeddingInputs(TensorSchema):; symbols: NanoNemotronVLVideoEmbeddingInputs, dynamic_preprocess, image_to_pixel_values, video_to_pixel_values
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -17,11 +17,11 @@
+import numpy as np
-import torchvision.transforms as T
@@ -214,7 +214,12 @@ class NanoNemotronVLVideoEmbeddingInputs(TensorSchema):
-    image, *, image_size=512, max_num_tiles=12, use_thumbnail=True, idx=0
+    image,
+    *,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +80/-61
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36393 - add nemotron v3 reasoning parser

- Link: https://github.com/vllm-project/vllm/pull/36393
- Status/date: merged / 2026-03-09
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36393 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; associated commits `203a7f27dac2`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +186/-0, 195 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "add nemotron v3 reasoning parser"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/reasoning/__init__.py`; technical summary: Covers "add nemotron v3 reasoning parser"; the main implementation surface is `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/reasoning/__init__.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` added +150/-0 (150 lines); hunks: -0,0 +1,150; symbols: ReasoningCase, FakeNemotronTokenizer, __init__, get_vocab, touching `ReasoningCase, FakeNemotronTokenizer, __init__`; `vllm/reasoning/nemotron_v3_reasoning_parser.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: NemotronV3ReasoningParser, extract_reasoning, touching `NemotronV3ReasoningParser, extract_reasoning`; `vllm/reasoning/__init__.py` modified +4/-0 (4 lines); hunks: -68,6 +68,10.
- Code diff details:
  - `tests/reasoning/test_nemotron_v3_reasoning_parser.py` added +150/-0 (150 lines); hunks: -0,0 +1,150; symbols: ReasoningCase, FakeNemotronTokenizer, __init__, get_vocab
  - `vllm/reasoning/nemotron_v3_reasoning_parser.py` added +32/-0 (32 lines); hunks: -0,0 +1,32; symbols: NemotronV3ReasoningParser, extract_reasoning
  - `vllm/reasoning/__init__.py` modified +4/-0 (4 lines); hunks: -68,6 +68,10
- Key code excerpts:

```diff
diff -- tests/reasoning/test_nemotron_v3_reasoning_parser.py
@@ -0,0 +1,150 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from typing import TypedDict
+import pytest
+import regex as re
+from tests.reasoning.utils import run_reasoning_extraction
diff -- vllm/reasoning/nemotron_v3_reasoning_parser.py
@@ -0,0 +1,32 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.entrypoints.openai.chat_completion.protocol import (
+    ChatCompletionRequest,
+)
+from vllm.entrypoints.openai.responses.protocol import (
diff -- vllm/reasoning/__init__.py
@@ -68,6 +68,10 @@
```

- Reviewed files:
  - tests: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` added +150/-0
  - runtime: `vllm/reasoning/nemotron_v3_reasoning_parser.py` added +32/-0; `vllm/reasoning/__init__.py` modified +4/-0
- Risk and verification: The diff ships test coverage in `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #36635 - [NemotronH] Small fix reasoning parser

- Link: https://github.com/vllm-project/vllm/pull/36635
- Status/date: merged / 2026-03-11
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36635 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; associated commits `e661b9ee83d9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +26/-1, 41 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NemotronH] Small fix reasoning parser"; model line: Nemotron Super; category: bug fix; main diff: `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`; technical summary: Covers "[NemotronH] Small fix reasoning parser"; the main implementation surface is `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +22/-0 (22 lines); hunks: -128,6 +128,28 @@ def test_nemotron_v3_without_thinking_returns_content(; symbols: test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_force_nonempty_content_returns_content, test_nemotron_v3_with_thinking_keeps_truncated_reasoning, touching `test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_force_nonempty_content_returns_content, test_nemotron_v3_with_thinking_keeps_truncated_reasoning`; `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +4/-1 (5 lines); hunks: -24,7 +24,10 @@ def extract_reasoning(; symbols: extract_reasoning, touching `extract_reasoning`.
- Code diff details:
  - `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +22/-0 (22 lines); hunks: -128,6 +128,28 @@ def test_nemotron_v3_without_thinking_returns_content(; symbols: test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_force_nonempty_content_returns_content, test_nemotron_v3_with_thinking_keeps_truncated_reasoning
  - `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +4/-1 (5 lines); hunks: -24,7 +24,10 @@ def extract_reasoning(; symbols: extract_reasoning
- Key code excerpts:

```diff
diff -- tests/reasoning/test_nemotron_v3_reasoning_parser.py
@@ -128,6 +128,28 @@ def test_nemotron_v3_without_thinking_returns_content(
+def test_nemotron_v3_force_nonempty_content_returns_content(
+    tokenizer: FakeNemotronTokenizer,
+):
+    parser_cls = ReasoningParserManager.get_reasoning_parser(parser_name)
+    parser = parser_cls(tokenizer)
+    request = ChatCompletionRequest(
diff -- vllm/reasoning/nemotron_v3_reasoning_parser.py
@@ -24,7 +24,10 @@ def extract_reasoning(
-            and chat_template_kwargs.get("enable_thinking") is False
+            and (
+                chat_template_kwargs.get("enable_thinking") is False
+                or chat_template_kwargs.get("force_nonempty_content") is True
+            )
```

- Reviewed files:
  - tests: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +22/-0
  - runtime: `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +4/-1
- Risk and verification: The diff ships test coverage in `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37456 - [Model] Remove unnecessary processor definition for Nemotron Parse

- Link: https://github.com/vllm-project/vllm/pull/37456
- Status/date: merged / 2026-03-18
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37456 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_parse.py`; associated commits `7476d148db99`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +0/-259, 288 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Remove unnecessary processor definition for Nemotron Parse"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/transformers_utils/processors/nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; technical summary: Covers "[Model] Remove unnecessary processor definition for Nemotron Parse"; the main implementation surface is `vllm/transformers_utils/processors/nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/nemotron_parse.py` removed +0/-245 (245 lines); hunks: -1,245 +0,0; symbols: NemotronParseImageProcessor, __init__, _create_transforms, _resize_with_aspect_ratio, touching `NemotronParseImageProcessor, __init__, _create_transforms`; `vllm/model_executor/models/nemotron_parse.py` modified +0/-12 (12 lines); hunks: -55,7 +55,6; -367,17 +366,6 @@ class NemotronParsePixelInputs(TensorSchema):; symbols: NemotronParsePixelInputs, NemotronParseProcessingInfo, get_hf_config, get_hf_processor, touching `NemotronParsePixelInputs, NemotronParseProcessingInfo, get_hf_config`.
- Code diff details:
  - `vllm/transformers_utils/processors/nemotron_parse.py` removed +0/-245 (245 lines); hunks: -1,245 +0,0; symbols: NemotronParseImageProcessor, __init__, _create_transforms, _resize_with_aspect_ratio
  - `vllm/model_executor/models/nemotron_parse.py` modified +0/-12 (12 lines); hunks: -55,7 +55,6; -367,17 +366,6 @@ class NemotronParsePixelInputs(TensorSchema):; symbols: NemotronParsePixelInputs, NemotronParseProcessingInfo, get_hf_config, get_hf_processor
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/nemotron_parse.py
@@ -1,245 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-#
-# Adapted from https://github.com/amalad/vllm/blob/nemotron_parse/vllm/model_executor/models/nemotron_parse.py
-# that's based on https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1/blob/main/hf_nemotron_parse_modeling.py
-from typing import TypeVar
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -55,7 +55,6 @@
-from vllm.transformers_utils.processors.nemotron_parse import NemotronParseProcessor
@@ -367,17 +366,6 @@ class NemotronParsePixelInputs(TensorSchema):
-    def get_hf_config(self):
-        return self.ctx.get_hf_config()
-    def get_hf_processor(self, **kwargs) -> NemotronParseProcessor:
-        return self.ctx.init_processor(
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/nemotron_parse.py` removed +0/-245; `vllm/model_executor/models/nemotron_parse.py` modified +0/-12
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_parse.py`, `vllm/transformers_utils/processors/__init__.py`, `vllm/transformers_utils/processors/nemotron_parse.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36808 - Support temporal compression for Nemotron-3-VL videos

- Link: https://github.com/vllm-project/vllm/pull/36808
- Status/date: merged / 2026-03-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36808 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `0b6d52629fe8`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +553/-130, 1189 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support temporal compression for Nemotron-3-VL videos"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Support temporal compression for Nemotron-3-VL videos"; the main implementation surface is `vllm/transformers_utils/processors/nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +205/-27 (232 lines); hunks: -11,6 +11,7; -43,6 +44,12; symbols: calculate_timestamps, image_to_pixel_values, _compute_aspect_preserving_size, get_video_target_size_and_feature_size, touching `calculate_timestamps, image_to_pixel_values, _compute_aspect_preserving_size`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +175/-35 (210 lines); hunks: -8,6 +8,7; -77,6 +78,7; symbols: get_num_frames_with_most_features, get_hf_processor, _get_prompt_updates, get_video_replacement_internvl, touching `get_num_frames_with_most_features, get_hf_processor, _get_prompt_updates`.
- Code diff details:
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +205/-27 (232 lines); hunks: -11,6 +11,7; -43,6 +44,12; symbols: calculate_timestamps, image_to_pixel_values, _compute_aspect_preserving_size, get_video_target_size_and_feature_size
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +175/-35 (210 lines); hunks: -8,6 +8,7; -77,6 +78,7; symbols: get_num_frames_with_most_features, get_hf_processor, _get_prompt_updates, get_video_replacement_internvl
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -11,6 +11,7 @@
+from functools import cached_property
@@ -43,6 +44,12 @@
+# Configure PIL to handle large images without warnings
+# This prevents DecompressionBombWarning for legitimate large images
+Image.MAX_IMAGE_PIXELS = None  # Disable the limit entirely
+# Alternative: Set a specific higher limit
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -8,6 +8,7 @@
+import math
@@ -77,6 +78,7 @@
+from vllm.transformers_utils.processors.internvl import get_internvl_target_ratios
@@ -85,7 +87,7 @@
-    get_internvl_target_ratios,
+    get_video_target_size_and_feature_size,
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +205/-27; `vllm/model_executor/models/nano_nemotron_vl.py` modified +175/-35
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/radio.py`, `vllm/transformers_utils/configs/radio.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37407 - [Bugfix] Fix Nemotron Parse loading

- Link: https://github.com/vllm-project/vllm/pull/37407
- Status/date: merged / 2026-03-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37407 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `765e4610651b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +49/-19, 138 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix Nemotron Parse loading"; model line: Nemotron Super; category: bug fix; main diff: `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; technical summary: Covers "[Bugfix] Fix Nemotron Parse loading"; the main implementation surface is `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +44/-11 (55 lines); hunks: -1,21 +1,53; -44,6 +76,8 @@ def run_test(; symbols: DummyLogprobs, __init__, __repr__, mask_bbox_tokens, touching `DummyLogprobs, __init__, __repr__`; `vllm/model_executor/models/nemotron_parse.py` modified +3/-2 (5 lines); hunks: -319,8 +319,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `tests/models/multimodal/generation/test_nemotron_parse.py` modified +44/-11 (55 lines); hunks: -1,21 +1,53; -44,6 +76,8 @@ def run_test(; symbols: DummyLogprobs, __init__, __repr__, mask_bbox_tokens
  - `vllm/model_executor/models/nemotron_parse.py` modified +3/-2 (5 lines); hunks: -319,8 +319,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Te...; symbols: load_weights
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -1,21 +1,53 @@
-from collections.abc import Sequence
+from collections.abc import Iterable, Sequence
+import regex as re
+from vllm.logprobs import Logprob, SampleLogprobs
+from vllm.tokenizers import TokenizerLike
-from ....utils import create_new_process_for_each_test
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -319,8 +319,9 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            (".encoder_attn.kv_proj", ".encoder_attn.k_proj", "k"),
-            (".encoder_attn.kv_proj", ".encoder_attn.v_proj", "v"),
+            # MergedColumnParallelLinear uses integer indices (0, 1)
+            (".encoder_attn.kv_proj", ".encoder_attn.k_proj", 0),
+            (".encoder_attn.kv_proj", ".encoder_attn.v_proj", 1),
```

- Reviewed files:
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +44/-11
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +3/-2
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_keye.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `tests/models/test_terratorch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37613 - [ROCm][CI] Fix accuracy for llama-nemotron-vl pooling tests

- Link: https://github.com/vllm-project/vllm/pull/37613
- Status/date: merged / 2026-03-20
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37613 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; associated commits `fb4e8bf442c5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +8/-1, 40 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[ROCm][CI] Fix accuracy for llama-nemotron-vl pooling tests"; model line: Nemotron Super; category: bug fix; main diff: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; technical summary: Covers "[ROCm][CI] Fix accuracy for llama-nemotron-vl pooling tests"; the main implementation surface is `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +8/-1 (9 lines); hunks: -22,8 +22,10; -70,6 +72,7 @@ def _run_test(; symbols: _run_test, _run_vllm_reranker, _run_reranker_test, touching `_run_test, _run_vllm_reranker, _run_reranker_test`.
- Code diff details:
  - `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +8/-1 (9 lines); hunks: -22,8 +22,10; -70,6 +72,7 @@ def _run_test(; symbols: _run_test, _run_vllm_reranker, _run_reranker_test
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_llama_nemotron_vl.py
@@ -22,8 +22,10 @@
+from vllm.platforms import current_platform
+from ....utils import ROCM_ENGINE_KWARGS
@@ -70,6 +72,7 @@ def _run_test(
+        **ROCM_ENGINE_KWARGS,
@@ -250,6 +253,7 @@ def _run_vllm_reranker(
+        **ROCM_ENGINE_KWARGS,
```

- Reviewed files:
  - tests: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +8/-1
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37803 - Enable `NemotronHPuzzle` + `NemotronHMTP`

- Link: https://github.com/vllm-project/vllm/pull/37803
- Status/date: merged / 2026-03-22
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37803 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `e74c17e15331`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +6/-3, 28 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Enable `NemotronHPuzzle` + `NemotronHMTP`"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h_mtp.py`; technical summary: Covers "Enable `NemotronHPuzzle` + `NemotronHMTP`"; the main implementation surface is `vllm/model_executor/models/nemotron_h_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h_mtp.py` modified +5/-2 (7 lines); hunks: -395,13 +395,16 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +5/-2 (7 lines); hunks: -395,13 +395,16 @@ def load_weights(self, weights: Iterable[tuple[str, torch....; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -395,13 +395,16 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-        if hasattr(self.config, "n_routed_experts") and self.config.n_routed_experts:
+        num_experts = getattr(self.config, "n_routed_experts", None)
+        if getattr(self.config, "model_type", None) == "nemotron_h_puzzle":
+            num_experts = self.config.mtp_n_routed_experts
+        if num_experts is not None:
-                num_experts=self.config.n_routed_experts,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +5/-2
- Risk and verification: Runtime changes concentrate in `vllm/config/speculative.py`, `vllm/model_executor/models/nemotron_h_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36803 - [Test] E2E Nemotron-3-Super tests

- Link: https://github.com/vllm-project/vllm/pull/36803
- Status/date: merged / 2026-03-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/36803 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml`; associated commits `56777b5c898d`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +37/-0, 55 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Test] E2E Nemotron-3-Super tests"; model line: Nemotron Super; category: performance/backend optimization; main diff: `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml`; technical summary: Covers "[Test] E2E Nemotron-3-Super tests"; the main implementation surface is `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11.
- Code diff details:
  - `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11
  - `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11
  - `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml` added +11/-0 (11 lines); hunks: -0,0 +1,11
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml
@@ -0,0 +1,11 @@
+model_name: "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
+accuracy_threshold: 0.93
+num_questions: 1319
+num_fewshot: 5
+startup_max_wait_seconds: 1200
+server_args: >-
diff -- tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml
@@ -0,0 +1,11 @@
+model_name: "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"
+accuracy_threshold: 0.93
+num_questions: 1319
+num_fewshot: 5
+startup_max_wait_seconds: 1200
+server_args: >-
diff -- tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml
@@ -0,0 +1,11 @@
```

- Reviewed files:
  - tests: `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml` added +11/-0; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml` added +11/-0; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml` added +11/-0
- Risk and verification: The diff ships test coverage in `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-NVFP4.yaml`, `tests/evals/gsm8k/configs/models-blackwell.txt`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37903 - nano_nemotron_vl: suppress readonly torch.from_numpy() warning in image and video resize paths

- Link: https://github.com/vllm-project/vllm/pull/37903
- Status/date: merged / 2026-03-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37903 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `a0d487b2e1d5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +32/-44, 122 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "nano_nemotron_vl: suppress readonly torch.from_numpy() warning in image and video resize paths"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/transformers_utils/processors/nano_nemotron_vl.py`; technical summary: Covers "nano_nemotron_vl: suppress readonly torch.from_numpy() warning in image and video resize paths"; the main implementation surface is `vllm/transformers_utils/processors/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +32/-44 (76 lines); hunks: -8,6 +8,7; -66,6 +67,30 @@ def input_conditioner(x: torch.Tensor, norm_mean: torch.Tenso...; symbols: input_conditioner, _bicubic_from_ndarray, dynamic_preprocess, video_to_pixel_values, touching `input_conditioner, _bicubic_from_ndarray, dynamic_preprocess`.
- Code diff details:
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +32/-44 (76 lines); hunks: -8,6 +8,7; -66,6 +67,30 @@ def input_conditioner(x: torch.Tensor, norm_mean: torch.Tenso...; symbols: input_conditioner, _bicubic_from_ndarray, dynamic_preprocess, video_to_pixel_values
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -8,6 +8,7 @@
+import warnings
@@ -66,6 +67,30 @@ def input_conditioner(x: torch.Tensor, norm_mean: torch.Tensor, norm_std: torch.
+def _bicubic_from_ndarray(
+    array: npt.NDArray[Any], *, size: tuple[int, int]
+) -> torch.Tensor:
+    """
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +32/-44
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38018 - [Model] Use helper function to run MM processors with token inputs (where applicable)

- Link: https://github.com/vllm-project/vllm/pull/38018
- Status/date: merged / 2026-03-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38018 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `e812bf70bd66`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 12 files, +215/-145, 595 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Use helper function to run MM processors with token inputs (where applicable)"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/transformers_utils/processors/pixtral.py`, `vllm/transformers_utils/processors/voxtral.py`, `vllm/multimodal/processing/processor.py`; technical summary: Covers "[Model] Use helper function to run MM processors with token inputs (where applicable)"; the main implementation surface is `vllm/transformers_utils/processors/pixtral.py`, `vllm/transformers_utils/processors/voxtral.py`, `vllm/multimodal/processing/processor.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/pixtral.py` modified +9/-58 (67 lines); hunks: -5,10 +5,7; -55,62 +52,16 @@ class MistralCommonPixtralProcessor(ProcessorMixin):; symbols: MistralCommonPixtralProcessor, __init__, image_break_id, image_token_id, touching `MistralCommonPixtralProcessor, __init__, image_break_id`; `vllm/transformers_utils/processors/voxtral.py` modified +8/-54 (62 lines); hunks: -8,9 +8,6; -62,58 +59,15 @@ class MistralCommonVoxtralProcessor(ProcessorMixin):; symbols: MistralCommonVoxtralProcessor, __init__, audio_token_id, begin_audio_token_id, touching `MistralCommonVoxtralProcessor, __init__, audio_token_id`; `vllm/multimodal/processing/processor.py` modified +41/-10 (51 lines); hunks: -5,8 +5,15; -21,6 +28,7; symbols: _apply_hf_processor_text_mm, _apply_hf_processor_mm_only, _apply_hf_processor_main, touching `_apply_hf_processor_text_mm, _apply_hf_processor_mm_only, _apply_hf_processor_main`; `vllm/transformers_utils/processors/isaac.py` modified +32/-16 (48 lines); hunks: -1,16 +1,15; -308,15 +307,22 @@ def process_vision_for_patches(; symbols: process_vision_for_patches, IsaacImageProcessorKwargs, IsaacImagesKwargs, IsaacProcessorKwargs, touching `process_vision_for_patches, IsaacImageProcessorKwargs, IsaacImagesKwargs`.
- Code diff details:
  - `vllm/transformers_utils/processors/pixtral.py` modified +9/-58 (67 lines); hunks: -5,10 +5,7; -55,62 +52,16 @@ class MistralCommonPixtralProcessor(ProcessorMixin):; symbols: MistralCommonPixtralProcessor, __init__, image_break_id, image_token_id
  - `vllm/transformers_utils/processors/voxtral.py` modified +8/-54 (62 lines); hunks: -8,9 +8,6; -62,58 +59,15 @@ class MistralCommonVoxtralProcessor(ProcessorMixin):; symbols: MistralCommonVoxtralProcessor, __init__, audio_token_id, begin_audio_token_id
  - `vllm/multimodal/processing/processor.py` modified +41/-10 (51 lines); hunks: -5,8 +5,15; -21,6 +28,7; symbols: _apply_hf_processor_text_mm, _apply_hf_processor_mm_only, _apply_hf_processor_main
  - `vllm/transformers_utils/processors/isaac.py` modified +32/-16 (48 lines); hunks: -1,16 +1,15; -308,15 +307,22 @@ def process_vision_for_patches(; symbols: process_vision_for_patches, IsaacImageProcessorKwargs, IsaacImagesKwargs, IsaacProcessorKwargs
  - `vllm/model_executor/models/pixtral.py` modified +23/-1 (24 lines); hunks: -12,7 +12,7; -62,6 +62,7; symbols: _get_mm_fields_config, _call_hf_processor, _get_prompt_updates
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/pixtral.py
@@ -5,10 +5,7 @@
-from transformers.audio_utils import AudioInput
-from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
-from transformers.video_utils import VideoInput
@@ -55,62 +52,16 @@ class MistralCommonPixtralProcessor(ProcessorMixin):
+        # Back-compatibility for Transformers v4
+        if not hasattr(self.tokenizer, "init_kwargs"):
diff -- vllm/transformers_utils/processors/voxtral.py
@@ -8,9 +8,6 @@
-from transformers.image_utils import ImageInput
-from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
-from transformers.video_utils import VideoInput
@@ -62,58 +59,15 @@ class MistralCommonVoxtralProcessor(ProcessorMixin):
+        # Back-compatibility for Transformers v4
+        if not hasattr(self.tokenizer, "init_kwargs"):
diff -- vllm/multimodal/processing/processor.py
@@ -5,8 +5,15 @@
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/pixtral.py` modified +9/-58; `vllm/transformers_utils/processors/voxtral.py` modified +8/-54; `vllm/multimodal/processing/processor.py` modified +41/-10; `vllm/transformers_utils/processors/isaac.py` modified +32/-16; `vllm/model_executor/models/pixtral.py` modified +23/-1; `vllm/model_executor/models/voxtral.py` modified +11/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/keye.py`, `vllm/model_executor/models/keye_vl1_5.py`, `vllm/model_executor/models/kimi_k25.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38567 - Restore non-hf processor path for Nano-Nemotron-VL (bypass `call_hf_processor_mm_only`) - fixes #38018

- Link: https://github.com/vllm-project/vllm/pull/38567
- Status/date: merged / 2026-03-30
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38567 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `e812bf70bd66`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +14/-0, 21 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Restore non-hf processor path for Nano-Nemotron-VL (bypass `call_hf_processor_mm_only`) - fixes #38018"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Restore non-hf processor path for Nano-Nemotron-VL (bypass `call_hf_processor_mm_only`) - fixes #38018"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +14/-0 (14 lines); hunks: -307,6 +307,20 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, NanoNemotronVLMultiModalProcessor, _call_hf_processor, _get_image_fields_config, touching `get_num_frames_with_most_features, NanoNemotronVLMultiModalProcessor, _call_hf_processor`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +14/-0 (14 lines); hunks: -307,6 +307,20 @@ def get_num_frames_with_most_features(; symbols: get_num_frames_with_most_features, NanoNemotronVLMultiModalProcessor, _call_hf_processor, _get_image_fields_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -307,6 +307,20 @@ def get_num_frames_with_most_features(
+    def _call_hf_processor(
+        self,
+        prompt: str,
+        mm_data: Mapping[str, object],
+        mm_kwargs: Mapping[str, object],
+        tok_kwargs: Mapping[str, object],
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +14/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38655 - Fix Nano Nemotron VL regressions

- Link: https://github.com/vllm-project/vllm/pull/38655
- Status/date: merged / 2026-04-03
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38655 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `fa9e68022d29`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +84/-52, 331 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Nano Nemotron VL regressions"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; technical summary: Covers "Fix Nano Nemotron VL regressions"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +29/-23 (52 lines); hunks: -7,7 +7,6; -17,7 +16,7; symbols: get_hf_processor, is_dynamic_tiler, supports_video, supports_audio, touching `get_hf_processor, is_dynamic_tiler, supports_video`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +17/-15 (32 lines); hunks: -356,15 +356,6 @@ def _images_to_pixel_values_lst(; -519,7 +510,6 @@ def compute_params(; symbols: _images_to_pixel_values_lst, get_cached_feature_size, DynamicResolutionParams, compute_params, touching `_images_to_pixel_values_lst, get_cached_feature_size, DynamicResolutionParams`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +29/-23 (52 lines); hunks: -7,7 +7,6; -17,7 +16,7; symbols: get_hf_processor, is_dynamic_tiler, supports_video, supports_audio
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +17/-15 (32 lines); hunks: -356,15 +356,6 @@ def _images_to_pixel_values_lst(; -519,7 +510,6 @@ def compute_params(; symbols: _images_to_pixel_values_lst, get_cached_feature_size, DynamicResolutionParams, compute_params
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -7,7 +7,6 @@
-import copy
@@ -17,7 +16,7 @@
-from transformers import BatchFeature
+from transformers import BatchFeature, PretrainedConfig
@@ -210,11 +209,15 @@ def get_hf_processor(self, **kwargs: object) -> NanoNemotronVLProcessor:
-        return self.get_hf_processor().dynamic_tiler is not None
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -356,15 +356,6 @@ def _images_to_pixel_values_lst(
-    feature_size_cache: dict[Image.Image, int] = {}
-    @classmethod
-    def get_cached_feature_size(cls, image: Image.Image) -> int:
-        feature_size = cls.feature_size_cache[id(image)]
-        # hard assert that we only use the feature size once
-        del cls.feature_size_cache[id(image)]
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +29/-23; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +17/-15
- Risk and verification: The diff ships test coverage in `tests/models/registry.py`, `tests/models/utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39029 - nano_nemotron_vl: fix tensor device mismatch exception when video profiling

- Link: https://github.com/vllm-project/vllm/pull/39029
- Status/date: merged / 2026-04-05
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/39029 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `d56e95223917`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-2, 16 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "nano_nemotron_vl: fix tensor device mismatch exception when video profiling"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "nano_nemotron_vl: fix tensor device mismatch exception when video profiling"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-2 (5 lines); hunks: -1239,12 +1239,13 @@ def _create_final_video_embeddings(; symbols: _create_final_video_embeddings, touching `_create_final_video_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-2 (5 lines); hunks: -1239,12 +1239,13 @@ def _create_final_video_embeddings(; symbols: _create_final_video_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1239,12 +1239,13 @@ def _create_final_video_embeddings(
+        device = video_embeddings.device
-        repl_token_ids = torch.tensor(video_repl.full)
+        repl_token_ids = torch.tensor(video_repl.full, device=device)
-        embed_token_ids = torch.tensor(self._img_context_token_ids)
+        embed_token_ids = torch.tensor(self._img_context_token_ids, device=device)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38727 - nano-nemotron-vl: get_mm_max_tokens_per_item for audio, video, image == seq_len

- Link: https://github.com/vllm-project/vllm/pull/38727
- Status/date: merged / 2026-04-07
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38727 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `a9a0e0551f03`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +52/-10, 84 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "nano-nemotron-vl: get_mm_max_tokens_per_item for audio, video, image == seq_len"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "nano-nemotron-vl: get_mm_max_tokens_per_item for audio, video, image == seq_len"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +52/-10 (62 lines); hunks: -288,6 +288,35 @@ def get_max_image_tokens(self) -> int:; -306,6 +335,26 @@ def get_num_frames_with_most_features(; symbols: get_max_image_tokens, get_dummy_image_size_and_max_tokens, get_num_frames_with_most_features, get_mm_max_tokens_per_item, touching `get_max_image_tokens, get_dummy_image_size_and_max_tokens, get_num_frames_with_most_features`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +52/-10 (62 lines); hunks: -288,6 +288,35 @@ def get_max_image_tokens(self) -> int:; -306,6 +335,26 @@ def get_num_frames_with_most_features(; symbols: get_max_image_tokens, get_dummy_image_size_and_max_tokens, get_num_frames_with_most_features, get_mm_max_tokens_per_item
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -288,6 +288,35 @@ def get_max_image_tokens(self) -> int:
+    def get_dummy_image_size_and_max_tokens(
+        self, mm_counts: Mapping[str, int]
+    ) -> tuple[tuple[int, int], int]:
+        processor = self.get_hf_processor()
+        num_images = mm_counts.get("image", 0)
+        if tiler := processor.dynamic_tiler:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +52/-10
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #38538 - nemotron-nano-vl: Allow `use_audio_in_video` to be passed at `vllm serve` time

- Link: https://github.com/vllm-project/vllm/pull/38538
- Status/date: merged / 2026-04-09
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/38538 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `df2503e125f3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +74/-18, 162 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "nemotron-nano-vl: Allow `use_audio_in_video` to be passed at `vllm serve` time"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; technical summary: Covers "nemotron-nano-vl: Allow `use_audio_in_video` to be passed at `vllm serve` time"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +72/-18 (90 lines); hunks: -597,19 +597,26 @@ def _get_prompt_updates(; -618,7 +625,16 @@ def _extract_audio_from_videos(; symbols: _get_prompt_updates, _extract_audio_from_videos, apply, touching `_get_prompt_updates, _extract_audio_from_videos, apply`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +2/-0 (2 lines); hunks: -771,6 +771,7 @@ def __init__(; -781,6 +782,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +72/-18 (90 lines); hunks: -597,19 +597,26 @@ def _get_prompt_updates(; -618,7 +625,16 @@ def _extract_audio_from_videos(; symbols: _get_prompt_updates, _extract_audio_from_videos, apply
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +2/-0 (2 lines); hunks: -771,6 +771,7 @@ def __init__(; -781,6 +782,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -597,19 +597,26 @@ def _get_prompt_updates(
-    ) -> tuple[MultiModalDataItems, list[AudioItem]]:
+    ) -> tuple[MultiModalDataItems, list[AudioItem], list[bool]]:
+        Videos whose bytes are missing or that contain no audio stream are
+        silently skipped.  The returned *has_audio* mask is aligned with
+        the video list so callers know which ``<video>`` tokens need an
+        accompanying audio context.
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -771,6 +771,7 @@ def __init__(
+        use_audio_in_video: bool = False,
@@ -781,6 +782,7 @@ def __init__(
+        self.use_audio_in_video = use_audio_in_video
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +72/-18; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37580 - Nemotron Nano VL: Streamline pixel shuffle

- Link: https://github.com/vllm-project/vllm/pull/37580
- Status/date: merged / 2026-04-10
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/37580 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `270e8a410254`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +11/-36, 73 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Nemotron Nano VL: Streamline pixel shuffle"; model line: Nemotron Super; category: model implementation change; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Nemotron Nano VL: Streamline pixel shuffle"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-36 (47 lines); hunks: -1005,38 +1005,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1045,22 +1034,8 @@ def pixel_shuffle_dynamic_res(; symbols: __init__, pixel_shuffle, pixel_shuffle_dynamic_res, touching `__init__, pixel_shuffle, pixel_shuffle_dynamic_res`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-36 (47 lines); hunks: -1005,38 +1005,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: s...; -1045,22 +1034,8 @@ def pixel_shuffle_dynamic_res(; symbols: __init__, pixel_shuffle, pixel_shuffle_dynamic_res
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1005,38 +1005,27 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        n, w, h, c = x.size()
-        # N, W, H, C --> N, W, H * scale, C // scale
-        x = x.view(
-            n,
-            w,
-            int(h * scale_factor),
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-36
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39901 - FIX: support language_model.backbone naming in NemotronH Nano VL quantization config

- Link: https://github.com/vllm-project/vllm/pull/39901
- Status/date: merged / 2026-04-15
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/39901 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `8b5531933a7b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +7/-0, 21 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "FIX: support language_model.backbone naming in NemotronH Nano VL quantization config"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "FIX: support language_model.backbone naming in NemotronH Nano VL quantization config"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-0 (7 lines); hunks: -37,6 +37,7; -903,6 +904,12 @@ class NemotronH_Nano_VL_V2(; symbols: NemotronH_Nano_VL_V2, get_placeholder_str, touching `NemotronH_Nano_VL_V2, get_placeholder_str`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-0 (7 lines); hunks: -37,6 +37,7; -903,6 +904,12 @@ class NemotronH_Nano_VL_V2(; symbols: NemotronH_Nano_VL_V2, get_placeholder_str
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -37,6 +37,7 @@
+    WeightsMapper,
@@ -903,6 +904,12 @@ class NemotronH_Nano_VL_V2(
+    hf_to_vllm_mapper = WeightsMapper(
+        orig_to_new_prefix={
+            "language_model.backbone": "language_model.model",
+        },
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40283 - Optimize nemotron VL image/video preprocessing

- Link: https://github.com/vllm-project/vllm/pull/40283
- Status/date: merged / 2026-04-19
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/40283 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `982beae809b1`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +116/-98, 384 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Optimize nemotron VL image/video preprocessing"; model line: Nemotron Super; category: performance/backend optimization; main diff: `vllm/transformers_utils/processors/nano_nemotron_vl.py`; technical summary: Covers "Optimize nemotron VL image/video preprocessing"; the main implementation surface is `vllm/transformers_utils/processors/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +116/-98 (214 lines); hunks: -8,7 +8,6; -26,7 +25,7; symbols: calculate_timestamps, input_conditioner, _bicubic_resize_and_normalize, _bicubic_from_ndarray, touching `calculate_timestamps, input_conditioner, _bicubic_resize_and_normalize`.
- Code diff details:
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +116/-98 (214 lines); hunks: -8,7 +8,6; -26,7 +25,7; symbols: calculate_timestamps, input_conditioner, _bicubic_resize_and_normalize, _bicubic_from_ndarray
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -8,7 +8,6 @@
-import warnings
@@ -26,7 +25,7 @@
-from vllm.multimodal.processing.processor import PromptUpdateDetails, _seq2tokens
+from vllm.multimodal.processing.processor import PromptUpdateDetails
@@ -63,42 +62,50 @@ def calculate_timestamps(
-def input_conditioner(x: torch.Tensor, norm_mean: torch.Tensor, norm_std: torch.Tensor):
```

- Reviewed files:
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +116/-98
- Risk and verification: Runtime changes concentrate in `vllm/transformers_utils/processors/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40724 - Fix Nano Nemotron VL static image inputs

- Link: https://github.com/vllm-project/vllm/pull/40724
- Status/date: merged / 2026-04-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/40724 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `9ad5abe7722b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Nano Nemotron VL static image inputs"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Fix Nano Nemotron VL static image inputs"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -1124,7 +1124,9 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, _process_image_input_dynamic, touching `_parse_and_validate_image_input, _process_image_input_dynamic`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -1124,7 +1124,9 @@ def _parse_and_validate_image_input(; symbols: _parse_and_validate_image_input, _process_image_input_dynamic
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1124,7 +1124,9 @@ def _parse_and_validate_image_input(
-                num_patches=kwargs.pop("image_num_patches"), **kwargs
+                pixel_values_flat=pixel_values_flat,
+                num_patches=kwargs.pop("image_num_patches"),
+                **kwargs,
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41205 - Fix Nano Nemotron text-only weight loading

- Link: https://github.com/vllm-project/vllm/pull/41205
- Status/date: merged / 2026-05-04
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/41205 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `8c780943b492`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +130/-5, 171 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Nano Nemotron text-only weight loading"; model line: Nemotron Super; category: bug fix; main diff: `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; technical summary: Covers "Fix Nano Nemotron text-only weight loading"; the main implementation surface is `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/test_nano_nemotron_vl.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _TextOnlyMultiModalConfig, get_limit_per_prompt, _ImageOnlyMultiModalConfig, _ModelConfig, touching `_TextOnlyMultiModalConfig, get_limit_per_prompt, _ImageOnlyMultiModalConfig`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +15/-3 (18 lines); hunks: -1499,6 +1499,11 @@ def compute_logits(; -1523,23 +1528,30 @@ def is_sound_weights(name: str) -> bool:; symbols: compute_logits, load_weights, is_llm, is_sound_weights, touching `compute_logits, load_weights, is_llm`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` added +114/-0 (114 lines); hunks: -0,0 +1,114; symbols: _TextOnlyMultiModalConfig, get_limit_per_prompt, _ImageOnlyMultiModalConfig, _ModelConfig
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +15/-3 (18 lines); hunks: -1499,6 +1499,11 @@ def compute_logits(; -1523,23 +1528,30 @@ def is_sound_weights(name: str) -> bool:; symbols: compute_logits, load_weights, is_llm, is_sound_weights
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -0,0 +1,114 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+import pytest
+from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
+class _TextOnlyMultiModalConfig:
+    def get_limit_per_prompt(self, modality: str) -> int:
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1499,6 +1499,11 @@ def compute_logits(
+        mm_config = self.model_config.multimodal_config
+        load_multimodal_weights = not all(
+            mm_config.get_limit_per_prompt(modality) == 0
+            for modality in ("image", "video", "audio")
+        )
@@ -1523,23 +1528,30 @@ def is_sound_weights(name: str) -> bool:
```

- Reviewed files:
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` added +114/-0
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +15/-3
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42244 - Avoid silent weights corruption when loading Nemotron Nano VL with reusable-buffer loaders like runai distributed streaming

- Link: https://github.com/vllm-project/vllm/pull/42244
- Status/date: merged / 2026-05-11
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42244 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `ac062147fae7`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +55/-28, 108 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Avoid silent weights corruption when loading Nemotron Nano VL with reusable-buffer loaders like runai distributed streaming"; model line: Nemotron Super; category: docs/tests/CI; main diff: `vllm/model_executor/models/nano_nemotron_vl.py`, `tests/models/multimodal/test_nano_nemotron_vl.py`; technical summary: Covers "Avoid silent weights corruption when loading Nemotron Nano VL with reusable-buffer loaders like runai distributed streaming"; the main implementation surface is `vllm/model_executor/models/nano_nemotron_vl.py`, `tests/models/multimodal/test_nano_nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nano_nemotron_vl.py` modified +41/-27 (68 lines); hunks: -1518,37 +1518,51 @@ def is_vision_weights(name: str) -> bool:; symbols: is_vision_weights, is_sound_weights, llm_weights_gen, touching `is_vision_weights, is_sound_weights, llm_weights_gen`; `tests/models/multimodal/test_nano_nemotron_vl.py` modified +14/-1 (15 lines); hunks: -53,6 +53,19 @@ def load_weights(self, weights):; -86,7 +99,7 @@ def test_nano_nemotron_vl_loads_vision_weights_without_sound_e...; symbols: load_weights, _FakeTensor, detach, clone, touching `load_weights, _FakeTensor, detach`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +41/-27 (68 lines); hunks: -1518,37 +1518,51 @@ def is_vision_weights(name: str) -> bool:; symbols: is_vision_weights, is_sound_weights, llm_weights_gen
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +14/-1 (15 lines); hunks: -53,6 +53,19 @@ def load_weights(self, weights):; -86,7 +99,7 @@ def test_nano_nemotron_vl_loads_vision_weights_without_sound_e...; symbols: load_weights, _FakeTensor, detach, clone
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1518,37 +1518,51 @@ def is_vision_weights(name: str) -> bool:
-        # Separate weights by component
-        llm_weights = []
-        vision_weights = []
-        sound_weights = []
-        for name, w in weights:
-            if is_llm(name):
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -53,6 +53,19 @@ def load_weights(self, weights):
+class _FakeTensor:
+    """Sentinel stand-in for torch.Tensor in load_weights tests. Supports the
+    .detach().clone() chain used by load_weights for buffered mm weights;
+    both methods return self so identity (and the existing equality
+    assertions) are preserved through cloning."""
+    def detach(self):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +41/-27
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +14/-1
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42498 - [CI] Re-enable Nemotron Parse parity test and switch testing to nemotron-parse v1.2

- Link: https://github.com/vllm-project/vllm/pull/42498
- Status/date: merged / 2026-05-13
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42498 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`; associated commits `67671692ace7`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +12/-9, 59 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Re-enable Nemotron Parse parity test and switch testing to nemotron-parse v1.2"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/models/multimodal/generation/test_nemotron_parse.py`; technical summary: Covers "[CI] Re-enable Nemotron Parse parity test and switch testing to nemotron-parse v1.2"; the main implementation surface is `tests/models/multimodal/generation/test_nemotron_parse.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +5/-7 (12 lines); hunks: -14,7 +14,9; -85,7 +87,7 @@ def run_test(; symbols: DummyLogprobs, run_test, test_models, touching `DummyLogprobs, run_test, test_models`.
- Code diff details:
  - `tests/models/multimodal/generation/test_nemotron_parse.py` modified +5/-7 (12 lines); hunks: -14,7 +14,9; -85,7 +87,7 @@ def run_test(; symbols: DummyLogprobs, run_test, test_models
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -14,7 +14,9 @@
-PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown>"
+PROMPT = (
+    "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
+)
@@ -85,7 +87,7 @@ def run_test(
-                use_cache=False,  # HF Nemotron Parse crashes here without this
```

- Reviewed files:
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +5/-7
- Risk and verification: The diff ships test coverage in `tests/conftest.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42641 - [Bugfix] Fix LM detection for Nemotron Parse

- Link: https://github.com/vllm-project/vllm/pull/42641
- Status/date: merged / 2026-05-14
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42641 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_parse.py`; associated commits `b8a25d0e1216`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +5/-1, 20 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix LM detection for Nemotron Parse"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_parse.py`; technical summary: Covers "[Bugfix] Fix LM detection for Nemotron Parse"; the main implementation surface is `vllm/model_executor/models/nemotron_parse.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_parse.py` modified +3/-0 (3 lines); hunks: -281,6 +281,9 @@ def __init__(; symbols: __init__, embed_input_ids, forward, touching `__init__, embed_input_ids, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_parse.py` modified +3/-0 (3 lines); hunks: -281,6 +281,9 @@ def __init__(; symbols: __init__, embed_input_ids, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -281,6 +281,9 @@ def __init__(
+    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
+        return self.embed_tokens(input_ids)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/interfaces.py`, `vllm/model_executor/models/nemotron_parse.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41233 - [Bugfix][Hybrid][NemotronH] Fix mamba_cache_mode=all + speculative decoding crash

- Link: https://github.com/vllm-project/vllm/pull/41233
- Status/date: merged / 2026-05-18
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/41233 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 10 files, +568/-117, 960 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix][Hybrid][NemotronH] Fix mamba_cache_mode=all + speculative decoding crash"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/layers/mamba/mamba_mixer2.py`, `vllm/model_executor/models/config.py`, `tests/v1/attention/test_mamba_update_block_table.py`; technical summary: Covers "[Bugfix][Hybrid][NemotronH] Fix mamba_cache_mode=all + speculative decoding crash"; the main implementation surface is `vllm/model_executor/layers/mamba/mamba_mixer2.py`, `vllm/model_executor/models/config.py`, `tests/v1/attention/test_mamba_update_block_table.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-12 (50 lines); hunks: -502,6 +502,12 @@ def __init__(; -755,6 +761,14 @@ def conv_ssm_forward(; symbols: __init__, conv_ssm_forward, touching `__init__, conv_ssm_forward`; `vllm/model_executor/models/config.py` modified +9/-20 (29 lines); hunks: -350,26 +350,15 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig...; symbols: verify_and_update_config, touching `verify_and_update_config`; `tests/v1/attention/test_mamba_update_block_table.py` modified +271/-4 (275 lines); hunks: -32,17 +32,25 @@ class _ConcreteMambaBuilder(; -59,7 +67,7 @@ def test_update_block_table_copies_block_idx_to_persistent_buf...; symbols: _ConcreteMambaBuilder, _make_vllm_config, test_update_block_table_copies_block_idx_to_persistent_buffers, touching `_ConcreteMambaBuilder, _make_vllm_config, test_update_block_table_copies_block_idx_to_persistent_buffers`; `vllm/v1/worker/mamba_utils.py` modified +108/-51 (159 lines); hunks: -144,6 +144,24 @@ def do_mamba_copy_block(copy_bufs: MambaCopyBuffers):; -165,16 +183,7 @@ def preprocess_mamba(; symbols: do_mamba_copy_block, cleanup_mamba_state_idx, preprocess_mamba, touching `do_mamba_copy_block, cleanup_mamba_state_idx, preprocess_mamba`.
- Code diff details:
  - `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-12 (50 lines); hunks: -502,6 +502,12 @@ def __init__(; -755,6 +761,14 @@ def conv_ssm_forward(; symbols: __init__, conv_ssm_forward
  - `vllm/model_executor/models/config.py` modified +9/-20 (29 lines); hunks: -350,26 +350,15 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig...; symbols: verify_and_update_config
  - `tests/v1/attention/test_mamba_update_block_table.py` modified +271/-4 (275 lines); hunks: -32,17 +32,25 @@ class _ConcreteMambaBuilder(; -59,7 +67,7 @@ def test_update_block_table_copies_block_idx_to_persistent_buf...; symbols: _ConcreteMambaBuilder, _make_vllm_config, test_update_block_table_copies_block_idx_to_persistent_buffers
  - `vllm/v1/worker/mamba_utils.py` modified +108/-51 (159 lines); hunks: -144,6 +144,24 @@ def do_mamba_copy_block(copy_bufs: MambaCopyBuffers):; -165,16 +183,7 @@ def preprocess_mamba(; symbols: do_mamba_copy_block, cleanup_mamba_state_idx, preprocess_mamba
  - `vllm/v1/attention/backends/mamba_attn.py` modified +77/-9 (86 lines); hunks: -56,6 +56,7 @@ class BaseMambaAttentionMetadata:; -108,12 +109,13 @@ def __init__(; symbols: BaseMambaAttentionMetadata, __init__, build_for_cudagraph_capture, build
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/mamba/mamba_mixer2.py
@@ -502,6 +502,12 @@ def __init__(
+        if self.num_spec > 0:
+            self.register_buffer(
+                "_decode_state_offsets",
+                torch.arange(1 + self.num_spec, dtype=torch.int32).unsqueeze(0),
+                persistent=False,
+            )
diff -- vllm/model_executor/models/config.py
@@ -350,26 +350,15 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
-                if (
-                    model_config.supports_mamba_prefix_caching
-                    and vllm_config.speculative_config is not None
-                ):
-                    cache_config.mamba_cache_mode = "align"
-                    logger.warning(
diff -- tests/v1/attention/test_mamba_update_block_table.py
@@ -32,17 +32,25 @@ class _ConcreteMambaBuilder(
```

- Reviewed files:
  - runtime: `vllm/model_executor/layers/mamba/mamba_mixer2.py` modified +38/-12; `vllm/model_executor/models/config.py` modified +9/-20; `vllm/v1/worker/mamba_utils.py` modified +108/-51; `vllm/v1/attention/backends/mamba_attn.py` modified +77/-9; `vllm/v1/worker/gpu_model_runner.py` modified +41/-11; `vllm/v1/attention/backends/utils.py` modified +4/-2
  - tests: `tests/v1/attention/test_mamba_update_block_table.py` modified +271/-4; `tests/v1/e2e/general/test_mamba_prefix_cache.py` modified +14/-6
- Risk and verification: The diff ships test coverage in `tests/v1/attention/test_mamba_update_block_table.py`, `tests/v1/e2e/general/test_mamba_prefix_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43130 - [Spec Decode] Support non-MTP speculation for NemotronH

- Link: https://github.com/vllm-project/vllm/pull/43130
- Status/date: merged / 2026-05-20
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/43130 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `0a508743d42a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +16/-2, 60 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec Decode] Support non-MTP speculation for NemotronH"; model line: Nemotron Super; category: model support/runtime entry; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[Spec Decode] Support non-MTP speculation for NemotronH"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +16/-2 (18 lines); hunks: -64,9 +64,12; -539,7 +542,7 @@ def forward(; symbols: forward, NemotronHModel, __init__, touching `forward, NemotronHModel, __init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +16/-2 (18 lines); hunks: -64,9 +64,12; -539,7 +542,7 @@ def forward(; symbols: forward, NemotronHModel, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -64,9 +64,12 @@
+    EagleModelMixin,
+    SupportsEagle,
+    SupportsEagle3,
@@ -539,7 +542,7 @@ def forward(
-class NemotronHModel(nn.Module):
+class NemotronHModel(nn.Module, EagleModelMixin):
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +16/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42124 - Add LM head quantization support for ModelOpt

- Link: https://github.com/vllm-project/vllm/pull/42124
- Status/date: merged / 2026-05-26
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/42124 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +220/-5, 315 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add LM head quantization support for ModelOpt"; model line: Nemotron Super; category: performance/backend optimization; main diff: `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py`; technical summary: Covers "Add LM head quantization support for ModelOpt"; the main implementation surface is `tests/model_executor/test_qwen3_5_quantization.py`, `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/layers/quantization/modelopt.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config, touching `test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config`; `tests/model_executor/test_nemotron_h_quantization.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: test_nemotron_h_lm_head_receives_quant_config, touching `test_nemotron_h_lm_head_receives_quant_config`; `vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4 (9 lines); hunks: -85,6 +85,7; -187,7 +188,7 @@ def get_quant_method(; symbols: get_quant_method, touching `get_quant_method`; `vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0 (7 lines); hunks: -290,6 +290,7 @@ def __init__(; -438,6 +439,12 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: __init__, weight_loader, touching `__init__, weight_loader`.
- Code diff details:
  - `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0 (78 lines); hunks: -0,0 +1,78; symbols: test_qwen3_5_lm_head_receives_quant_config, test_qwen3_5_mtp_lm_head_receives_quant_config
  - `tests/model_executor/test_nemotron_h_quantization.py` added +34/-0 (34 lines); hunks: -0,0 +1,34; symbols: test_nemotron_h_lm_head_receives_quant_config
  - `vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4 (9 lines); hunks: -85,6 +85,7; -187,7 +188,7 @@ def get_quant_method(; symbols: get_quant_method
  - `vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0 (7 lines); hunks: -290,6 +290,7 @@ def __init__(; -438,6 +439,12 @@ def weight_loader(self, param: Parameter, loaded_weight: to...; symbols: __init__, weight_loader
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-0 (1 lines); hunks: -875,6 +875,7 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/model_executor/test_qwen3_5_quantization.py
@@ -0,0 +1,78 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import Mock, patch
+def test_qwen3_5_lm_head_receives_quant_config():
+    from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLMBase
+    mock_quant_config = Mock()
diff -- tests/model_executor/test_nemotron_h_quantization.py
@@ -0,0 +1,34 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from unittest.mock import Mock, patch
+def test_nemotron_h_lm_head_receives_quant_config():
+    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM
+    mock_quant_config = Mock()
diff -- vllm/model_executor/layers/quantization/modelopt.py
@@ -85,6 +85,7 @@
```

- Reviewed files:
  - tests: `tests/model_executor/test_qwen3_5_quantization.py` added +78/-0; `tests/model_executor/test_nemotron_h_quantization.py` added +34/-0; `tests/quantization/test_modelopt.py` modified +93/-1
  - runtime: `vllm/model_executor/layers/quantization/modelopt.py` modified +5/-4; `vllm/model_executor/layers/vocab_parallel_embedding.py` modified +7/-0; `vllm/model_executor/models/nemotron_h.py` modified +1/-0; `vllm/model_executor/models/qwen3_5.py` modified +1/-0; `vllm/model_executor/models/qwen3_5_mtp.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `tests/model_executor/test_nemotron_h_quantization.py`, `tests/model_executor/test_qwen3_5_quantization.py`, `tests/quantization/test_modelopt.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #43581 - [Model][Bugfix] Rename weight_mapper to hf_to_vllm_mapper in LlamaNemotronVL pooling models

- Link: https://github.com/vllm-project/vllm/pull/43581
- Status/date: merged / 2026-05-28
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/43581 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_vl.py`; associated commits `4ec28173139c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-4, 29 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model][Bugfix] Rename weight_mapper to hf_to_vllm_mapper in LlamaNemotronVL pooling models"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_vl.py`; technical summary: Covers "[Model][Bugfix] Rename weight_mapper to hf_to_vllm_mapper in LlamaNemotronVL pooling models"; the main implementation surface is `vllm/model_executor/models/nemotron_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_vl.py` modified +4/-4 (8 lines); hunks: -477,7 +477,7 @@ class LlamaNemotronVLForEmbedding(LlamaNemotronVLChatModel,...; -533,7 +533,7 @@ def _call_vision_model(self, pixel_values: torch.Tensor) ->...; symbols: LlamaNemotronVLForEmbedding, due, _call_vision_model, load_weights, touching `LlamaNemotronVLForEmbedding, due, _call_vision_model`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +4/-4 (8 lines); hunks: -477,7 +477,7 @@ class LlamaNemotronVLForEmbedding(LlamaNemotronVLChatModel,...; -533,7 +533,7 @@ def _call_vision_model(self, pixel_values: torch.Tensor) ->...; symbols: LlamaNemotronVLForEmbedding, due, _call_vision_model, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -477,7 +477,7 @@ class LlamaNemotronVLForEmbedding(LlamaNemotronVLChatModel, VllmModelForPooling)
-    weight_mapper = WeightsMapper(
+    hf_to_vllm_mapper = WeightsMapper(
@@ -533,7 +533,7 @@ def _call_vision_model(self, pixel_values: torch.Tensor) -> torch.Tensor:
-        return loader.load_weights(weights, mapper=self.weight_mapper)
+        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
@@ -543,8 +543,8 @@ class LlamaNemotronVLForSequenceClassification(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43167 - Remove KV cache scale boilerplate from model weight loading methods

- Link: https://github.com/vllm-project/vllm/pull/43167
- Status/date: merged / 2026-06-05
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 56 files, +88/-731, 1251 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Remove KV cache scale boilerplate from model weight loading methods"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/model_executor/test_eagle_quantization.py`, `vllm/model_executor/models/gpt_oss.py`, `vllm/model_executor/layers/quantization/kv_cache.py`; technical summary: Covers "Remove KV cache scale boilerplate from model weight loading methods"; the main implementation surface is `tests/model_executor/test_eagle_quantization.py`, `vllm/model_executor/models/gpt_oss.py`, `vllm/model_executor/layers/quantization/kv_cache.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/model_executor/test_eagle_quantization.py` modified +0/-56 (56 lines); hunks: -100,32 +100,6 @@ def test_fc_layer_quant_config_usage(default_vllm_config, d...; -183,33 +157,3 @@ def test_eagle3_lm_head_receives_quant_config():; symbols: test_fc_layer_quant_config_usage, test_kv_cache_scale_name_handling, test_kv_cache_scale_name_no_scale, test_maybe_remap_kv_scale_name, touching `test_fc_layer_quant_config_usage, test_kv_cache_scale_name_handling, test_kv_cache_scale_name_no_scale`; `vllm/model_executor/models/gpt_oss.py` modified +0/-46 (46 lines); hunks: -635,52 +635,6 @@ def _get_moe_weight_dtype(layer_id: int = 0) -> str | None:; symbols: _get_moe_weight_dtype, kv_cache_scale_loader, touching `_get_moe_weight_dtype, kv_cache_scale_loader`; `vllm/model_executor/layers/quantization/kv_cache.py` modified +28/-4 (32 lines); hunks: -15,6 +15,30; -37,11 +61,11 @@ def create_weights(self, layer: torch.nn.Module):; symbols: KVCacheScaleParameter, __new__, weight_loader, BaseKVCacheMethod, touching `KVCacheScaleParameter, __new__, weight_loader`; `vllm/model_executor/layers/quantization/fp8.py` modified +12/-19 (31 lines); hunks: -207,25 +207,18 @@ def get_quant_method(; symbols: get_quant_method, get_cache_scale, get_cache_scale_mapper, CopyNumelCounter, touching `get_quant_method, get_cache_scale, get_cache_scale_mapper`.
- Code diff details:
  - `tests/model_executor/test_eagle_quantization.py` modified +0/-56 (56 lines); hunks: -100,32 +100,6 @@ def test_fc_layer_quant_config_usage(default_vllm_config, d...; -183,33 +157,3 @@ def test_eagle3_lm_head_receives_quant_config():; symbols: test_fc_layer_quant_config_usage, test_kv_cache_scale_name_handling, test_kv_cache_scale_name_no_scale, test_maybe_remap_kv_scale_name
  - `vllm/model_executor/models/gpt_oss.py` modified +0/-46 (46 lines); hunks: -635,52 +635,6 @@ def _get_moe_weight_dtype(layer_id: int = 0) -> str | None:; symbols: _get_moe_weight_dtype, kv_cache_scale_loader
  - `vllm/model_executor/layers/quantization/kv_cache.py` modified +28/-4 (32 lines); hunks: -15,6 +15,30; -37,11 +61,11 @@ def create_weights(self, layer: torch.nn.Module):; symbols: KVCacheScaleParameter, __new__, weight_loader, BaseKVCacheMethod
  - `vllm/model_executor/layers/quantization/fp8.py` modified +12/-19 (31 lines); hunks: -207,25 +207,18 @@ def get_quant_method(; symbols: get_quant_method, get_cache_scale, get_cache_scale_mapper, CopyNumelCounter
  - `vllm/model_executor/layers/quantization/quark/quark.py` modified +10/-20 (30 lines); hunks: -646,26 +646,16 @@ def get_scheme(; symbols: get_scheme, get_cache_scale, get_cache_scale_mapper, QuarkLinearMethod
- Key code excerpts:

```diff
diff -- tests/model_executor/test_eagle_quantization.py
@@ -100,32 +100,6 @@ def test_fc_layer_quant_config_usage(default_vllm_config, dist_init, device) ->
-def test_kv_cache_scale_name_handling():
-    # Mock a quant config that supports cache scales
-    mock_quant_config = Mock()
-    mock_quant_config.get_cache_scale = Mock(return_value="layers.0.self_attn.kv_scale")
-    # Condition check in load_weights
-    name = "layers.0.self_attn.k_proj.weight"
diff -- vllm/model_executor/models/gpt_oss.py
@@ -635,52 +635,6 @@ def _get_moe_weight_dtype(layer_id: int = 0) -> str | None:
-            def kv_cache_scale_loader(
-                quant_config: QuantizationConfig,
-                name: str,
-                params_dict: dict[str, typing.Any],
-                weight: torch.Tensor,
-                default_weight_loader: Callable[..., None],
diff -- vllm/model_executor/layers/quantization/kv_cache.py
@@ -15,6 +15,30 @@
```

- Reviewed files:
  - tests: `tests/model_executor/test_eagle_quantization.py` modified +0/-56
  - runtime: `vllm/model_executor/models/gpt_oss.py` modified +0/-46; `vllm/model_executor/layers/quantization/kv_cache.py` modified +28/-4; `vllm/model_executor/layers/quantization/fp8.py` modified +12/-19; `vllm/model_executor/layers/quantization/quark/quark.py` modified +10/-20; `vllm/model_executor/models/llama4.py` modified +3/-18; `vllm/model_executor/models/glm_ocr_mtp.py` modified +4/-13
- Risk and verification: The diff ships test coverage in `tests/model_executor/test_eagle_quantization.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41184 - [MoE Refactor] FusedMoE/MoERunner inversion refactor

- Link: https://github.com/vllm-project/vllm/pull/41184
- Status/date: merged / 2026-06-08
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 90 files, +2734/-2027, 7329 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MoE Refactor] FusedMoE/MoERunner inversion refactor"; model line: Nemotron Super; category: performance/backend optimization; main diff: `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/layers/fused_moe/routed_experts.py`, `vllm/model_executor/layers/fused_moe/runner/moe_runner.py`; technical summary: Covers "[MoE Refactor] FusedMoE/MoERunner inversion refactor"; the main implementation surface is `vllm/model_executor/layers/fused_moe/layer.py`, `vllm/model_executor/layers/fused_moe/routed_experts.py`, `vllm/model_executor/layers/fused_moe/runner/moe_runner.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/layers/fused_moe/layer.py` modified +314/-1334 (1648 lines); hunks: -1,1424 +1,404; symbols: FusedMoeWeightScaleSupported, make_parallel_config, FusedMoE, determine_expert_counts, touching `FusedMoeWeightScaleSupported, make_parallel_config, FusedMoE`; `vllm/model_executor/layers/fused_moe/routed_experts.py` added +1144/-0 (1144 lines); hunks: -0,0 +1,1144; symbols: FusedMoeWeightScaleSupported, RoutedExperts, __init__, _replace_quant_method, touching `FusedMoeWeightScaleSupported, RoutedExperts, __init__`; `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` modified +257/-82 (339 lines); hunks: -1,28 +1,39; -43,8 +54,23; symbols: register_layer_for_moe_forward_op, get_layer_from_name, _moe_forward, touching `register_layer_for_moe_forward_op, get_layer_from_name, _moe_forward`; `vllm/lora/layers/fused_moe.py` modified +76/-43 (119 lines); hunks: -10,7 +10,7; -25,15 +25,24; symbols: FusedMoEWithLoRA, __init__, touching `FusedMoEWithLoRA, __init__`.
- Code diff details:
  - `vllm/model_executor/layers/fused_moe/layer.py` modified +314/-1334 (1648 lines); hunks: -1,1424 +1,404; symbols: FusedMoeWeightScaleSupported, make_parallel_config, FusedMoE, determine_expert_counts
  - `vllm/model_executor/layers/fused_moe/routed_experts.py` added +1144/-0 (1144 lines); hunks: -0,0 +1,1144; symbols: FusedMoeWeightScaleSupported, RoutedExperts, __init__, _replace_quant_method
  - `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` modified +257/-82 (339 lines); hunks: -1,28 +1,39; -43,8 +54,23; symbols: register_layer_for_moe_forward_op, get_layer_from_name, _moe_forward
  - `vllm/lora/layers/fused_moe.py` modified +76/-43 (119 lines); hunks: -10,7 +10,7; -25,15 +25,24; symbols: FusedMoEWithLoRA, __init__
  - `vllm/model_executor/model_loader/weight_utils.py` modified +106/-1 (107 lines); hunks: -13,7 +13,7; -1633,3 +1633,108 @@ def maybe_remap_kv_scale_name(name: str, params_dict: di...; symbols: maybe_remap_kv_scale_name, maybe_remap_moe_expert_param_name, remap_moe_expert_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/fused_moe/layer.py
@@ -1,1424 +1,404 @@
-from collections.abc import Callable, Iterable
-from enum import Enum
-from typing import Literal, cast, overload
+from collections.abc import Callable
+from typing import Any
-from torch.nn.parameter import UninitializedParameter
diff -- vllm/model_executor/layers/fused_moe/routed_experts.py
@@ -0,0 +1,1144 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from collections.abc import Callable, Iterable
+from enum import Enum
+from typing import TYPE_CHECKING, Any, Literal, cast, overload
+import torch
diff -- vllm/model_executor/layers/fused_moe/runner/moe_runner.py
@@ -1,28 +1,39 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/layers/fused_moe/layer.py` modified +314/-1334; `vllm/model_executor/layers/fused_moe/routed_experts.py` added +1144/-0; `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` modified +257/-82; `vllm/lora/layers/fused_moe.py` modified +76/-43; `vllm/model_executor/model_loader/weight_utils.py` modified +106/-1; `vllm/model_executor/layers/fused_moe/runner/moe_runner_interface.py` modified +102/-2
- Risk and verification: The diff ships test coverage in `tests/distributed/test_eplb_fused_moe_layer.py`, `tests/distributed/test_eplb_fused_moe_layer_dep_nvfp4.py`, `tests/kernels/moe/modular_kernel_tools/common.py`, `tests/kernels/moe/modular_kernel_tools/parallel_utils.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39091 - [Bugfix][Reasoning] Nemotron V3: surface reasoning as content when thinking is unterminated

- Link: https://github.com/vllm-project/vllm/pull/39091
- Status/date: merged / 2026-06-10
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/39091 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; associated commits `4882fd763282`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +163/-10, 237 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix][Reasoning] Nemotron V3: surface reasoning as content when thinking is unterminated"; model line: Nemotron Super; category: bug fix; main diff: `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/parser/abstract_parser.py`; technical summary: Covers "[Bugfix][Reasoning] Nemotron V3: surface reasoning as content when thinking is unterminated"; the main implementation surface is `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_reasoning_parser.py`, `vllm/parser/abstract_parser.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +118/-2 (120 lines); hunks: -8,7 +8,9; -106,7 +108,7 @@ def test_nemotron_v3_reasoning(; symbols: test_nemotron_v3_reasoning, test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_without_thinking_moves_into_content, test_nemotron_v3_force_nonempty_content_returns_content, touching `test_nemotron_v3_reasoning, test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_without_thinking_moves_into_content`; `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +22/-7 (29 lines); hunks: -14,20 +14,35 @@ class NemotronV3ReasoningParser(DeepSeekR1ReasoningParser):; symbols: NemotronV3ReasoningParser, extract_reasoning, _should_force_content, get_streaming_fallback_content, touching `NemotronV3ReasoningParser, extract_reasoning, _should_force_content`; `vllm/parser/abstract_parser.py` modified +23/-1 (24 lines); hunks: -776,6 +776,28 @@ def _append_unstreamed_tool_args(; -883,6 +905,6 @@ def parse_delta(; symbols: _append_unstreamed_tool_args, finalize_generation, parse, parse_delta, touching `_append_unstreamed_tool_args, finalize_generation, parse`.
- Code diff details:
  - `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +118/-2 (120 lines); hunks: -8,7 +8,9; -106,7 +108,7 @@ def test_nemotron_v3_reasoning(; symbols: test_nemotron_v3_reasoning, test_nemotron_v3_without_thinking_returns_content, test_nemotron_v3_without_thinking_moves_into_content, test_nemotron_v3_force_nonempty_content_returns_content
  - `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +22/-7 (29 lines); hunks: -14,20 +14,35 @@ class NemotronV3ReasoningParser(DeepSeekR1ReasoningParser):; symbols: NemotronV3ReasoningParser, extract_reasoning, _should_force_content, get_streaming_fallback_content
  - `vllm/parser/abstract_parser.py` modified +23/-1 (24 lines); hunks: -776,6 +776,28 @@ def _append_unstreamed_tool_args(; -883,6 +905,6 @@ def parse_delta(; symbols: _append_unstreamed_tool_args, finalize_generation, parse, parse_delta
- Key code excerpts:

```diff
diff -- tests/reasoning/test_nemotron_v3_reasoning_parser.py
@@ -8,7 +8,9 @@
+from vllm.parser.abstract_parser import DelegatingParser
+from vllm.reasoning.nemotron_v3_reasoning_parser import NemotronV3ReasoningParser
@@ -106,7 +108,7 @@ def test_nemotron_v3_reasoning(
-def test_nemotron_v3_without_thinking_returns_content(
+def test_nemotron_v3_without_thinking_moves_into_content(
@@ -124,11 +126,13 @@ def test_nemotron_v3_without_thinking_returns_content(
diff -- vllm/reasoning/nemotron_v3_reasoning_parser.py
@@ -14,20 +14,35 @@ class NemotronV3ReasoningParser(DeepSeekR1ReasoningParser):
-    def extract_reasoning(
-        self, model_output: str, request: ChatCompletionRequest | ResponsesRequest
-    ) -> tuple[str | None, str | None]:
-        reasoning, final_content = super().extract_reasoning(model_output, request)
+    def _should_force_content(
+        self, request: ChatCompletionRequest | ResponsesRequest
diff -- vllm/parser/abstract_parser.py
@@ -776,6 +776,28 @@ def _append_unstreamed_tool_args(
```

- Reviewed files:
  - tests: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +118/-2
  - runtime: `vllm/reasoning/nemotron_v3_reasoning_parser.py` modified +22/-7; `vllm/parser/abstract_parser.py` modified +23/-1
- Risk and verification: The diff ships test coverage in `tests/reasoning/test_nemotron_v3_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45128 - [Model] Remove InternLMForCausalLM registry alias

- Link: https://github.com/vllm-project/vllm/pull/45128
- Status/date: merged / 2026-06-11
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/45128 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 14 files, +1/-17, 123 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Remove InternLMForCausalLM registry alias"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/models/registry.py`, `vllm/model_executor/models/registry.py`, `docs/models/supported_models.md`; technical summary: Covers "[Model] Remove InternLMForCausalLM registry alias"; the main implementation surface is `tests/models/registry.py`, `vllm/model_executor/models/registry.py`, `docs/models/supported_models.md`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/models/registry.py` modified +0/-3 (3 lines); hunks: -338,9 +338,6 @@ def check_available_online(; symbols: check_available_online, touching `check_available_online`; `vllm/model_executor/models/registry.py` modified +1/-1 (2 lines); hunks: -140,7 +140,6; -715,6 +714,7; `docs/models/supported_models.md` modified +0/-1 (1 lines); hunks: -423,7 +423,6 @@ th {; `vllm/model_executor/models/apertus.py` modified +0/-1 (1 lines); hunks: -252,7 +252,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/registry.py` modified +0/-3 (3 lines); hunks: -338,9 +338,6 @@ def check_available_online(; symbols: check_available_online
  - `vllm/model_executor/models/registry.py` modified +1/-1 (2 lines); hunks: -140,7 +140,6; -715,6 +714,7
  - `docs/models/supported_models.md` modified +0/-1 (1 lines); hunks: -423,7 +423,6 @@ th {
  - `vllm/model_executor/models/apertus.py` modified +0/-1 (1 lines); hunks: -252,7 +252,6 @@ def __init__(; symbols: __init__
  - `vllm/model_executor/models/exaone.py` modified +0/-1 (1 lines); hunks: -243,7 +243,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/registry.py
@@ -338,9 +338,6 @@ def check_available_online(
-    "InternLMForCausalLM": _HfExamplesInfo(
-        "internlm/internlm-chat-7b", trust_remote_code=True
-    ),
diff -- vllm/model_executor/models/registry.py
@@ -140,7 +140,6 @@
-    "InternLMForCausalLM": ("llama", "LlamaForCausalLM"),
@@ -715,6 +714,7 @@
+    "InternLMForCausalLM": "0.23.0",
diff -- docs/models/supported_models.md
@@ -423,7 +423,6 @@ th {
-| `InternLMForCausalLM` | InternLM | `internlm/internlm-7b`, `internlm/internlm-chat-7b`, etc. | ✅︎ | ✅︎ |
diff -- vllm/model_executor/models/apertus.py
@@ -252,7 +252,6 @@ def __init__(
-        # Support internlm/internlm-7b with bias
diff -- vllm/model_executor/models/exaone.py
@@ -243,7 +243,6 @@ def __init__(
```

- Reviewed files:
  - tests: `tests/models/registry.py` modified +0/-3
  - runtime: `vllm/model_executor/models/registry.py` modified +1/-1; `vllm/model_executor/models/apertus.py` modified +0/-1; `vllm/model_executor/models/exaone.py` modified +0/-1; `vllm/model_executor/models/exaone4.py` modified +0/-1; `vllm/model_executor/models/exaone_moe.py` modified +0/-1; `vllm/model_executor/models/granite.py` modified +0/-1
  - docs: `docs/models/supported_models.md` modified +0/-1
- Risk and verification: The diff ships test coverage in `tests/distributed/test_pipeline_parallel.py`, `tests/models/registry.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #45755 - [Frontend] [Parser] Migrate Nemotron V3 to streaming parser engine

- Link: https://github.com/vllm-project/vllm/pull/45755
- Status/date: merged / 2026-06-16
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/45755 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `tests/parser/engine/test_nemotron_v3.py`, `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/parser/nemotron_v3.py`, `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py`; associated commits `f3858d5422f0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 12 files, +768/-169, 1174 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Frontend] [Parser] Migrate Nemotron V3 to streaming parser engine"; model line: Nemotron Super; category: docs/tests/CI; main diff: `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py`, `tests/parser/engine/test_nemotron_v3.py`; technical summary: Covers "[Frontend] [Parser] Migrate Nemotron V3 to streaming parser engine"; the main implementation surface is `tests/reasoning/test_nemotron_v3_reasoning_parser.py`, `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py`, `tests/parser/engine/test_nemotron_v3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +6/-2 (8 lines); hunks: -9,8 +9,8; -27,6 +27,7 @@ def __init__(self):; symbols: __init__, get_vocab, tokenize, convert_tokens_to_string, touching `__init__, get_vocab, tokenize`; `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; `tests/parser/engine/test_nemotron_v3.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: _make_request, parser, TestNemotronSwap, test_enable_thinking_false_swaps, touching `_make_request, parser, TestNemotronSwap`; `vllm/parser/nemotron_v3.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: nemotron_v3_config, NemotronV3Parser, __init__, _reset, touching `nemotron_v3_config, NemotronV3Parser, __init__`.
- Code diff details:
  - `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +6/-2 (8 lines); hunks: -9,8 +9,8; -27,6 +27,7 @@ def __init__(self):; symbols: __init__, get_vocab, tokenize, convert_tokens_to_string
  - `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `tests/parser/engine/test_nemotron_v3.py` added +302/-0 (302 lines); hunks: -0,0 +1,302; symbols: _make_request, parser, TestNemotronSwap, test_enable_thinking_false_swaps
  - `vllm/parser/nemotron_v3.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: nemotron_v3_config, NemotronV3Parser, __init__, _reset
- Key code excerpts:

```diff
diff -- tests/reasoning/test_nemotron_v3_reasoning_parser.py
@@ -9,8 +9,8 @@
+from vllm.parser.engine.registered_adapters import NemotronV3ParserReasoningAdapter
-from vllm.reasoning.nemotron_v3_reasoning_parser import NemotronV3ReasoningParser
@@ -27,6 +27,7 @@ def __init__(self):
+        self._inv_vocab = {v: k for k, v in self._vocab.items()}
@@ -42,6 +43,9 @@ def tokenize(self, text: str) -> list[str]:
+    def decode(self, token_ids: list[int]) -> str:
diff -- vllm/reasoning/nemotron_v3_engine_reasoning_parser.py
@@ -0,0 +1,8 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+from vllm.parser.engine.registered_adapters import (
+    NemotronV3ParserReasoningAdapter,
+)
+__all__ = ["NemotronV3ParserReasoningAdapter"]
diff -- tests/parser/engine/test_nemotron_v3.py
@@ -0,0 +1,302 @@
```

- Reviewed files:
  - tests: `tests/reasoning/test_nemotron_v3_reasoning_parser.py` modified +6/-2; `tests/parser/engine/test_nemotron_v3.py` added +302/-0
  - runtime: `vllm/reasoning/nemotron_v3_engine_reasoning_parser.py` added +8/-0; `vllm/parser/nemotron_v3.py` added +113/-0
- Risk and verification: The diff ships test coverage in `tests/parser/engine/test_delegating_replay.py`, `tests/parser/engine/test_nemotron_v3.py`, `tests/parser/engine/test_replay.py`, `tests/parser/engine/trace_builder.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42727 - fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config

- Link: https://github.com/vllm-project/vllm/pull/42727
- Status/date: merged / 2026-06-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 20 files, +579/-428, 1485 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py`; technical summary: Covers "fix(quantization): Fix AWQ dequantize on Intel XPU and refactor AutoAWQ config"; the main implementation surface is `vllm/model_executor/layers/quantization/auto_awq.py`, `vllm/model_executor/layers/quantization/awq.py`, `vllm/model_executor/layers/quantization/moe_wna16.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71 (356 lines); hunks: -1,14 +1,15; -36,7 +37,6; symbols: _noop_loader, AWQMarlinConfig, for, AutoAWQConfig, touching `_noop_loader, AWQMarlinConfig, for`; `vllm/model_executor/layers/quantization/awq.py` removed +0/-286 (286 lines); hunks: -1,286 +0,0; symbols: AWQConfig, for, __init__, __repr__, touching `AWQConfig, for, __init__`; `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24 (32 lines); hunks: -27,9 +27,6; -55,10 +52,8 @@ def __init__(; symbols: __init__, is_moe_wna16_compatible, get_quant_method, touching `__init__, is_moe_wna16_compatible, get_quant_method`; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10 (20 lines); hunks: -728,18 +728,18 @@ def _process_weights_cpu(; -753,7 +753,7 @@ def _process_weights_cpu(; symbols: _process_weights_cpu, convert_to_wna16_moe_kernel_format, touching `_process_weights_cpu, convert_to_wna16_moe_kernel_format`.
- Code diff details:
  - `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71 (356 lines); hunks: -1,14 +1,15; -36,7 +37,6; symbols: _noop_loader, AWQMarlinConfig, for, AutoAWQConfig
  - `vllm/model_executor/layers/quantization/awq.py` removed +0/-286 (286 lines); hunks: -1,286 +0,0; symbols: AWQConfig, for, __init__, __repr__
  - `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24 (32 lines); hunks: -27,9 +27,6; -55,10 +52,8 @@ def __init__(; symbols: __init__, is_moe_wna16_compatible, get_quant_method
  - `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10 (20 lines); hunks: -728,18 +728,18 @@ def _process_weights_cpu(; -753,7 +753,7 @@ def _process_weights_cpu(; symbols: _process_weights_cpu, convert_to_wna16_moe_kernel_format
  - `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` modified +11/-9 (20 lines); hunks: -8,9 +8,8; -125,12 +124,12 @@ def _build_awq_method(self):; symbols: _build_awq_method
- Key code excerpts:

```diff
diff -- vllm/model_executor/layers/quantization/auto_awq.py
@@ -1,14 +1,15 @@
-from typing import TYPE_CHECKING, Any
+from typing import TYPE_CHECKING, Any, Union
+from vllm import _custom_ops as ops
@@ -36,7 +37,6 @@
-from vllm.model_executor.layers.quantization.awq import AWQConfig
@@ -55,7 +55,10 @@
diff -- vllm/model_executor/layers/quantization/awq.py
@@ -1,286 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-from typing import TYPE_CHECKING, Any, Union
-import torch
-from safetensors.torch import _TYPES as _SAFETENSORS_TO_TORCH_DTYPE
-from transformers import PretrainedConfig
diff -- vllm/model_executor/layers/quantization/moe_wna16.py
@@ -27,9 +27,6 @@
```

- Reviewed files:
  - runtime: `vllm/model_executor/layers/quantization/auto_awq.py` renamed +285/-71; `vllm/model_executor/layers/quantization/awq.py` removed +0/-286; `vllm/model_executor/layers/quantization/moe_wna16.py` modified +8/-24; `vllm/model_executor/layers/fused_moe/oracle/int_wna16.py` modified +10/-10; `vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py` modified +11/-9; `vllm/model_executor/layers/quantization/__init__.py` modified +5/-4
- Risk and verification: The diff ships test coverage in `tests/quantization/test_auto_awq.py`, `tests/quantization/test_auto_round.py`, `tests/quantization/test_configs.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46495 - [Bugfix] Fix NemotronLayerNorm1P hardcoded cuda device type

- Link: https://github.com/vllm-project/vllm/pull/46495
- Status/date: merged / 2026-06-24
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/46495 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron.py`; associated commits `ac1fa74616fe`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +10/-8, 35 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix NemotronLayerNorm1P hardcoded cuda device type"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron.py`; technical summary: Covers "[Bugfix] Fix NemotronLayerNorm1P hardcoded cuda device type"; the main implementation surface is `vllm/model_executor/models/nemotron.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron.py` modified +10/-8 (18 lines); hunks: -71,13 +71,14; -100,10 +101,11 @@ def forward(; symbols: _cast_if_autocast_enabled, NemotronLayerNorm1P, forward, touching `_cast_if_autocast_enabled, NemotronLayerNorm1P, forward`.
- Code diff details:
  - `vllm/model_executor/models/nemotron.py` modified +10/-8 (18 lines); hunks: -71,13 +71,14; -100,10 +101,11 @@ def forward(; symbols: _cast_if_autocast_enabled, NemotronLayerNorm1P, forward
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron.py
@@ -71,13 +71,14 @@
-def _cast_if_autocast_enabled(*args):
-    if not torch.is_autocast_enabled():
+def _cast_if_autocast_enabled(device_type: str, *args):
+    if not torch.is_autocast_enabled(device_type):
-    else:
-        return torch.amp.autocast_mode._cast(
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron.py` modified +10/-8
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47440 - fix: ensure no double load of lm head in nemotron mtp

- Link: https://github.com/vllm-project/vllm/pull/47440
- Status/date: merged / 2026-07-07
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/47440 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `7ff656cc8bc7`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-5, 13 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: ensure no double load of lm head in nemotron mtp"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_h_mtp.py`; technical summary: Covers "fix: ensure no double load of lm head in nemotron mtp"; the main implementation surface is `vllm/model_executor/models/nemotron_h_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h_mtp.py` modified +1/-5 (6 lines); hunks: -415,11 +415,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +1/-5 (6 lines); hunks: -415,11 +415,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -415,11 +415,7 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
-            if (
-                not name.startswith("mtp.")
-                and "embeddings" not in name
-                and "lm_head" not in name
-            ):
+            if not name.startswith("mtp.") and "embeddings" not in name:
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +1/-5
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49781 - [Docs] Fix confusing docstring indentation in nemotron_h.py

- Link: https://github.com/vllm-project/vllm/pull/49781
- Status/date: merged / 2026-07-25
- Metadata refresh note: the current GitHub API lookup failed (`command failed: gh api repos/vllm-project/vllm/pulls/49781 gh: API rate limit exceeded for user ID 35585791. If you reach out to GitHub Support for help, please include the requ...`); this previously audited card is retained instead of discarding immutable commit and diff evidence.
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `190be7dad2af`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-2, 10 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] Fix confusing docstring indentation in nemotron_h.py"; model line: Nemotron Super; category: bug fix; main diff: `vllm/model_executor/models/nemotron_h.py`; technical summary: Covers "[Docs] Fix confusing docstring indentation in nemotron_h.py"; the main implementation surface is `vllm/model_executor/models/nemotron_h.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `vllm/model_executor/models/nemotron_h.py` modified +1/-2 (3 lines); hunks: -771,8 +771,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config, touching `get_mamba_state_shape_from_config`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +1/-2 (3 lines); hunks: -771,8 +771,7 @@ def get_mamba_state_shape_from_config(; symbols: get_mamba_state_shape_from_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -771,8 +771,7 @@ def get_mamba_state_shape_from_config(
-            - (when use_replayssm is enabled) the x_cache/dt_cache/B_cache
-              ring-buffer shapes
+            - x_cache/dt_cache/B_cache ring-buffer shapes (use_replayssm only)
```

- Reviewed files:
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50221 - fix(security): enforce audio decode duration limit in NanoNemotronVL

- Link: https://github.com/vllm-project/vllm/pull/50221
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `37c3bdf5a7ef`; preserved from an explicit existing history/skill citation
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +63/-2, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +56/-1 (57 lines); hunks: -1,9 +1,17; -125,3 +133,50 @@ def test_nano_nemotron_vl_requires_sound_encoder_for_sound_...; symbols: _TextOnlyMultiModalConfig, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights, _make_mm_items_with_video_bytes, test_extract_audio_from_videos_passes_max_duration, touching `_TextOnlyMultiModalConfig, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights, _make_mm_items_with_video_bytes`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-1 (8 lines); hunks: -18,6 +18,7; -627,7 +628,12 @@ def _extract_audio_from_videos(; symbols: _extract_audio_from_videos, touching `_extract_audio_from_videos`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +56/-1 (57 lines); hunks: -1,9 +1,17; -125,3 +133,50 @@ def test_nano_nemotron_vl_requires_sound_encoder_for_sound_...; symbols: _TextOnlyMultiModalConfig, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights, _make_mm_items_with_video_bytes, test_extract_audio_from_videos_passes_max_duration
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-1 (8 lines); hunks: -18,6 +18,7; -627,7 +628,12 @@ def _extract_audio_from_videos(; symbols: _extract_audio_from_videos
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -1,9 +1,17 @@
+from unittest.mock import patch
+import numpy as np
-from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
+from vllm import envs
+from vllm.model_executor.models.nano_nemotron_vl import (
+    NanoNemotronVLMultiModalProcessor,
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -18,6 +18,7 @@
+from vllm import envs
@@ -627,7 +628,12 @@ def _extract_audio_from_videos(
-                audio_items.append(load_audio_pyav(BytesIO(video_bytes)))
+                audio_items.append(
+                    load_audio_pyav(
+                        BytesIO(video_bytes),
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +56/-1
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +7/-1
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53121 - Add MTP support for Nemotron VL models

- Link: https://github.com/vllm-project/vllm/pull/53121
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `a7195188a4b4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +10/-2, 40 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_h_mtp.py` modified +6/-2 (8 lines); hunks: -216,7 +216,7 @@ class NemotronHMultiTokenPredictor(nn.Module):; -322,7 +322,7 @@ class NemotronHMTP(nn.Module, SupportsPP):; symbols: NemotronHMultiTokenPredictor, __init__, NemotronHMTP, load_weights, touching `NemotronHMultiTokenPredictor, __init__, NemotronHMTP`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +6/-2 (8 lines); hunks: -216,7 +216,7 @@ class NemotronHMultiTokenPredictor(nn.Module):; -322,7 +322,7 @@ class NemotronHMTP(nn.Module, SupportsPP):; symbols: NemotronHMultiTokenPredictor, __init__, NemotronHMTP, load_weights
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -216,7 +216,7 @@ class NemotronHMultiTokenPredictor(nn.Module):
-        config = vllm_config.model_config.hf_config
+        config = vllm_config.model_config.hf_config.get_text_config()
@@ -322,7 +322,7 @@ class NemotronHMTP(nn.Module, SupportsPP):
-        config = vllm_config.model_config.hf_config
+        config = vllm_config.model_config.hf_config.get_text_config()
@@ -414,6 +414,10 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h_mtp.py`, `vllm/v1/spec_decode/llm_base_proposer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53790 - [Bugfix] NemotronHMTP: add hf_to_vllm_mapper so quant exclusions reach the MTP draft

- Link: https://github.com/vllm-project/vllm/pull/53790
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `85c1365bd971`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-0, 25 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_h_mtp.py` modified +11/-0 (11 lines); hunks: -24,6 +24,7; -312,6 +313,16 @@ def forward(; symbols: forward, NemotronHMTP, touching `forward, NemotronHMTP`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +11/-0 (11 lines); hunks: -24,6 +24,7; -312,6 +313,16 @@ def forward(; symbols: forward, NemotronHMTP
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -24,6 +24,7 @@
+    WeightsMapper,
@@ -312,6 +313,16 @@ def forward(
+    # Quant configs name modules in checkpoint space ("language_model.mtp.layers.0*"),
+    # but this draft is built under "mtp" (maybe_prefix below). SupportsQuant only
+    # re-roots exclude_modules when the model defines a mapper, so without one the
+    # exclusions never match and the MTP experts are wrongly quantized. Mirrors the
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +11/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54574 - [Feature][Spec Decode] MTP with separate (possibly quantized) lm head for nemotron

- Link: https://github.com/vllm-project/vllm/pull/54574
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `40e6042ec83e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +60/-22, 185 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_h_mtp.py` modified +58/-19 (77 lines); hunks: -22,16 +22,20; -214,10 +218,22 @@ def forward(; symbols: forward, NemotronHMultiTokenPredictor, __init__, touching `forward, NemotronHMultiTokenPredictor, __init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +58/-19 (77 lines); hunks: -22,16 +22,20; -214,10 +218,22 @@ def forward(; symbols: forward, NemotronHMultiTokenPredictor, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -22,16 +22,20 @@
-from vllm.model_executor.model_loader.weight_utils import default_weight_loader
+from vllm.model_executor.model_loader.weight_utils import (
+    default_weight_loader,
+    maybe_remap_kv_scale_name,
+)
+    get_draft_quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +58/-19
- Risk and verification: Runtime changes concentrate in `vllm/config/speculative.py`, `vllm/model_executor/models/nemotron_h_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56398 - [Nano-Nemotron] Fix Nano-Nemotron precomputed multimodal embeddings

- Link: https://github.com/vllm-project/vllm/pull/56398
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `a0914ab7d07b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +23/-4, 69 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-4 (15 lines); hunks: -1103,7 +1103,8 @@ def extract_feature(; -1341,7 +1342,7 @@ def _create_final_video_embeddings(; symbols: extract_feature, _parse_and_validate_image_input, _create_final_video_embeddings, _parse_and_validate_video_input, touching `extract_feature, _parse_and_validate_image_input, _create_final_video_embeddings`; `tests/models/multimodal/test_nano_nemotron_vl.py` modified +12/-0 (12 lines); hunks: -5,6 +5,7; -14,6 +15,17; symbols: test_precomputed_multimodal_embeddings, _TextOnlyMultiModalConfig, get_limit_per_prompt, touching `test_precomputed_multimodal_embeddings, _TextOnlyMultiModalConfig, get_limit_per_prompt`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-4 (15 lines); hunks: -1103,7 +1103,8 @@ def extract_feature(; -1341,7 +1342,7 @@ def _create_final_video_embeddings(; symbols: extract_feature, _parse_and_validate_image_input, _create_final_video_embeddings, _parse_and_validate_video_input
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +12/-0 (12 lines); hunks: -5,6 +5,7; -14,6 +15,17; symbols: test_precomputed_multimodal_embeddings, _TextOnlyMultiModalConfig, get_limit_per_prompt
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1103,7 +1103,8 @@ def extract_feature(
-        if image_embeds := kwargs.pop("image_embeds", None):
+        image_embeds = kwargs.pop("image_embeds", None)
+        if image_embeds is not None:
@@ -1341,7 +1342,7 @@ def _create_final_video_embeddings(
-    ) -> NanoNemotronVLVideoPixelInputs | None:
+    ) -> NanoNemotronVLVideoInputs | None:
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -5,6 +5,7 @@
+import torch
@@ -14,6 +15,17 @@
+@pytest.mark.parametrize("input_key", ["image_embeds", "video_embeds"])
+def test_precomputed_multimodal_embeddings(input_key: str):
+    model = object.__new__(NemotronH_Nano_VL_V2)
+    embeds = torch.randn(2, 4, 8)
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +11/-4
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +12/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56401 - [Bugfix] Initialize data parser in Nano-Nemotron audio test

- Link: https://github.com/vllm-project/vllm/pull/56401
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`; associated commits `1b29c508bcb2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-1, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +8/-1 (9 lines); hunks: -11,7 +11,11; -154,6 +158,9 @@ def test_extract_audio_from_videos_passes_max_duration():; symbols: _TextOnlyMultiModalConfig, test_extract_audio_from_videos_passes_max_duration, touching `_TextOnlyMultiModalConfig, test_extract_audio_from_videos_passes_max_duration`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +8/-1 (9 lines); hunks: -11,7 +11,11; -154,6 +158,9 @@ def test_extract_audio_from_videos_passes_max_duration():; symbols: _TextOnlyMultiModalConfig, test_extract_audio_from_videos_passes_max_duration
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -11,7 +11,11 @@
-from vllm.multimodal.parse import MultiModalDataItems, VideoProcessorItems
+from vllm.multimodal.parse import (
+    MultiModalDataItems,
+    MultiModalDataParser,
+    VideoProcessorItems,
+)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +8/-1
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #52301 - [Perf][Nemotron] Skip redundant latent-MoE all-reduce at TP>1 (~13% decode win)

- Link: https://github.com/vllm-project/vllm/pull/52301
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h.py`; associated commits `4bac767695d2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +21/-0, 45 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_h.py` modified +12/-0 (12 lines); hunks: -49,6 +49,7; -204,6 +205,17 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h.py` modified +12/-0 (12 lines); hunks: -49,6 +49,7; -204,6 +205,17 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h.py
@@ -49,6 +49,7 @@
+    UnquantizedLinearMethod,
@@ -204,6 +205,17 @@ def __init__(
+            # A bias-free, unquantized linear commutes with the TP sum
+            # (sum_r W x_r == W sum_r x_r), so one reduce after the transform
+            # suffices. Test the layer, not the model-wide `quant_config`: ModelOpt
+            # excludes the latent projections, so quantized checkpoints still get
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_h.py` modified +12/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/layers/fused_moe/runner/moe_runner.py`, `vllm/model_executor/models/nemotron_h.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #56231 - [LoRA][Nemotron] Add LoRA support for Nemotron VL models (for the language model only)

- Link: https://github.com/vllm-project/vllm/pull/56231
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `a31ec3a68bbb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +34/-2, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nano_nemotron_vl.py` modified +27/-2 (29 lines); hunks: -23,13 +23,15; -897,11 +899,22 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, NemotronH_Nano_VL_V2, _create_final_video_embeddings, touching `get_dummy_mm_data, NemotronH_Nano_VL_V2, _create_final_video_embeddings`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +27/-2 (29 lines); hunks: -23,13 +23,15; -897,11 +899,22 @@ def get_dummy_mm_data(; symbols: get_dummy_mm_data, NemotronH_Nano_VL_V2, _create_final_video_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -23,13 +23,15 @@
+from vllm.lora.layers.base import BaseLayerWithLoRA
+    SupportsLoRA,
@@ -897,11 +899,22 @@ def get_dummy_mm_data(
-    nn.Module, HasInnerState, IsHybrid, SupportsMultiModal, SupportsMultiModalPruning
+    nn.Module,
+    HasInnerState,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +27/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57928 - [MM] Enable device normalization for Llama Nemotron VL Embed/Rerank

- Link: https://github.com/vllm-project/vllm/pull/57928
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`, `vllm/model_executor/models/nemotron_vl.py`, `vllm/transformers_utils/processors/nemotron_vl.py`; associated commits `70dc122f8134`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +132/-20, 230 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +54/-0 (54 lines); hunks: -23,7 +23,13; -52,6 +58,54; symbols: test_device_normalization_matches_cpu_transform, test_device_normalization_rejects_partial_cpu_processing, _run_test, touching `test_device_normalization_matches_cpu_transform, test_device_normalization_rejects_partial_cpu_processing, _run_test`; `vllm/transformers_utils/processors/nemotron_vl.py` modified +44/-8 (52 lines); hunks: -244,20 +244,53 @@ def get_num_image_tokens(; -279,7 +312,10 @@ def _images_to_pixel_values_lst(; symbols: get_num_image_tokens, build_siglip_transform, LlamaNemotronVLEmbedImageProcessor, __init__, touching `get_num_image_tokens, build_siglip_transform, LlamaNemotronVLEmbedImageProcessor`; `vllm/model_executor/models/nemotron_vl.py` modified +20/-0 (20 lines); hunks: -8,6 +8,10; -26,6 +30,8; symbols: LlamaNemotronVLForEmbedding, due, __init__, _init_mlp1, touching `LlamaNemotronVLForEmbedding, due, __init__`.
- Code diff details:
  - `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +54/-0 (54 lines); hunks: -23,7 +23,13; -52,6 +58,54; symbols: test_device_normalization_matches_cpu_transform, test_device_normalization_rejects_partial_cpu_processing, _run_test
  - `vllm/transformers_utils/processors/nemotron_vl.py` modified +44/-8 (52 lines); hunks: -244,20 +244,53 @@ def get_num_image_tokens(; -279,7 +312,10 @@ def _images_to_pixel_values_lst(; symbols: get_num_image_tokens, build_siglip_transform, LlamaNemotronVLEmbedImageProcessor, __init__
  - `vllm/model_executor/models/nemotron_vl.py` modified +20/-0 (20 lines); hunks: -8,6 +8,10; -26,6 +30,8; symbols: LlamaNemotronVLForEmbedding, due, __init__, _init_mlp1
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_llama_nemotron_vl.py
@@ -23,7 +23,13 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
+from vllm.transformers_utils.processors.nemotron_vl import (
+    SIGLIP_MEAN,
+    SIGLIP_STD,
+    LlamaNemotronVLEmbedImageProcessor,
+)
diff -- vllm/transformers_utils/processors/nemotron_vl.py
@@ -244,20 +244,53 @@ def get_num_image_tokens(
-def build_siglip_transform(input_size: int):
+def build_siglip_transform(
+    input_size: int,
+    *,
+    normalize_on_cpu: bool = True,
+):
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -8,6 +8,10 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +54/-0
  - runtime: `vllm/transformers_utils/processors/nemotron_vl.py` modified +44/-8; `vllm/model_executor/models/nemotron_vl.py` modified +20/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53020 - [Bugfix] Tie lm_head.weight for Nemotron Parse when checkpoint omits it

- Link: https://github.com/vllm-project/vllm/pull/53020
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `7cfd23353880`, `83cadd65d9ec`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +19/-1, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1 (11 lines); hunks: -104,7 +104,16 @@ def run_test(; symbols: run_test, test_models, touching `run_test, test_models`; `vllm/model_executor/models/nemotron_parse.py` modified +9/-0 (9 lines); hunks: -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1 (11 lines); hunks: -104,7 +104,16 @@ def run_test(; symbols: run_test, test_models
  - `vllm/model_executor/models/nemotron_parse.py` modified +9/-0 (9 lines); hunks: -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -104,7 +104,16 @@ def run_test(
-@pytest.mark.parametrize("model", ["nvidia/NVIDIA-Nemotron-Parse-v1.2"])
+@pytest.mark.parametrize(
+    "model",
+    [
+        "nvidia/NVIDIA-Nemotron-Parse-v1.2",
+        # v2.0's checkpoint ties lm_head to the decoder's input embeddings
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # Some checkpoints (e.g. compact exports) tie the output head to the
+        # decoder's input embeddings instead of materializing a separate
+        # lm_head.weight tensor.
+        tie_word_embeddings = bool(
+            getattr(config, "tie_word_embeddings", False)
+            or getattr(config.decoder, "tie_word_embeddings", False)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +9/-0
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_nemotron_parse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #59805 - Revert "[Bugfix] Tie lm_head.weight for Nemotron Parse when checkpoint omits it" (#53020)

- Link: https://github.com/vllm-project/vllm/pull/59805
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `7cfd23353880`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +1/-19, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_nemotron_parse.py` modified +1/-10 (11 lines); hunks: -104,16 +104,7 @@ def run_test(; symbols: run_test, test_models, touching `run_test, test_models`; `vllm/model_executor/models/nemotron_parse.py` modified +0/-9 (9 lines); hunks: -568,15 +568,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/multimodal/generation/test_nemotron_parse.py` modified +1/-10 (11 lines); hunks: -104,16 +104,7 @@ def run_test(; symbols: run_test, test_models
  - `vllm/model_executor/models/nemotron_parse.py` modified +0/-9 (9 lines); hunks: -568,15 +568,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -104,16 +104,7 @@ def run_test(
-@pytest.mark.parametrize(
-    "model",
-    [
-        "nvidia/NVIDIA-Nemotron-Parse-v1.2",
-        # v2.0's checkpoint ties lm_head to the decoder's input embeddings
-        # instead of shipping a separate lm_head.weight tensor; this
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -568,15 +568,6 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-        # Some checkpoints (e.g. compact exports) tie the output head to the
-        # decoder's input embeddings instead of materializing a separate
-        # lm_head.weight tensor.
-        tie_word_embeddings = bool(
-            getattr(config, "tie_word_embeddings", False)
-            or getattr(config.decoder, "tie_word_embeddings", False)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +1/-10
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +0/-9
- Risk and verification: The diff ships test coverage in `tests/models/multimodal/generation/test_nemotron_parse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60272 - [Bugfix] Reland #53020: tie lm_head.weight for Nemotron Parse when checkpoint omits it

- Link: https://github.com/vllm-project/vllm/pull/60272
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `775792f2d5cd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +19/-1, 34 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1 (11 lines); hunks: -104,7 +104,16 @@ def run_test(; symbols: run_test, test_models, touching `run_test, test_models`; `vllm/model_executor/models/nemotron_parse.py` modified +9/-0 (9 lines); hunks: -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1 (11 lines); hunks: -104,7 +104,16 @@ def run_test(; symbols: run_test, test_models
  - `vllm/model_executor/models/nemotron_parse.py` modified +9/-0 (9 lines); hunks: -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str...; symbols: __init__
- Key code excerpts:

```diff
diff -- tests/models/multimodal/generation/test_nemotron_parse.py
@@ -104,7 +104,16 @@ def run_test(
-@pytest.mark.parametrize("model", ["nvidia/NVIDIA-Nemotron-Parse-v1.2"])
+@pytest.mark.parametrize(
+    "model",
+    [
+        "nvidia/NVIDIA-Nemotron-Parse-v1.2",
+        # v2.0's checkpoint ties lm_head to the decoder's input embeddings
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -568,6 +568,15 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+        # Some checkpoints (e.g. compact exports) tie the output head to the
+        # decoder's input embeddings instead of materializing a separate
+        # lm_head.weight tensor.
+        tie_word_embeddings = bool(
+            getattr(config, "tie_word_embeddings", False)
+            or getattr(config.decoder, "tie_word_embeddings", False)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/generation/test_nemotron_parse.py` modified +10/-1
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +9/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_nemotron_parse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61401 - [Bugfix] Load and apply Nemotron Super final vision LayerNorm

- Link: https://github.com/vllm-project/vllm/pull/61401
- Status/date: merged / 2026-10-13
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `0838cd6593ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +91/-1, 175 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +57/-0 (57 lines); hunks: -97,6 +97,7 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_onl...; -106,6 +107,8 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_o...; symbols: test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode, test_nano_nemotron_vl_loads_vision_weights_without_sound_encoder, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights, _vision_norm_model, touching `test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode, test_nano_nemotron_vl_loads_vision_weights_without_sound_encoder, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-1 (35 lines); hunks: -1001,6 +1001,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; -1095,6 +1105,8 @@ def extract_feature_dynamic(; symbols: __init__, extract_feature_dynamic, extract_feature, get_mm_mapping, touching `__init__, extract_feature_dynamic, extract_feature`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +57/-0 (57 lines); hunks: -97,6 +97,7 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_onl...; -106,6 +107,8 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_o...; symbols: test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode, test_nano_nemotron_vl_loads_vision_weights_without_sound_encoder, test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights, _vision_norm_model
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-1 (35 lines); hunks: -1001,6 +1001,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: st...; -1095,6 +1105,8 @@ def extract_feature_dynamic(; symbols: __init__, extract_feature_dynamic, extract_feature, get_mm_mapping
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -97,6 +97,7 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode():
+    object.__setattr__(model, "vision_final_layernorm", _MissingMultiModalModule())
@@ -106,6 +107,8 @@ def test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode():
+            ("vision_projector.vision_final_layernorm.weight", object()),
+            ("vision_projector.vision_final_layernorm.bias", object()),
@@ -120,6 +123,7 @@ def test_nano_nemotron_vl_loads_vision_weights_without_sound_encoder():
+    object.__setattr__(model, "vision_final_layernorm", None)
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -1001,6 +1001,16 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
+            # Match the HF vision projector for checkpoints trained with MTP.
+            self.vision_final_layernorm = (
+                nn.LayerNorm(
+                    vit_hidden_size,
+                    eps=getattr(vision_config, "layer_norm_eps", 1e-6),
+                ).to(llm_dtype)
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +57/-0
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #60500 - [Perf][Nemotron-Parse] Do image rescale/normalize on the device

- Link: https://github.com/vllm-project/vllm/pull/60500
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron_parse.py`, `vllm/model_executor/models/nemotron_parse.py`; associated commits `d1d8e6c096b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +184/-4, 256 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/processing/test_nemotron_parse.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _noise_image, test_mm_device_do_normalize, test_array_image_inputs, pixel_values, touching `_noise_image, test_mm_device_do_normalize, test_array_image_inputs`; `vllm/model_executor/models/nemotron_parse.py` modified +88/-3 (91 lines); hunks: -9,11 +9,13; -26,6 +28,7; symbols: get_dummy_mm_data, _to_pil_image, _build_uint8_canvas, NemotronParseMultiModalProcessor, touching `get_dummy_mm_data, _to_pil_image, _build_uint8_canvas`.
- Code diff details:
  - `tests/models/multimodal/processing/test_nemotron_parse.py` added +92/-0 (92 lines); hunks: -0,0 +1,92; symbols: _noise_image, test_mm_device_do_normalize, test_array_image_inputs, pixel_values
  - `vllm/model_executor/models/nemotron_parse.py` modified +88/-3 (91 lines); hunks: -9,11 +9,13; -26,6 +28,7; symbols: get_dummy_mm_data, _to_pil_image, _build_uint8_canvas, NemotronParseMultiModalProcessor
- Key code excerpts:

```diff
diff -- tests/models/multimodal/processing/test_nemotron_parse.py
@@ -0,0 +1,92 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Tests for Nemotron-Parse's device-side normalisation path."""
+import numpy as np
+import pytest
+import torch
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -9,11 +9,13 @@
-from typing import Annotated, Literal
+from typing import Annotated, Any, Literal, cast
+import numpy as np
+from PIL import Image
@@ -26,6 +28,7 @@
+from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/processing/test_nemotron_parse.py` added +92/-0
  - runtime: `vllm/model_executor/models/nemotron_parse.py` modified +88/-3
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_nemotron_parse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61955 - [CI][AMD] Move 17 test groups from MI300 to MI355 and test large DeepSeek/Nemotron evals on AITER

- Link: https://github.com/vllm-project/vllm/pull/61955
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml`; associated commits `706791d51623`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +228/-350, 835 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml` modified +1/-0 (1 lines); hunks: -12,4 +12,5 @@ server_args: >-; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml` modified +1/-0 (1 lines); hunks: -12,4 +12,5 @@ server_args: >-; `.buildkite/test_areas/models_multimodal.yaml` modified +6/-6 (12 lines); hunks: -163,9 +163,9 @@ steps:; -182,9 +182,9 @@ steps:.
- Code diff details:
  - `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml` modified +1/-0 (1 lines); hunks: -12,4 +12,5 @@ server_args: >-
  - `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml` modified +1/-0 (1 lines); hunks: -12,4 +12,5 @@ server_args: >-
  - `.buildkite/test_areas/models_multimodal.yaml` modified +6/-6 (12 lines); hunks: -163,9 +163,9 @@ steps:; -182,9 +182,9 @@ steps:
- Key code excerpts:

```diff
diff -- tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml
@@ -12,4 +12,5 @@ server_args: >-
+  --attention-backend ROCM_AITER_FA
diff -- tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml
@@ -12,4 +12,5 @@ server_args: >-
+  --attention-backend ROCM_AITER_FA
diff -- .buildkite/test_areas/models_multimodal.yaml
@@ -163,9 +163,9 @@ steps:
-      label: ":amd: (MI300) Multimodal Models (Extended Generation 1)"
+      label: ":amd: (MI355 DPX) Multimodal Models (Extended Generation 1)"
-      device: mi300_1
+      device: mi355_dpx
@@ -182,9 +182,9 @@ steps:
-      label: ":amd: (MI300) Multimodal Models (PPL)"
```

- Extracted files (not manually reviewed):
  - tests: `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml` modified +1/-0; `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml` modified +1/-0
  - runtime: `.buildkite/test_areas/models_multimodal.yaml` modified +6/-6
- Risk and verification: The selected diff files include tests in `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-BF16_MI355.yaml`, `tests/evals/gsm8k/configs/Nemotron-3-Super-120B-A12B-FP8_MI355.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #61651 - [Model] Add Nemotron Parse 3.5 serving and MTP support

- Link: https://github.com/vllm-project/vllm/pull/61651
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/generation/test_nemotron_parse.py`, `tests/models/multimodal/generation/test_nemotron_parse_35.py`, `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py`, `tests/models/multimodal/processing/test_nemotron_parse_35.py`, `vllm/model_executor/models/nemotron_parse3_5.py` and 6 files; associated commits `52a65d7b19e9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +1418/-3, 1535 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_parse3_5.py` added +917/-0 (917 lines); hunks: -0,0 +1,917; symbols: _content_normalized_positions, BartScaledWordEmbedding, __init__, forward, touching `_content_normalized_positions, BartScaledWordEmbedding, __init__`; `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py` added +137/-0 (137 lines); hunks: -0,0 +1,137; symbols: test_parse_mtp_config_routes_only_causal_prefix_architecture, test_parse_mtp_loads_auxiliary_weights_from_model_file, test_parse_mtp_default_loader_detects_missing_weights, test_parse_decoder_exposes_head_without_registering_duplicate_module, touching `test_parse_mtp_config_routes_only_causal_prefix_architecture, test_parse_mtp_loads_auxiliary_weights_from_model_file, test_parse_mtp_default_loader_detects_missing_weights`; `tests/models/multimodal/generation/test_nemotron_parse_35.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: generate_hf_logprobs_from_logits, test_model, touching `generate_hf_logprobs_from_logits, test_model`; `tests/models/multimodal/processing/test_nemotron_parse_35.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: _noise_image, test_causal_prefix_preserves_host_normalized_packed_images, test_causal_prefix_rejects_incompatible_processor_settings, test_causal_prefix_fields_config_handles_empty_cached_hf_inputs, touching `_noise_image, test_causal_prefix_preserves_host_normalized_packed_images, test_causal_prefix_rejects_incompatible_processor_settings`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_parse3_5.py` added +917/-0 (917 lines); hunks: -0,0 +1,917; symbols: _content_normalized_positions, BartScaledWordEmbedding, __init__, forward
  - `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py` added +137/-0 (137 lines); hunks: -0,0 +1,137; symbols: test_parse_mtp_config_routes_only_causal_prefix_architecture, test_parse_mtp_loads_auxiliary_weights_from_model_file, test_parse_mtp_default_loader_detects_missing_weights, test_parse_decoder_exposes_head_without_registering_duplicate_module
  - `tests/models/multimodal/generation/test_nemotron_parse_35.py` added +102/-0 (102 lines); hunks: -0,0 +1,102; symbols: generate_hf_logprobs_from_logits, test_model
  - `tests/models/multimodal/processing/test_nemotron_parse_35.py` added +101/-0 (101 lines); hunks: -0,0 +1,101; symbols: _noise_image, test_causal_prefix_preserves_host_normalized_packed_images, test_causal_prefix_rejects_incompatible_processor_settings, test_causal_prefix_fields_config_handles_empty_cached_hf_inputs
  - `vllm/model_executor/models/nemotron_parse3_5_mtp.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _ParseAuxMTPInner, __init__, forward, ParseAuxMTPModel
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_parse3_5.py
@@ -0,0 +1,917 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+#
+# Standalone causal visual-prefix implementation for Nemotron Parse 3.5.
+# Reference checkpoint: https://huggingface.co/nvidia/Nemotron-3.5-Parse/tree/main
+#
diff -- tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py
@@ -0,0 +1,137 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Contracts for the Parse 3.5 one-step auxiliary proposer."""
+import weakref
+from pathlib import Path
+import pytest
diff -- tests/models/multimodal/generation/test_nemotron_parse_35.py
@@ -0,0 +1,102 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_parse3_5.py` added +917/-0; `vllm/model_executor/models/nemotron_parse3_5_mtp.py` added +81/-0
  - tests: `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py` added +137/-0; `tests/models/multimodal/generation/test_nemotron_parse_35.py` added +102/-0; `tests/models/multimodal/processing/test_nemotron_parse_35.py` added +101/-0; `tests/models/multimodal/generation/test_nemotron_parse.py` modified +4/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/generation/test_nemotron_parse_35_mtp.py`, `tests/models/multimodal/generation/test_nemotron_parse_35.py`, `tests/models/multimodal/processing/test_nemotron_parse_35.py`, `tests/models/multimodal/generation/test_nemotron_parse.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #62451 - [Doc][Recipe] Use renamed Mamba prefix flag in Nemotron-3.5-Super-VL FP8

- Link: https://github.com/vllm-project/vllm/pull/62451
- Status/date: merged / 2026-10-22
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml`; associated commits `2f8e0de8f6f0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +1/-1, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml` modified +1/-1 (2 lines).
- Code diff details:
  - `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml` modified +1/-1 (2 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `recipes/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #64282 - [Model] Add Nemotron-3.5-Transcribe

- Link: https://github.com/vllm-project/vllm/pull/64282
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py`, `vllm/model_executor/models/nemotron3_5_transcribe.py`, `vllm/model_executor/models/nemotron3_5_transcribe_audio.py`, `vllm/transformers_utils/configs/nemotron3_5_transcribe.py`; associated commits `ee9ba3719933`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +2623/-10, 2800 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` added +1006/-0 (1006 lines); hunks: -0,0 +1,1006; symbols: _TowerLinear, forward, _linear, MelSpectrogram, touching `_TowerLinear, forward, _linear`; `vllm/model_executor/models/nemotron3_5_transcribe.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: _num_audio_embeddings, _transcription_clip_s, _max_audio_samples, num_tokens, touching `_num_audio_embeddings, _transcription_clip_s, _max_audio_samples`; `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: test_default_preprocessor_resolves, test_unsupported_mel_settings_are_refused, test_window_settings, test_transcription_pieces_fit_the_context, touching `test_default_preprocessor_resolves, test_unsupported_mel_settings_are_refused, test_window_settings`; `vllm/transformers_utils/configs/nemotron3_5_transcribe.py` added +334/-0 (334 lines); hunks: -0,0 +1,334; symbols: _encoder_config, _preprocessor_config, _checked_online, resolve_audio_config, touching `_encoder_config, _preprocessor_config, _checked_online`.
- Code diff details:
  - `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` added +1006/-0 (1006 lines); hunks: -0,0 +1,1006; symbols: _TowerLinear, forward, _linear, MelSpectrogram
  - `vllm/model_executor/models/nemotron3_5_transcribe.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: _num_audio_embeddings, _transcription_clip_s, _max_audio_samples, num_tokens
  - `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` added +460/-0 (460 lines); hunks: -0,0 +1,460; symbols: test_default_preprocessor_resolves, test_unsupported_mel_settings_are_refused, test_window_settings, test_transcription_pieces_fit_the_context
  - `vllm/transformers_utils/configs/nemotron3_5_transcribe.py` added +334/-0 (334 lines); hunks: -0,0 +1,334; symbols: _encoder_config, _preprocessor_config, _checked_online, resolve_audio_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron3_5_transcribe_audio.py
@@ -0,0 +1,1006 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""Audio tower of Nemotron-3.5-Transcribe.
+A native port of the inference path of NeMo's ``AudioPerceptionModule`` with a
+``ParallelExpertEncoder``:
diff -- vllm/model_executor/models/nemotron3_5_transcribe.py
@@ -0,0 +1,670 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+"""Inference-only NVIDIA Nemotron-3.5-Transcribe.
+A NeMo speech-language model. The audio tower (log-mel, Parallel Expert
+Encoder, projection; see ``nemotron3_5_transcribe_audio.py``) turns each
diff -- tests/models/multimodal/processing/test_nemotron3_5_transcribe.py
@@ -0,0 +1,460 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` added +1006/-0; `vllm/model_executor/models/nemotron3_5_transcribe.py` added +670/-0; `vllm/transformers_utils/configs/nemotron3_5_transcribe.py` added +334/-0
  - tests: `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` added +460/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #63218 - [Bugfix] Default Nemotron Omni mamba_ssm_cache_dtype to float32

- Link: https://github.com/vllm-project/vllm/pull/63218
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`; associated commits `cf3f6405b849`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +26/-0, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +23/-0 (23 lines); hunks: -8,6 +8,7; -256,3 +257,25 @@ def test_extract_audio_from_videos_rejects_oversized_audio():; symbols: test_extract_audio_from_videos_rejects_oversized_audio, test_omni_mamba_ssm_cache_dtype, touching `test_extract_audio_from_videos_rejects_oversized_audio, test_omni_mamba_ssm_cache_dtype`; `vllm/model_executor/models/config.py` modified +3/-0 (3 lines); hunks: -1301,6 +1301,9 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_config, touching `verify_and_update_config`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +23/-0 (23 lines); hunks: -8,6 +8,7; -256,3 +257,25 @@ def test_extract_audio_from_videos_rejects_oversized_audio():; symbols: test_extract_audio_from_videos_rejects_oversized_audio, test_omni_mamba_ssm_cache_dtype
  - `vllm/model_executor/models/config.py` modified +3/-0 (3 lines); hunks: -1301,6 +1301,9 @@ def verify_and_update_config(vllm_config: "VllmConfig") ->...; symbols: verify_and_update_config
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -8,6 +8,7 @@
+from vllm.engine.arg_utils import EngineArgs
@@ -256,3 +257,25 @@ def test_extract_audio_from_videos_rejects_oversized_audio():
+@pytest.mark.core_model
+@pytest.mark.parametrize(
+    "model",
+    [
diff -- vllm/model_executor/models/config.py
@@ -1301,6 +1301,9 @@ def verify_and_update_config(vllm_config: "VllmConfig") -> None:
+    "NemotronH_Nano_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
+    "NemotronH_Super_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
+    "NemotronH_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +23/-0
  - runtime: `vllm/model_executor/models/config.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64506 - [Bugfix][Model] Nemotron 3.5 Super VL: support the native transformers config

- Link: https://github.com/vllm-project/vllm/pull/64506
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `510d15c49e98`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +16/-5, 52 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -997,7 +997,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1 (4 lines); hunks: -997,7 +997,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str =...; symbols: __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -997,7 +997,9 @@ def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
-            vit_hidden_size = config.vit_hidden_size
+            vit_hidden_size = getattr(config, "vision_hidden_size", None)
+            if vit_hidden_size is None:
+                vit_hidden_size = config.vit_hidden_size
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nano_nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #57924 - [MM] Move Nemotron VL image normalization to device

- Link: https://github.com/vllm-project/vllm/pull/57924
- Status/date: merged / 2026-10-29
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `5a4f307d9c6c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +253/-6, 458 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +183/-0 (183 lines); hunks: -1,14 +1,19; -18,6 +23,183; symbols: test_nemotron_resized_normalization_matches_reference, test_nemotron_dynamic_device_normalization_matches_cpu_reference, test_nemotron_cpu_normalized_pixels_bypass_input_norm, test_nemotron_processor_defers_normalization_to_device, touching `test_nemotron_resized_normalization_matches_reference, test_nemotron_dynamic_device_normalization_matches_cpu_reference, test_nemotron_cpu_normalized_pixels_bypass_input_norm`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +42/-6 (48 lines); hunks: -63,24 +63,33 @@ def _bicubic_resize_and_normalize(; -99,6 +108,7 @@ def dynamic_preprocess(; symbols: _bicubic_resize_and_normalize, _pil_to_nhwc_tensor, dynamic_preprocess, touching `_bicubic_resize_and_normalize, _pil_to_nhwc_tensor, dynamic_preprocess`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +25/-0 (25 lines); hunks: -28,6 +28,7; -934,6 +935,7 @@ class NemotronH_Nano_VL_V2(; symbols: NemotronH_Nano_VL_V2, __init__, pixel_shuffle_dynamic_res, _normalize_pixel_values, touching `NemotronH_Nano_VL_V2, __init__, pixel_shuffle_dynamic_res`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +183/-0 (183 lines); hunks: -1,14 +1,19; -18,6 +23,183; symbols: test_nemotron_resized_normalization_matches_reference, test_nemotron_dynamic_device_normalization_matches_cpu_reference, test_nemotron_cpu_normalized_pixels_bypass_input_norm, test_nemotron_processor_defers_normalization_to_device
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +42/-6 (48 lines); hunks: -63,24 +63,33 @@ def _bicubic_resize_and_normalize(; -99,6 +108,7 @@ def dynamic_preprocess(; symbols: _bicubic_resize_and_normalize, _pil_to_nhwc_tensor, dynamic_preprocess
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +25/-0 (25 lines); hunks: -28,6 +28,7; -934,6 +935,7 @@ class NemotronH_Nano_VL_V2(; symbols: NemotronH_Nano_VL_V2, __init__, pixel_shuffle_dynamic_res, _normalize_pixel_values
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -1,14 +1,19 @@
+from types import SimpleNamespace
+import torch.nn as nn
+from PIL import Image
+from vllm.config import MultiModalConfig
+from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
@@ -18,6 +23,183 @@
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -63,24 +63,33 @@ def _bicubic_resize_and_normalize(
+    do_cpu_normalize: bool = True,
-    *norm_mean* / *norm_std*: when both provided, fused
-    ``(x/255 - mean) / std`` + dtype cast; otherwise ``x/255`` + cast.
+    *norm_mean* / *norm_std*: when both provided, apply normalization.
+    When *do_cpu_normalize* is false, return the resized ``uint8`` tensor
+    unchanged so rescaling and normalization can run on the model device.
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -28,6 +28,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +183/-0
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +42/-6; `vllm/model_executor/models/nano_nemotron_vl.py` modified +25/-0
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #64944 - [Model] Nemotron-3.5-Transcribe: pack the audio tower's valid frames for MMEncoderAttention

- Link: https://github.com/vllm-project/vllm/pull/64944
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py`, `vllm/model_executor/models/nemotron3_5_transcribe_audio.py`; associated commits `dfe4a3025d89`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +216/-33, 392 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` modified +137/-32 (169 lines); hunks: -21,15 +21,20; -261,7 +266,26 @@ def forward(; symbols: forward, output_lengths, PackedFrames, MultiHeadAttention, touching `forward, output_lengths, PackedFrames`; `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` modified +72/-1 (73 lines); hunks: -240,9 +240,15 @@ def tiny_tower(dist_init):; -458,3 +464,68 @@ def test_audio_tower_encodes_each_clip_as_if_alone(tiny_tow...; symbols: tiny_tower, test_audio_tower_encodes_each_clip_as_if_alone, test_encoder_packs_each_rows_valid_frames, test_encoder_runs_only_the_valid_frames, touching `tiny_tower, test_audio_tower_encodes_each_clip_as_if_alone, test_encoder_packs_each_rows_valid_frames`.
- Code diff details:
  - `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` modified +137/-32 (169 lines); hunks: -21,15 +21,20; -261,7 +266,26 @@ def forward(; symbols: forward, output_lengths, PackedFrames, MultiHeadAttention
  - `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` modified +72/-1 (73 lines); hunks: -240,9 +240,15 @@ def tiny_tower(dist_init):; -458,3 +464,68 @@ def test_audio_tower_encodes_each_clip_as_if_alone(tiny_tow...; symbols: tiny_tower, test_audio_tower_encodes_each_clip_as_if_alone, test_encoder_packs_each_rows_valid_frames, test_encoder_runs_only_the_valid_frames
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron3_5_transcribe_audio.py
@@ -21,15 +21,20 @@
+import numpy as np
+from vllm.model_executor.layers.attention.mm_encoder_attention import (
+    MMEncoderAttention,
+)
+from .vision import get_multimodal_config
@@ -261,7 +266,26 @@ def forward(
diff -- tests/models/multimodal/processing/test_nemotron3_5_transcribe.py
@@ -240,9 +240,15 @@ def tiny_tower(dist_init):
+    from vllm.platforms import current_platform
-    tower = Nemotron3_5TranscribeAudioTower(TINY_AUDIO_CONFIG).eval()
+    # vLLM registers the encoder attention ops for the platform's device only.
+    tower = (
+        Nemotron3_5TranscribeAudioTower(TINY_AUDIO_CONFIG)
+        .eval()
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron3_5_transcribe_audio.py` modified +137/-32
  - tests: `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py` modified +72/-1
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_nemotron3_5_transcribe.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65875 - [Bugfix][CI] Fix duplicate max_num_seqs in Llama Nemotron VL pooling test

- Link: https://github.com/vllm-project/vllm/pull/65875
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; associated commits `3eb8a5b16658`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-2, 26 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +3/-2 (5 lines); hunks: -71,22 +71,23 @@ def test_image_embeddings_without_chunked_prefill(; symbols: test_image_embeddings_without_chunked_prefill, touching `test_image_embeddings_without_chunked_prefill`.
- Code diff details:
  - `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +3/-2 (5 lines); hunks: -71,22 +71,23 @@ def test_image_embeddings_without_chunked_prefill(; symbols: test_image_embeddings_without_chunked_prefill
- Key code excerpts:

```diff
diff -- tests/models/multimodal/pooling/test_llama_nemotron_vl.py
@@ -71,22 +71,23 @@ def test_image_embeddings_without_chunked_prefill(
+    # ROCM_ENGINE_KWARGS also sets max_num_seqs, which this test needs at 2.
+    engine_kwargs = {**ROCM_ENGINE_KWARGS, "max_num_seqs": 2}
-        max_num_seqs=2,
-        **ROCM_ENGINE_KWARGS,
+        **engine_kwargs,
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/pooling/test_llama_nemotron_vl.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/pooling/test_llama_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65941 - [MM] Nemotron VL: resize images and video frames on the GPU with CV-CUDA

- Link: https://github.com/vllm-project/vllm/pull/65941
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `444a9f5b39ea`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +661/-29, 952 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +347/-0 (347 lines); hunks: -2,20 +2,25; -24,10 +29,12; symbols: test_nemotron_processor_rejects_partial_normalization, test_nemotron_processor_device_resize_requires_device_normalization, _CharTokenizer, encode, touching `test_nemotron_processor_rejects_partial_normalization, test_nemotron_processor_device_resize_requires_device_normalization, _CharTokenizer`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +234/-27 (261 lines); hunks: -7,11 +7,12; -22,6 +23,7; symbols: _bicubic_resize_and_normalize, _cvcuda_available, _upload_stream, _CudaArrayOnStream, touching `_bicubic_resize_and_normalize, _cvcuda_available, _upload_stream`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +57/-2 (59 lines); hunks: -98,6 +98,7; -397,6 +398,8 @@ def _get_image_fields_config(self, hf_inputs: BatchFeature):; symbols: _get_image_fields_config, _get_video_fields_config, get_dummy_mm_data, _normalize_pixel_values, touching `_get_image_fields_config, _get_video_fields_config, get_dummy_mm_data`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +347/-0 (347 lines); hunks: -2,20 +2,25; -24,10 +29,12; symbols: test_nemotron_processor_rejects_partial_normalization, test_nemotron_processor_device_resize_requires_device_normalization, _CharTokenizer, encode
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +234/-27 (261 lines); hunks: -7,11 +7,12; -22,6 +23,7; symbols: _bicubic_resize_and_normalize, _cvcuda_available, _upload_stream, _CudaArrayOnStream
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +57/-2 (59 lines); hunks: -98,6 +98,7; -397,6 +398,8 @@ def _get_image_fields_config(self, hf_inputs: BatchFeature):; symbols: _get_image_fields_config, _get_video_fields_config, get_dummy_mm_data, _normalize_pixel_values
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -2,20 +2,25 @@
+from typing import cast
+from transformers import BatchEncoding
+    NanoNemotronVLDummyInputsBuilder,
+    NanoNemotronVLImagePixelInputsDynamic,
+    NanoNemotronVLVideoPixelInputs,
@@ -24,10 +29,12 @@
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -7,11 +7,12 @@
+import importlib.util
-from functools import cached_property
+from functools import cache, cached_property
@@ -22,6 +23,7 @@
+from vllm.logger import init_logger
@@ -31,6 +33,8 @@
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -98,6 +98,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +347/-0
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +234/-27; `vllm/model_executor/models/nano_nemotron_vl.py` modified +57/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #58387 - [Model] Add NemotronLabsDiffusion support with tri-mode inference

- Link: https://github.com/vllm-project/vllm/pull/58387
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_nemotron_dllm.py`, `vllm/model_executor/models/nemotron_dllm.py`; associated commits `3aeca630d8c3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 14 files, +2193/-58, 2455 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_dllm.py` added +948/-0 (948 lines); hunks: -0,0 +1,948; symbols: _hf_yarn_get_mscale, NemotronLabsDiffusionAttention, __init__, _init_rotary_emb, touching `_hf_yarn_get_mscale, NemotronLabsDiffusionAttention, __init__`; `tests/models/language/generation/test_nemotron_dllm.py` added +873/-0 (873 lines); hunks: -0,0 +1,873; symbols: _weights_available, test_config_registration, test_checkpoint_dimensions_and_rope, test_arch_in_model_registry, touching `_weights_available, test_config_registration, test_checkpoint_dimensions_and_rope`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_dllm.py` added +948/-0 (948 lines); hunks: -0,0 +1,948; symbols: _hf_yarn_get_mscale, NemotronLabsDiffusionAttention, __init__, _init_rotary_emb
  - `tests/models/language/generation/test_nemotron_dllm.py` added +873/-0 (873 lines); hunks: -0,0 +1,873; symbols: _weights_available, test_config_registration, test_checkpoint_dimensions_and_rope, test_arch_in_model_registry
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_dllm.py
@@ -0,0 +1,948 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Nemotron Labs Diffusion: masked block denoising or causal AR generation."""
+from __future__ import annotations
+import math
+from collections.abc import Iterable
diff -- tests/models/language/generation/test_nemotron_dllm.py
@@ -0,0 +1,873 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Reveal-rule unit tests and GPU model parity/generation checks.
+Weight-dependent tests load nvidia/Nemotron-Labs-Diffusion-3B from the Hub by
+default; set NEMOTRON_DLM_MODEL_PATH to another Hub ID or a local 3B or 8B
+checkpoint directory. Synthetic reveal rules run eagerly on CPU; GPU
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_dllm.py` added +948/-0
  - tests: `tests/models/language/generation/test_nemotron_dllm.py` added +873/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_nemotron_dllm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68153 - [Spec Decode] Pass multimodal embeddings to NemotronH MTP

- Link: https://github.com/vllm-project/vllm/pull/68153
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_h_mtp.py`; associated commits `90625197443e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +61/-3, 112 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_h_mtp.py` modified +32/-3 (35 lines); hunks: -29,13 +29,20; -327,8 +334,14 @@ def forward(; symbols: forward, NemotronHMTP, _find_quant_config, get_input_embeddings, touching `forward, NemotronHMTP, _find_quant_config`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_h_mtp.py` modified +32/-3 (35 lines); hunks: -29,13 +29,20; -327,8 +334,14 @@ def forward(; symbols: forward, NemotronHMTP, _find_quant_config, get_input_embeddings
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_h_mtp.py
@@ -29,13 +29,20 @@
+    _merge_multimodal_embeddings,
-from .interfaces import SupportsPP, SupportsQuant
+from .interfaces import (
+    MultiModalEmbeddings,
+    SupportsMultiModalEmbeddings,
+    SupportsPP,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_h_mtp.py` modified +32/-3
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_h_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68376 - [Bugfix] Fix GPU sync check failures in NemotronLabsDiffusion

- Link: https://github.com/vllm-project/vllm/pull/68376
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_nemotron_dllm.py`, `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py`, `vllm/model_executor/models/nemotron_dllm.py`; associated commits `57936fd5c155`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +499/-130, 771 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_dllm.py` modified +253/-70 (323 lines); hunks: -32,15 +32,21; -446,17 +452,17 @@ def __init__(; symbols: __init__, init_canvas, add_request, remove_request, touching `__init__, init_canvas, add_request`; `tests/models/language/generation/test_nemotron_dllm.py` modified +14/-6 (20 lines); hunks: -646,14 +646,22 @@ def test_greedy_generation(monkeypatch):; symbols: test_greedy_generation, touching `test_greedy_generation`; `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: _make_sampler, _make_batch, sync_check_error, _denoise_and_commit, touching `_make_sampler, _make_batch, sync_check_error`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_dllm.py` modified +253/-70 (323 lines); hunks: -32,15 +32,21; -446,17 +452,17 @@ def __init__(; symbols: __init__, init_canvas, add_request, remove_request
  - `tests/models/language/generation/test_nemotron_dllm.py` modified +14/-6 (20 lines); hunks: -646,14 +646,22 @@ def test_greedy_generation(monkeypatch):; symbols: test_greedy_generation
  - `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py` added +174/-0 (174 lines); hunks: -0,0 +1,174; symbols: _make_sampler, _make_batch, sync_check_error, _denoise_and_commit
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_dllm.py
@@ -32,15 +32,21 @@
+from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
+from vllm.utils.gpu_sync_debug import gpu_sync_allowed
-from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
+from vllm.v1.worker.gpu.sample.logprob import (
+    compute_topk_scores,
+    concat_logprob_stashes,
diff -- tests/models/language/generation/test_nemotron_dllm.py
@@ -646,14 +646,22 @@ def test_greedy_generation(monkeypatch):
-    out = llm.generate(
-        TokensPrompt(prompt_token_ids=prompt_ids),
-        SamplingParams(temperature=0.0, max_tokens=CANVAS_LENGTH),
-    )
+    params = [
+        SamplingParams(temperature=0.0, max_tokens=CANVAS_LENGTH, logprobs=n)
diff -- tests/v1/worker/test_gpu_nemotron_dllm_sampler.py
@@ -0,0 +1,174 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_dllm.py` modified +253/-70
  - tests: `tests/models/language/generation/test_nemotron_dllm.py` modified +14/-6; `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py` added +174/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_nemotron_dllm.py`, `tests/v1/worker/test_gpu_nemotron_dllm_sampler.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68694 - [ROCm][Bugfix] Avoid torch 2.13 Inductor gather bug in Nemotron diffusion sampler

- Link: https://github.com/vllm-project/vllm/pull/68694
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_dllm.py`; associated commits `8ff4edd0b67d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +19/-4, 51 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_dllm.py` modified +19/-4 (23 lines); hunks: -36,6 +36,7; -217,6 +218,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, _compute_num_rejected, _compiled_masked_step, touching `load_weights, _compute_num_rejected, _compiled_masked_step`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_dllm.py` modified +19/-4 (23 lines); hunks: -36,6 +36,7; -217,6 +218,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch.T...; symbols: load_weights, _compute_num_rejected, _compiled_masked_step
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_dllm.py
@@ -36,6 +36,7 @@
+from vllm.utils.torch_version import is_torch_equal_or_newer
@@ -217,6 +218,11 @@ def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
+# torch < 2.14 Inductor can reuse an indirect load from inside a reduction loop
+# after the loop closes (pytorch#194490). Drop once ROCm uses torch >= 2.14.
+_INDUCTOR_GATHER_OK = is_torch_equal_or_newer("2.14.0")
@@ -308,7 +314,14 @@ def _compiled_masked_step(
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_dllm.py` modified +19/-4
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_dllm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #68808 - [Rust Frontend] Serve Nemotron VL and Omni multimodal inputs

- Link: https://github.com/vllm-project/vllm/pull/68808
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `e30583d51bf5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +477/-108, 1092 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +76/-3 (79 lines); hunks: -233,6 +233,30 @@ def __call__(self, text: str | list[str], **kwargs) -> Batc...; -308,6 +332,47 @@ def _sources(modality: str) -> list[np.ndarray]:; symbols: __call__, test_nemotron_video_repl_embedding_mask, _sources, test_nemotron_dynamic_cpu_pixels_are_patch_flat, touching `__call__, test_nemotron_video_repl_embedding_mask, _sources`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-33 (67 lines); hunks: -144,12 +144,13 @@ class NanoNemotronVLImagePixelInputs(TensorSchema):; -391,13 +392,10 @@ def _get_hf_mm_inputs(; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, _get_hf_mm_inputs, _get_image_fields_config, touching `NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, _get_hf_mm_inputs`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +31/-11 (42 lines); hunks: -884,7 +884,7 @@ def _preprocess_image(; -896,12 +896,22 @@ def _preprocess_image(; symbols: _preprocess_image, _preprocess_video, get_video_repl, touching `_preprocess_image, _preprocess_video, get_video_repl`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +76/-3 (79 lines); hunks: -233,6 +233,30 @@ def __call__(self, text: str | list[str], **kwargs) -> Batc...; -308,6 +332,47 @@ def _sources(modality: str) -> list[np.ndarray]:; symbols: __call__, test_nemotron_video_repl_embedding_mask, _sources, test_nemotron_dynamic_cpu_pixels_are_patch_flat
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-33 (67 lines); hunks: -144,12 +144,13 @@ class NanoNemotronVLImagePixelInputs(TensorSchema):; -391,13 +392,10 @@ def _get_hf_mm_inputs(; symbols: NanoNemotronVLImagePixelInputs, NanoNemotronVLImagePixelInputsDynamic, _get_hf_mm_inputs, _get_image_fields_config
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +31/-11 (42 lines); hunks: -884,7 +884,7 @@ def _preprocess_image(; -896,12 +896,22 @@ def _preprocess_image(; symbols: _preprocess_image, _preprocess_video, get_video_repl
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -233,6 +233,30 @@ def __call__(self, text: str | list[str], **kwargs) -> BatchEncoding:
+@pytest.mark.parametrize("select_token_ids", [True, False])
+def test_nemotron_video_repl_embedding_mask(select_token_ids: bool):
+    tokenizer = _CharTokenizer()
+    img_context_token_ids = [3]
+    repl = NanoNemotronVLProcessor.get_video_repl(
+        tokens_per_frame=[2],
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -144,12 +144,13 @@ class NanoNemotronVLImagePixelInputs(TensorSchema):
+    pixel_values_flat: `[1, total_patches, 3 * patch_size**2]`.
-    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bn", "h", "w")]
+    pixel_values_flat: Annotated[torch.Tensor, TensorShape("bn", "np", "pp")]
@@ -391,13 +392,10 @@ def _get_hf_mm_inputs(
-        if self.info.is_dynamic_tiler:
-            pixel_values_flat = MultiModalFieldConfig.batched("image")
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -884,7 +884,7 @@ def _preprocess_image(
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +76/-3
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +34/-33; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +31/-11
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #68901 - [Recipes][XPU] Add validated 8192-token context defaults for some Qwen, Nemotron-3-Nano, and GPT-OSS models on Arc Pro B60/B70

- Link: https://github.com/vllm-project/vllm/pull/68901
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml`, `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml`; associated commits `03a905b941a2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 10 files, +115/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml` modified +18/-0 (18 lines); `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +17/-0 (17 lines).
- Code diff details:
  - `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml` modified +18/-0 (18 lines)
  - `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +17/-0 (17 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - docs: `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml` modified +18/-0; `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml` modified +17/-0
- Risk and verification: The matched documentation or recipe is in `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16.yaml`, `recipes/models/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.yaml`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #68776 - [Bugfix][Multimodal] Nemotron 3.5 Super VL: size video frames from the image processor config

- Link: https://github.com/vllm-project/vllm/pull/68776
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/transformers_utils/processors/nano_nemotron_vl.py`; associated commits `e979fc349fb5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +121/-36, 273 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +84/-6 (90 lines); hunks: -1,6 +1,7; -17,7 +18,7; symbols: test_render_rejects_over_budget_image_patches, test_nemotron_processor_keeps_videos_of_different_sizes_apart, test_nemotron_video_frame_size_config_precedence, test_super_vl_video_frame_size_uses_image_processor_config, touching `test_render_rejects_over_budget_image_patches, test_nemotron_processor_keeps_videos_of_different_sizes_apart, test_nemotron_video_frame_size_config_precedence`; `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +16/-19 (35 lines); hunks: -1096,7 +1096,6 @@ def __init__(; -1248,21 +1247,16 @@ def _preprocess_video(; symbols: __init__, _preprocess_video, __call__, touching `__init__, _preprocess_video, __call__`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +10/-11 (21 lines); hunks: -410,12 +410,8 @@ def _get_image_fields_config(self, hf_inputs: BatchFeature):; -1528,13 +1524,16 @@ def _parse_and_validate_video_input(; symbols: _get_image_fields_config, _get_video_fields_config, _parse_and_validate_video_input, _parse_and_validate_multimodal_inputs, touching `_get_image_fields_config, _get_video_fields_config, _parse_and_validate_video_input`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +84/-6 (90 lines); hunks: -1,6 +1,7; -17,7 +18,7; symbols: test_render_rejects_over_budget_image_patches, test_nemotron_processor_keeps_videos_of_different_sizes_apart, test_nemotron_video_frame_size_config_precedence, test_super_vl_video_frame_size_uses_image_processor_config
  - `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +16/-19 (35 lines); hunks: -1096,7 +1096,6 @@ def __init__(; -1248,21 +1247,16 @@ def _preprocess_video(; symbols: __init__, _preprocess_video, __call__
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +10/-11 (21 lines); hunks: -410,12 +410,8 @@ def _get_image_fields_config(self, hf_inputs: BatchFeature):; -1528,13 +1524,16 @@ def _parse_and_validate_video_input(; symbols: _get_image_fields_config, _get_video_fields_config, _parse_and_validate_video_input, _parse_and_validate_multimodal_inputs
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -1,6 +1,7 @@
+import json
@@ -17,7 +18,7 @@
-from vllm.config import MultiModalConfig
+from vllm.config import ModelConfig, MultiModalConfig
@@ -488,6 +489,80 @@ def test_render_rejects_over_budget_image_patches(
+def test_nemotron_processor_keeps_videos_of_different_sizes_apart():
diff -- vllm/transformers_utils/processors/nano_nemotron_vl.py
@@ -1096,7 +1096,6 @@ def __init__(
-        # Video params live exclusively in vision_config
@@ -1248,21 +1247,16 @@ def _preprocess_video(
-        video_inputs: dict[str, Any]
-        if self.device_resize:
-            video_inputs = {
-                "pixel_values_raw_video": pixel_values_lst_video,
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -410,12 +410,8 @@ def _get_image_fields_config(self, hf_inputs: BatchFeature):
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +84/-6
  - runtime: `vllm/transformers_utils/processors/nano_nemotron_vl.py` modified +16/-19; `vllm/model_executor/models/nano_nemotron_vl.py` modified +10/-11
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #69726 - [Model] Decouple `nemotron_nas` from llama

- Link: https://github.com/vllm-project/vllm/pull/69726
- Status/date: merged / 2026-11-25
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_nas.py`; associated commits `1542adb40fe4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +118/-25, 202 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_nas.py` modified +118/-25 (143 lines); hunks: -33,24 +33,31; -70,7 +77,45 @@ def _find_multiple(n: int, k: int) -> int:; symbols: _find_multiple, DeciLMAttention, DeciLMMLP, __init__, touching `_find_multiple, DeciLMAttention, DeciLMMLP`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_nas.py` modified +118/-25 (143 lines); hunks: -33,24 +33,31; -70,7 +77,45 @@ def _find_multiple(n: int, k: int) -> int:; symbols: _find_multiple, DeciLMAttention, DeciLMMLP, __init__
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_nas.py
@@ -33,24 +33,31 @@
-from vllm.distributed import get_pp_group
+from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
+from vllm.model_executor.layers.activation import SiluAndMul
+from vllm.model_executor.layers.attention import Attention
+from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
+from vllm.model_executor.layers.linear import (
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_nas.py` modified +118/-25
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_nas.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #69143 - [Bugfix] Defer Nemotron diffusion prompt logprobs until first token output

- Link: https://github.com/vllm-project/vllm/pull/69143
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/language/generation/test_nemotron_dllm.py`; associated commits `162277e73f25`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +127/-3, 199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/language/generation/test_nemotron_dllm.py` modified +13/-2 (15 lines); hunks: -101,7 +101,10 @@ def test_arch_in_model_registry():; -128,9 +131,17 @@ def test_attention_backend_supports_mixed_causality(flash_v...; symbols: test_arch_in_model_registry, test_attention_backend_supports_mixed_causality, touching `test_arch_in_model_registry, test_attention_backend_supports_mixed_causality`; `vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -910,6 +910,12 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig"...; symbols: verify_and_update_config, touching `verify_and_update_config`.
- Code diff details:
  - `tests/models/language/generation/test_nemotron_dllm.py` modified +13/-2 (15 lines); hunks: -101,7 +101,10 @@ def test_arch_in_model_registry():; -128,9 +131,17 @@ def test_attention_backend_supports_mixed_causality(flash_v...; symbols: test_arch_in_model_registry, test_attention_backend_supports_mixed_causality
  - `vllm/model_executor/models/config.py` modified +6/-0 (6 lines); hunks: -910,6 +910,12 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig"...; symbols: verify_and_update_config
- Key code excerpts:

```diff
diff -- tests/models/language/generation/test_nemotron_dllm.py
@@ -101,7 +101,10 @@ def test_arch_in_model_registry():
-def test_attention_backend_supports_mixed_causality(flash_version):
+@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
+def test_attention_backend_supports_mixed_causality(
+    flash_version, pipeline_parallel_size
+):
@@ -128,9 +131,17 @@ def test_attention_backend_supports_mixed_causality(flash_version):
diff -- vllm/model_executor/models/config.py
@@ -910,6 +910,12 @@ def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
+        if vllm_config.parallel_config.pipeline_parallel_size > 1:
+            raise ValueError(
+                "Nemotron Labs Diffusion supports pipeline parallelism only in "
+                "AR mode; use PP=1 for diffusion mode."
+            )
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/language/generation/test_nemotron_dllm.py` modified +13/-2
  - runtime: `vllm/model_executor/models/config.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `tests/models/language/generation/test_nemotron_dllm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #65520 - [Model] Nemotron-3.5-Transcribe: support ReplaySSM

- Link: https://github.com/vllm-project/vllm/pull/65520
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron3_5_transcribe.py`; associated commits `4de1ead663fa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +5/-3, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +2/-0 (2 lines); hunks: -54,6 +54,7; -410,6 +411,7 @@ class Nemotron3_5TranscribeForConditionalGeneration(; symbols: Nemotron3_5TranscribeForConditionalGeneration, touching `Nemotron3_5TranscribeForConditionalGeneration`.
- Code diff details:
  - `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +2/-0 (2 lines); hunks: -54,6 +54,7; -410,6 +411,7 @@ class Nemotron3_5TranscribeForConditionalGeneration(; symbols: Nemotron3_5TranscribeForConditionalGeneration
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron3_5_transcribe.py
@@ -54,6 +54,7 @@
+    SupportsReplaySSM,
@@ -410,6 +411,7 @@ class Nemotron3_5TranscribeForConditionalGeneration(
+    SupportsReplaySSM,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron3_5_transcribe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72008 - [Bugfix] Nemotron VL: build the vision final LayerNorm when the config enables it

- Status/date: merged / 2026-12-07T23:42:35Z

A vision projector can require final LayerNorm even when its language model has no MTP layers. The Nano Nemotron VL constructor now accepts the explicit checkpoint flag or a positive next-token-predictor count. The parameterized test covers absent, MTP-only and flag-only configs; compare projected vision features before the language decoder.

`return bool(getattr(config, "vision_final_layernorm", False)) or (` · [Changed source: `vllm/model_executor/models/nano_nemotron_vl.py`](https://github.com/vllm-project/vllm/blob/24571a06873150cf15750fc1f50d6c919691c82c/vllm/model_executor/models/nano_nemotron_vl.py) · [Full patch, 79 lines, 2 files, +28/−3](https://github.com/vllm-project/vllm/pull/72008/files)

### PR #69723 - [Model] Add NemotronForDecision: bidirectional decision reads, one per question or packed

- Link: https://github.com/vllm-project/vllm/pull/69723
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/test_nemotron_decision.py`, `vllm/model_executor/models/nemotron_decision.py`, `vllm/model_executor/models/nemotron_packed_layout.py`; associated commits `3e8d2867b46a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +3416/-13, 3711 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/test_nemotron_decision.py` added +776/-0 (776 lines); hunks: -0,0 +1,776; symbols: save_checkpoint, config, backbone, test_model_uses_encoder_only_attention, touching `save_checkpoint, config, backbone`; `vllm/model_executor/models/nemotron_decision.py` added +275/-0 (275 lines); hunks: -0,0 +1,275; symbols: PackedAttention, packed_attention, _cu_seqlens, NemotronPackedReadImpl, touching `PackedAttention, packed_attention, _cu_seqlens`; `vllm/model_executor/models/nemotron_packed_layout.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: attention_layout, packed_read, state_end_token_id, check_read_keys, touching `attention_layout, packed_read, state_end_token_id`.
- Code diff details:
  - `tests/models/test_nemotron_decision.py` added +776/-0 (776 lines); hunks: -0,0 +1,776; symbols: save_checkpoint, config, backbone, test_model_uses_encoder_only_attention
  - `vllm/model_executor/models/nemotron_decision.py` added +275/-0 (275 lines); hunks: -0,0 +1,275; symbols: PackedAttention, packed_attention, _cu_seqlens, NemotronPackedReadImpl
  - `vllm/model_executor/models/nemotron_packed_layout.py` added +250/-0 (250 lines); hunks: -0,0 +1,250; symbols: attention_layout, packed_read, state_end_token_id, check_read_keys
- Key code excerpts:

```diff
diff -- tests/models/test_nemotron_decision.py
@@ -0,0 +1,776 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""NemotronForDecision: the model, its config hook and the packed layout."""
+import json
+import pytest
+import regex as re
diff -- vllm/model_executor/models/nemotron_decision.py
@@ -0,0 +1,275 @@
+# SPDX-License-Identifier: Apache-2.0
+# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
+"""Bidirectional Ministral backbone for NemotronForDecision checkpoints, and
+its packed read: FlashAttention over the sequences of `nemotron_packed_layout`
+and the model state that feeds it."""
+from collections.abc import Iterable
diff -- vllm/model_executor/models/nemotron_packed_layout.py
@@ -0,0 +1,250 @@
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/test_nemotron_decision.py` added +776/-0
  - runtime: `vllm/model_executor/models/nemotron_decision.py` added +275/-0; `vllm/model_executor/models/nemotron_packed_layout.py` added +250/-0
- Risk and verification: The selected diff files include tests in `tests/models/test_nemotron_decision.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #72039 - [Multimodal][CUDA Graph] Add encoder CUDA graph support for Llama-3.1-Nemotron-Nano-VL

- Link: https://github.com/vllm-project/vllm/pull/72039
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_vl.py`; associated commits `a2531b7ec43b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +261/-2, 326 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/model_executor/models/nemotron_vl.py` modified +138/-2 (140 lines); hunks: -1,7 +1,8; -42,6 +43,7; symbols: get_hf_processor, LlamaNemotronVLChatModel, get_placeholder_str, get_encoder_cudagraph_config, touching `get_hf_processor, LlamaNemotronVLChatModel, get_placeholder_str`.
- Code diff details:
  - `vllm/model_executor/models/nemotron_vl.py` modified +138/-2 (140 lines); hunks: -1,7 +1,8; -42,6 +43,7; symbols: get_hf_processor, LlamaNemotronVLChatModel, get_placeholder_str, get_encoder_cudagraph_config
- Key code excerpts:

```diff
diff -- vllm/model_executor/models/nemotron_vl.py
@@ -1,7 +1,8 @@
-from collections.abc import Iterable
+from collections.abc import Hashable, Iterable
+from typing import Any
@@ -42,6 +43,7 @@
+    SupportsEncoderCudaGraph,
@@ -94,7 +96,9 @@ def get_hf_processor(self, **kwargs: object) -> LlamaNemotronNanoVLProcessor:
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/model_executor/models/nemotron_vl.py` modified +138/-2
- Risk and verification: Runtime changes concentrate in `vllm/model_executor/models/nemotron_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #72757 - [Model Refactoring] Move Nemotron-H to vllm/models/nemotron_h/

- Link: https://github.com/vllm-project/vllm/pull/72757
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/model_executor/test_nemotron_h_quantization.py`, `vllm/model_executor/models/nano_nemotron_vl.py`, `vllm/model_executor/models/nemotron3_5_transcribe.py`, `vllm/models/nemotron_h/__init__.py`, `vllm/models/nemotron_h/common/__init__.py` and 7 files; associated commits `434cb8cb91a7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 21 files, +150/-140, 526 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/models/nemotron_h/common/mtp.py` renamed +8/-8 (16 lines); hunks: -28,6 +28,13; -37,14 +44,7; `tests/model_executor/test_nemotron_h_quantization.py` modified +7/-7 (14 lines); hunks: -7,7 +7,7; -25,11 +25,11 @@ def test_nemotron_h_lm_head_receives_quant_config():; symbols: test_nemotron_h_lm_head_receives_quant_config, test_relu2_fp8_fusion_uses_registry, touching `test_nemotron_h_lm_head_receives_quant_config, test_relu2_fp8_fusion_uses_registry`; `vllm/models/nemotron_h/__init__.py` added +8/-0 (8 lines); hunks: -0,0 +1,8; `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +1/-2 (3 lines); hunks: -28,6 +28,7; -59,8 +60,6.
- Code diff details:
  - `vllm/models/nemotron_h/common/mtp.py` renamed +8/-8 (16 lines); hunks: -28,6 +28,13; -37,14 +44,7
  - `tests/model_executor/test_nemotron_h_quantization.py` modified +7/-7 (14 lines); hunks: -7,7 +7,7; -25,11 +25,11 @@ def test_nemotron_h_lm_head_receives_quant_config():; symbols: test_nemotron_h_lm_head_receives_quant_config, test_relu2_fp8_fusion_uses_registry
  - `vllm/models/nemotron_h/__init__.py` added +8/-0 (8 lines); hunks: -0,0 +1,8
  - `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +1/-2 (3 lines); hunks: -28,6 +28,7; -59,8 +60,6
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +1/-1 (2 lines); hunks: -42,7 +42,6; -54,6 +53,7
- Key code excerpts:

```diff
diff -- vllm/models/nemotron_h/common/mtp.py
@@ -28,6 +28,13 @@
+from vllm.model_executor.models.interfaces import (
+    MultiModalEmbeddings,
+    SupportsMultiModalEmbeddings,
+    SupportsPP,
+    SupportsQuant,
+    _require_is_multimodal,
diff -- tests/model_executor/test_nemotron_h_quantization.py
@@ -7,7 +7,7 @@
-    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM
+    from vllm.models.nemotron_h.common.model import NemotronHForCausalLM
@@ -25,11 +25,11 @@ def test_nemotron_h_lm_head_receives_quant_config():
-        patch("vllm.model_executor.models.nemotron_h.NemotronHModel") as MockModel,
-        patch("vllm.model_executor.models.nemotron_h.ParallelLMHead") as MockLMHead,
-        patch("vllm.model_executor.models.nemotron_h.LogitsProcessor"),
diff -- vllm/models/nemotron_h/__init__.py
@@ -0,0 +1,8 @@
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/models/nemotron_h/common/mtp.py` renamed +8/-8; `vllm/models/nemotron_h/__init__.py` added +8/-0; `vllm/model_executor/models/nemotron3_5_transcribe.py` modified +1/-2; `vllm/model_executor/models/nano_nemotron_vl.py` modified +1/-1; `vllm/models/nemotron_h/common/__init__.py` added +2/-0; `vllm/models/nemotron_h/common/model.py` renamed +0/-0
  - tests: `tests/model_executor/test_nemotron_h_quantization.py` modified +7/-7
- Risk and verification: The selected diff files include tests in `tests/model_executor/test_nemotron_h_quantization.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #71870 - [Model] Nemotron VL: load quantized vision tower and projector

- Link: https://github.com/vllm-project/vllm/pull/71870
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/test_nano_nemotron_vl.py`, `vllm/model_executor/models/nano_nemotron_vl.py`; associated commits `9facbe4a4f29`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +309/-31, 429 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/models/multimodal/test_nano_nemotron_vl.py` modified +251/-1 (252 lines); hunks: -2,6 +2,7; -12,16 +13,23; symbols: _make_mm_items_with_video_bytes, test_checkpoint_names_map_to_vision_modules, test_quantized_vision_layers_load_from_checkpoint, rand, touching `_make_mm_items_with_video_bytes, test_checkpoint_names_map_to_vision_modules, test_quantized_vision_layers_load_from_checkpoint`; `vllm/model_executor/models/nano_nemotron_vl.py` modified +58/-30 (88 lines); hunks: -30,6 +30,8; -105,6 +107,7; symbols: NemotronH_Nano_VL_V2, __init__, llm_weights_gen, get_vit_model_from_radio_config, touching `NemotronH_Nano_VL_V2, __init__, llm_weights_gen`.
- Code diff details:
  - `tests/models/multimodal/test_nano_nemotron_vl.py` modified +251/-1 (252 lines); hunks: -2,6 +2,7; -12,16 +13,23; symbols: _make_mm_items_with_video_bytes, test_checkpoint_names_map_to_vision_modules, test_quantized_vision_layers_load_from_checkpoint, rand
  - `vllm/model_executor/models/nano_nemotron_vl.py` modified +58/-30 (88 lines); hunks: -30,6 +30,8; -105,6 +107,7; symbols: NemotronH_Nano_VL_V2, __init__, llm_weights_gen, get_vit_model_from_radio_config
- Key code excerpts:

```diff
diff -- tests/models/multimodal/test_nano_nemotron_vl.py
@@ -2,6 +2,7 @@
+import math
@@ -12,16 +13,23 @@
+from safetensors.torch import save_file
+from tests.quantization.utils import is_quant_method_supported
-from vllm import envs
+from vllm import SamplingParams, envs
diff -- vllm/model_executor/models/nano_nemotron_vl.py
@@ -30,6 +30,8 @@
+from vllm.model_executor.layers.linear import ReplicatedLinear
+from vllm.model_executor.layers.quantization import QuantizationConfig
@@ -105,6 +107,7 @@
+from vllm.utils.torch_utils import set_default_torch_dtype
@@ -962,10 +965,18 @@ class NemotronH_Nano_VL_V2(
+    # Maps checkpoint layer names in quantization configs onto module paths;
```

- Extracted files (not manually reviewed):
  - tests: `tests/models/multimodal/test_nano_nemotron_vl.py` modified +251/-1
  - runtime: `vllm/model_executor/models/nano_nemotron_vl.py` modified +58/-30
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/test_nano_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #73407 - [Bugfix][MM] Match HF image tiling for Eagle2.5-VL and Llama-Nemotron-Nano-VL

- Link: https://github.com/vllm-project/vllm/pull/73407
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tests/models/multimodal/processing/test_nemotron_vl.py`, `vllm/transformers_utils/processors/nemotron_vl.py`; associated commits `d37875e23614`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +24/-41, 178 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `vllm/transformers_utils/processors/nemotron_vl.py` modified +4/-3 (7 lines); hunks: -177,9 +177,10 @@ def _images_to_pixel_values_lst(; -231,8 +232,8 @@ def get_num_image_tokens(; symbols: _images_to_pixel_values_lst, get_num_image_tokens, touching `_images_to_pixel_values_lst, get_num_image_tokens`; `tests/models/multimodal/processing/test_nemotron_vl.py` modified +2/-2 (4 lines); hunks: -32,8 +32,8 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches, touching `_get_expected_num_patches`.
- Code diff details:
  - `vllm/transformers_utils/processors/nemotron_vl.py` modified +4/-3 (7 lines); hunks: -177,9 +177,10 @@ def _images_to_pixel_values_lst(; -231,8 +232,8 @@ def get_num_image_tokens(; symbols: _images_to_pixel_values_lst, get_num_image_tokens
  - `tests/models/multimodal/processing/test_nemotron_vl.py` modified +2/-2 (4 lines); hunks: -32,8 +32,8 @@ def _get_expected_num_patches(; symbols: _get_expected_num_patches
- Key code excerpts:

```diff
diff -- vllm/transformers_utils/processors/nemotron_vl.py
@@ -177,9 +177,10 @@ def _images_to_pixel_values_lst(
+        # The HF processor upsamples each image 2x before tiling.
-                image,
+                image.resize((image.width * 2, image.height * 2), Image.BILINEAR),
@@ -231,8 +232,8 @@ def get_num_image_tokens(
-            orig_width=image_width,
-            orig_height=image_height,
diff -- tests/models/multimodal/processing/test_nemotron_vl.py
@@ -32,8 +32,8 @@ def _get_expected_num_patches(
-        orig_width=width,
-        orig_height=height,
+        orig_width=width * 2,
+        orig_height=height * 2,
```

- Extracted files (not manually reviewed):
  - runtime: `vllm/transformers_utils/processors/nemotron_vl.py` modified +4/-3
  - tests: `tests/models/multimodal/processing/test_nemotron_vl.py` modified +2/-2
- Risk and verification: The selected diff files include tests in `tests/models/multimodal/processing/test_nemotron_vl.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #74975 - [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse

- Link: https://github.com/vllm-project/vllm/pull/74975
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `vllm/model_executor/models/nemotron_parse.py`; associated commits `883b2b42e1b8`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +314/-8, 391 patch lines available.

- `vllm/model_executor/models/nemotron_parse.py` modified +138/-8 (146 lines); hunks: -8,7 +8,7; -39,9 +39,11; symbols: NemotronParsePixelInputs, _get_num_image_tokens, NemotronParseProcessingInfo, get_default_tok_params

```diff
diff -- vllm/model_executor/models/nemotron_parse.py
@@ -8,7 +8,7 @@
-from collections.abc import Iterable, Mapping, Sequence
+from collections.abc import Hashable, Iterable, Mapping, Sequence
@@ -39,9 +39,11 @@
+    SupportsEncoderCudaGraph,
+from vllm.model_executor.models.utils import StageMissingLayer
@@ -57,8 +59,16 @@
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
